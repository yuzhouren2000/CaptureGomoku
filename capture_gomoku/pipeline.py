"""Resumable AlphaZero/KataGo training pipeline with GitHub Release & local persistence."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .eval import EVAL_CONFIGS, eval_vs_heuristic, eval_vs_model, evaluate_opening_komi
from .github_sync import sync_restore_run, sync_upload_run
from .model import CaptureGomokuNet
from .selfplay import generate_selfplay_iteration
from .train import ReplayBuffer, train_steps


def _mode_defaults(mode: str) -> Dict[str, object]:
    if mode == "smoke":
        return {
            "games_per_iter": 48,
            "sizes_per_iter": 1,
            "full_sims": 96,
            "fast_sims": 24,
            "full_prob": 0.30,
            "num_concurrent": 48,
            "parallel_leaves": 4,
            "train_steps": 60,
            "batch_size": 128,
            "max_buffer_samples": 100_000,
            "eval_every": 1,
            "heur_games_per_cfg": 2,
            "heur_sims": 24,
            "arena_games_per_cfg": 4,
            "arena_sims": 32,
            "allowed_sizes": [7, 9, 11, 13, 15],
        }
    if mode == "train":
        return {
            "games_per_iter": 192,
            "sizes_per_iter": 2,
            "full_sims": 200,
            "fast_sims": 40,
            "full_prob": 0.25,
            "num_concurrent": 96,
            "parallel_leaves": 4,
            "train_steps": 250,
            "batch_size": 256,
            "max_buffer_samples": 350_000,
            "eval_every": 5,
            "heur_games_per_cfg": 4,
            "heur_sims": 48,
            "arena_games_per_cfg": 8,
            "arena_sims": 64,
            "allowed_sizes": [7, 8, 9, 10, 11, 12, 13, 14, 15],
        }
    raise ValueError(f"Unknown mode '{mode}'")


def _compute_lr(it: int, max_iters: int, base_lr: float, warmup_iters: int = 5) -> float:
    if it <= warmup_iters:
        return base_lr * (0.25 + 0.75 * (it / max(1, warmup_iters)))
    progress = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_pipeline(
    drive_dir: Path,
    run_name: str = "main_v1",
    preset: str = "main",
    mode: str = "train",
    max_iters: int = 100,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device_str: Optional[str] = None,
    allowed_sizes: Optional[List[int]] = None,
    games_per_iter: Optional[int] = None,
    sizes_per_iter: Optional[int] = None,
    num_concurrent: Optional[int] = None,
    parallel_leaves: Optional[int] = None,
    train_steps_per_iter: Optional[int] = None,
    compile_mode: Optional[str] = None,
    use_async: bool = True,
    github_repo: str = "",
    sync_every: int = 2,
    max_replay_shards: int = 80,
) -> Path:
    cfg = _mode_defaults(mode)
    if allowed_sizes is not None:
        cfg["allowed_sizes"] = allowed_sizes
    if games_per_iter is not None:
        cfg["games_per_iter"] = games_per_iter
    if sizes_per_iter is not None:
        cfg["sizes_per_iter"] = sizes_per_iter
    if num_concurrent is not None:
        cfg["num_concurrent"] = num_concurrent
    if parallel_leaves is not None:
        cfg["parallel_leaves"] = parallel_leaves
    if train_steps_per_iter is not None:
        cfg["train_steps"] = train_steps_per_iter

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    run_dir = Path(drive_dir) / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    replay_dir = run_dir / "replay"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"

    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if github_repo and gh_token and not latest_path.exists():
        restored = sync_restore_run(github_repo, run_name, run_dir, gh_token)
        if restored:
            print(f"Restored run '{run_name}' from GitHub Release run-{run_name}")

    model = CaptureGomokuNet(preset=preset).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda")
        )
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if compile_mode is None:
        compile_mode = "default" if device.type == "cuda" else "none"

    start_iter = 1
    global_step = 0
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = int(ckpt["iteration"]) + 1
        global_step = int(ckpt["global_step"])
        print(f"Resumed from {latest_path} at iteration {start_iter} (global_step={global_step})")
    else:
        torch.save({"model": ema_model.state_dict(), "preset": preset, "iteration": 0}, best_path)

    best_model = CaptureGomokuNet(preset=preset).to(device)
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    best_model.load_state_dict(best_ckpt["model"])
    best_model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Pipeline start: run={run_name}, preset={preset} ({n_params:,} params), "
        f"mode={mode}, device={device}, iters={start_iter}..{max_iters}, "
        f"concurrent={cfg['num_concurrent']}, leaves={cfg['parallel_leaves']}, "
        f"sizes_per_iter={cfg['sizes_per_iter']}"
    )

    buffer = ReplayBuffer(max_samples=int(cfg["max_buffer_samples"]))

    for it in range(start_iter, max_iters + 1):
        t_iter = time.perf_counter()
        cur_lr = _compute_lr(it, max_iters, lr) if mode == "train" else lr
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        sp_stats = generate_selfplay_iteration(
            model=ema_model,
            device=device,
            out_dir=replay_dir,
            iteration=it,
            num_games=int(cfg["games_per_iter"]),
            full_sims=int(cfg["full_sims"]),
            fast_sims=int(cfg["fast_sims"]),
            full_prob=float(cfg["full_prob"]),
            num_concurrent=int(cfg["num_concurrent"]),
            parallel_leaves=int(cfg["parallel_leaves"]),
            allowed_sizes=list(cfg["allowed_sizes"]),
            sizes_per_iter=int(cfg["sizes_per_iter"]),
            compile_mode=compile_mode,
            use_async=use_async,
            seed=seed,
        )

        buf_count = buffer.load_from_dir(replay_dir, max_shards=400)
        tr_stats, global_step = train_steps(
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            buffer=buffer,
            device=device,
            num_steps=int(cfg["train_steps"]),
            batch_size=int(cfg["batch_size"]),
            global_step=global_step,
            seed=seed + it,
        )

        record: Dict[str, object] = {
            "iteration": it,
            "global_step": global_step,
            "preset": preset,
            "has_cpp": sp_stats["has_cpp_engine"],
            "buffer_samples": buf_count,
            "sp_games": sp_stats["total_games"],
            "sp_samples": sp_stats["total_samples"],
            "sp_policy_samples": sp_stats["total_policy_samples"],
            "sp_nn_evals": sp_stats["total_nn_evals"],
            "sp_black_wins": sp_stats["black_wins"],
            "sp_white_wins": sp_stats["white_wins"],
            "sp_draws": sp_stats["draws"],
            "sp_avg_plies": round(float(sp_stats["avg_plies"]), 2),
            "sp_evals_per_sec": round(float(sp_stats["evals_per_sec"]), 1),
            "sp_games_per_min": round(float(sp_stats["games_per_min"]), 2),
            "train_loss": round(float(tr_stats["train_loss"]), 4),
            "policy_loss": round(float(tr_stats["policy_loss"]), 4),
            "value_loss": round(float(tr_stats["value_loss"]), 4),
            "aux_loss": round(float(tr_stats["aux_loss"]), 4),
            "train_samples_per_sec": round(float(tr_stats["samples_per_sec"]), 1),
        }

        if it % int(cfg["eval_every"]) == 0 or it == max_iters:
            eval_cfgs = EVAL_CONFIGS if mode == "train" else [(7, 15, 15), (9, 20, 20), (11, 25, 25)]
            h_res = eval_vs_heuristic(
                ema_model,
                device,
                configs=eval_cfgs,
                games_per_config=int(cfg["heur_games_per_cfg"]),
                num_sims=int(cfg["heur_sims"]),
                seed=seed + it * 17,
            )
            record["vs_heur_score"] = round(float(h_res["win_score"]), 4)
            record["vs_heur_detail"] = h_res["per_config"]

            a_res = eval_vs_model(
                ema_model,
                best_model,
                device,
                configs=eval_cfgs,
                games_per_config=int(cfg["arena_games_per_cfg"]),
                num_sims=int(cfg["arena_sims"]),
                seed=seed + it * 31,
            )
            record["vs_best_score"] = round(float(a_res["win_score"]), 4)
            if float(a_res["win_score"]) >= 0.55:
                torch.save({"model": ema_model.state_dict(), "preset": preset, "iteration": it}, best_path)
                best_model.load_state_dict(ema_model.state_dict())
                record["promoted_best"] = True
            else:
                record["promoted_best"] = False

            komi_probe = evaluate_opening_komi(ema_model, device, num_sims=32 if mode == "smoke" else 96)
            (run_dir / "opening_komi_probe.json").write_text(
                json.dumps(komi_probe, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        record["iter_total_sec"] = round(time.perf_counter() - t_iter, 2)

        torch.save(
            {
                "iteration": it,
                "global_step": global_step,
                "preset": preset,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            latest_path,
        )

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[Iter {it:03d}] evals/s={record['sp_evals_per_sec']} | "
            f"games/m={record['sp_games_per_min']} | "
            f"loss={record['train_loss']:.4f} (pol={record['policy_loss']:.4f}, val={record['value_loss']:.4f}) | "
            f"vs_heur={record.get('vs_heur_score', '-')} | vs_best={record.get('vs_best_score', '-')}"
        )

        if github_repo and gh_token and ((it % max(1, sync_every) == 0) or (it == max_iters)):
            sync_upload_run(
                github_repo,
                run_name,
                run_dir,
                gh_token,
                max_replay_shards=max_replay_shards,
            )
            print(f"[Iter {it:03d}] Synced checkpoints & metrics to GitHub ({github_repo} / run-{run_name})")

    if not (run_dir / "opening_komi_probe.json").exists():
        komi_probe = evaluate_opening_komi(ema_model, device, num_sims=32 if mode == "smoke" else 96)
        (run_dir / "opening_komi_probe.json").write_text(
            json.dumps(komi_probe, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"Finished pipeline run '{run_name}'. Metrics: {metrics_path}")
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="CaptureGomoku KataGo-Transformer Training Pipeline")
    parser.add_argument("--drive-dir", type=str, required=True, help="Local working root directory")
    parser.add_argument("--run-name", type=str, default="main_v1")
    parser.add_argument("--preset", type=str, default="main", choices=["tiny", "small", "main", "large"])
    parser.add_argument("--mode", type=str, default="train", choices=["smoke", "train"])
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--github-repo", type=str, default="", help="Private repo owner/name for zero-click sync")
    parser.add_argument("--sync-every", type=int, default=2)
    parser.add_argument("--sizes-per-iter", type=int, default=None)
    parser.add_argument("--num-concurrent", type=int, default=None)
    parser.add_argument("--parallel-leaves", type=int, default=None)
    parser.add_argument("--games-per-iter", type=int, default=None)
    parser.add_argument("--max-replay-shards", type=int, default=80)
    parser.add_argument("--compile-mode", type=str, default=None, choices=["none", "default", "reduce-overhead"])
    parser.add_argument("--no-async", action="store_true")
    args = parser.parse_args()

    run_pipeline(
        drive_dir=Path(args.drive_dir),
        run_name=args.run_name,
        preset=args.preset,
        mode=args.mode,
        max_iters=args.max_iters,
        lr=args.lr,
        seed=args.seed,
        github_repo=args.github_repo,
        sync_every=args.sync_every,
        sizes_per_iter=args.sizes_per_iter,
        num_concurrent=args.num_concurrent,
        parallel_leaves=args.parallel_leaves,
        games_per_iter=args.games_per_iter,
        max_replay_shards=args.max_replay_shards,
        compile_mode=args.compile_mode,
        use_async=(not args.no_async),
    )


if __name__ == "__main__":
    main()
