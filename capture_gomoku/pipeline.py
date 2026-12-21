"""Resumable AlphaZero/KataGo curriculum pipeline with anchor Elo & GitHub Pages dashboard sync."""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .engine import get_optimal_amp_dtype
from .eval import EVAL_CONFIGS, eval_vs_heuristic, eval_vs_model, evaluate_opening_komi
from .github_sync import sync_download_init_checkpoint, sync_restore_run, sync_upload_run
from .model import CaptureGomokuNet
from .selfplay import DEFAULT_SIZE_WEIGHTS, generate_selfplay_iteration
from .train import ReplayBuffer, eval_validation_shards, train_steps

STAGE1_WEIGHTS: Dict[int, float] = {7: 2.5, 9: 2.5, 11: 2.0, 13: 1.5, 15: 1.5}
STAGE2_WEIGHTS: Dict[int, float] = {7: 6.0, 9: 10.0, 11: 14.0, 13: 15.0, 15: 55.0}
STAGE23_WEIGHTS: Dict[int, float] = {
    7: 4.0,
    9: 6.0,
    11: 8.0,
    13: 12.0,
    15: 70.0,
}


def _stage_defaults(stage: str) -> Dict[str, object]:
    if stage == "smoke":
        return {
            "games_per_iter": 48,
            "sizes_per_iter": 1,
            "size_weights": DEFAULT_SIZE_WEIGHTS,
            "full_sims": 96,
            "fast_sims": 24,
            "full_prob": 0.30,
            "num_concurrent": 48,
            "parallel_leaves": 4,
            "temp_moves": 20,
            "late_temp": 0.15,
            "train_steps": 60,
            "target_sample_reuse": None,
            "batch_size": 128,
            "max_buffer_samples": 100_000,
            "lr": 3e-4,
            "eval_every": 1,
            "anchor_every": 2,
            "heur_games_per_cfg": 2,
            "heur_sims": 12,
            "arena_games_per_cfg": 2,
            "arena_sims": 16,
            "allowed_sizes": [7, 9, 11, 13, 15],
        }
    if stage == "stage1":
        return {
            "games_per_iter": 192,
            "sizes_per_iter": 2,
            "size_weights": STAGE1_WEIGHTS,
            "full_sims": 180,
            "fast_sims": 36,
            "full_prob": 0.32,
            "num_concurrent": 96,
            "parallel_leaves": 4,
            "temp_moves": 20,
            "late_temp": 0.15,
            "train_steps": 240,
            "target_sample_reuse": 1.5,
            "min_train_steps": 60,
            "max_train_steps": 300,
            "batch_size": 256,
            "max_buffer_samples": 240_000,
            "lr": 2.5e-4,
            "eval_every": 5,
            "anchor_every": 10,
            "heur_games_per_cfg": 2,
            "heur_sims": 32,
            "arena_games_per_cfg": 10,
            "arena_sims": 48,
            "allowed_sizes": [7, 9, 11],
        }
    if stage == "stage2":
        return {
            "games_per_iter": 160,
            "sizes_per_iter": 2,
            "size_weights": STAGE2_WEIGHTS,
            "full_sims": 220,
            "fast_sims": 56,
            "full_prob": 0.30,
            "num_concurrent": 96,
            "parallel_leaves": 4,
            "temp_moves": 16,
            "late_temp": 0.10,
            "train_steps": 320,
            "target_sample_reuse": 1.2,
            "min_train_steps": 60,
            "max_train_steps": 320,
            "batch_size": 256,
            "max_buffer_samples": 480_000,
            "lr": 1.6e-4,
            "eval_every": 5,
            "anchor_every": 15,
            "heur_games_per_cfg": 2,
            "heur_sims": 32,
            "arena_games_per_cfg": 12,
            "arena_sims": 64,
            "allowed_sizes": [7, 9, 11, 13, 15],
        }
    if stage == "stage3":
        return {
            "games_per_iter": 140,
            "sizes_per_iter": 2,
            "size_weights": STAGE23_WEIGHTS,
            "full_sims": 280,
            "fast_sims": 64,
            "full_prob": 0.30,
            "num_concurrent": 96,
            "parallel_leaves": 4,
            "temp_moves": 12,
            "late_temp": 0.08,
            "train_steps": 360,
            "target_sample_reuse": 1.1,
            "min_train_steps": 60,
            "max_train_steps": 320,
            "batch_size": 256,
            "max_buffer_samples": 600_000,
            "lr": 1.2e-4,
            "eval_every": 5,
            "anchor_every": 15,
            "heur_games_per_cfg": 2,
            "heur_sims": 48,
            "arena_games_per_cfg": 12,
            "arena_sims": 80,
            "allowed_sizes": [7, 9, 11, 13, 15],
        }
    if stage == "finetune":
        return {
            "games_per_iter": 112,
            "sizes_per_iter": 2,
            "size_weights": STAGE23_WEIGHTS,
            "full_sims": 512,
            "fast_sims": 112,
            "full_prob": 0.35,
            "num_concurrent": 96,
            "parallel_leaves": 4,
            "temp_moves": 8,
            "late_temp": 0.05,
            "train_steps": 260,
            "target_sample_reuse": 1.0,
            "min_train_steps": 60,
            "max_train_steps": 260,
            "batch_size": 256,
            "max_buffer_samples": 360_000,
            "lr": 5e-5,
            "eval_every": 5,
            "anchor_every": 15,
            "heur_games_per_cfg": 2,
            "heur_sims": 48,
            "arena_games_per_cfg": 12,
            "arena_sims": 112,
            "allowed_sizes": [7, 9, 11, 13, 15],
        }
    if stage == "train":
        return _stage_defaults("stage2")
    raise ValueError(f"Unknown mode/stage '{stage}'")


def estimate_cu_per_hour(device: torch.device) -> float:
    """Estimate Colab Compute Units per hour from GPU device name."""
    if device.type != "cuda":
        return 0.1
    name = torch.cuda.get_device_name(device).upper()
    if "H100" in name:
        return 25.0
    if "A100" in name:
        return 12.5
    if "L4" in name:
        return 5.0
    if "G4" in name:
        return 4.5
    if "T4" in name:
        return 1.35
    return 4.0


def compute_adaptive_train_steps(
    sp_samples: int,
    batch_size: int,
    target_reuse: float,
    min_steps: int,
    max_steps: int,
) -> int:
    """Choose gradient updates proportional to fresh self-play samples to prevent value overfitting."""
    raw = int(round((float(sp_samples) * float(target_reuse)) / max(1, int(batch_size))))
    return max(int(min_steps), min(int(max_steps), raw))


def resolve_active_stage(
    mode: str,
    iteration: int,
    cu_used: float = 0.0,
    max_cu: float = 30.0,
    start_cu: float = 0.0,
    skip_stage1: bool = False,
) -> str:
    if mode == "auto":
        if max_cu > 0:
            span = max(1e-6, float(max_cu) - float(start_cu))
            progress = (float(cu_used) - float(start_cu)) / span
            if skip_stage1:
                if progress < 0.45:
                    return "stage2"
                return "stage3"
            if progress < 0.15:
                return "stage1"
            if progress < 0.55:
                return "stage2"
            return "stage3"
        if skip_stage1:
            if iteration <= 100:
                return "stage2"
            return "stage3"
        if iteration <= 100:
            return "stage1"
        if iteration <= 350:
            return "stage2"
        return "stage3"
    return mode


def _compute_lr(
    it: int,
    max_iters: int,
    base_lr: float,
    mode: str,
    warmup_iters: int = 5,
    cu_progress: Optional[float] = None,
) -> float:
    if mode == "smoke":
        return base_lr
    if mode == "finetune":
        if cu_progress is not None:
            p = min(1.0, max(0.0, float(cu_progress)))
        else:
            p = min(1.0, max(0.0, (it - 1) / max(1, max_iters - 1)))
        return base_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * p)))
    if it <= warmup_iters:
        return base_lr * (0.25 + 0.75 * (it / max(1, warmup_iters)))
    if mode == "auto":
        if cu_progress is not None:
            p = min(1.0, max(0.0, float(cu_progress)))
            return base_lr * (0.60 + 0.40 * 0.5 * (1.0 + math.cos(math.pi * p)))
        return base_lr
    progress = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _score_to_elo(anchor_elo: float, score: float) -> float:
    p = max(0.04, min(0.96, float(score)))
    return anchor_elo + 400.0 * math.log10(p / (1.0 - p))


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_json_or(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def run_pipeline(
    drive_dir: Path,
    run_name: str = "main_v1",
    preset: str = "main",
    mode: str = "auto",
    max_iters: int = 100,
    lr: Optional[float] = None,
    weight_decay: float = 3e-4,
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
    dashboard_repo: str = "",
    sync_every: int = 1,
    max_replay_shards: int = 120,
    max_cu: float = 30.0,
    cu_per_hour: Optional[float] = None,
    init_cu_used: float = 0.0,
    init_from_run: str = "",
    init_from_path: str = "",
    skip_stage1: bool = False,
    reset_value_head: bool = False,
    reset_to_best: bool = False,
) -> Path:
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    run_dir = Path(drive_dir) / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    replay_dir = run_dir / "replay"
    dash_dir = run_dir / "dashboard_data"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)
    dash_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics.jsonl"
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    anchors_path = run_dir / "anchors.json"
    budget_path = run_dir / "budget.json"
    komi_stats_path = dash_dir / "komi_stats.json"
    games_json_path = dash_dir / "games.json"

    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if github_repo and gh_token and not latest_path.exists():
        restored = sync_restore_run(github_repo, run_name, run_dir, gh_token)
        if restored:
            print(f"Restored run '{run_name}' from GitHub Release run-{run_name}")

    model = CaptureGomokuNet(preset=preset).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    init_lr = lr if lr is not None else float(_stage_defaults(resolve_active_stage(mode, 1, skip_stage1=skip_stage1))["lr"])
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "norm" not in n.lower()]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and not (p.ndim >= 2 and "norm" not in n.lower())]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    try:
        optimizer = torch.optim.AdamW(
            param_groups, lr=init_lr, fused=(device.type == "cuda")
        )
    except TypeError:
        optimizer = torch.optim.AdamW(param_groups, lr=init_lr)

    if compile_mode is None:
        compile_mode = "none"

    use_scaler = (device.type == "cuda") and (get_optimal_amp_dtype(device) == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_iter = 1
    global_step = 0
    restored_seen_samples = 0
    ckpt = None
    if latest_path.exists():
        try:
            ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        except Exception as exc:
            print(f"[WARN] Corrupted local checkpoint {latest_path}: {exc}")
            latest_path.unlink(missing_ok=True)
            if github_repo and gh_token:
                if sync_restore_run(github_repo, run_name, run_dir, gh_token) and latest_path.exists():
                    try:
                        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
                        print(f"Recovered corrupted checkpoint from GitHub Release run-{run_name}")
                    except Exception as exc2:
                        print(f"[WARN] Restored checkpoint also unreadable: {exc2}")
                        ckpt = None
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_iter = int(ckpt["iteration"]) + 1
        global_step = int(ckpt["global_step"])
        restored_seen_samples = int(ckpt.get("total_seen_samples", 0))
        print(f"Resumed from {latest_path} at iteration {start_iter} (global_step={global_step})")
    elif init_from_path or init_from_run:
        # Clean warm-start from another run's weights (fresh optimizer, replay buffer, anchors & iteration counter).
        src_file: Optional[Path] = None
        tmp_src = ckpt_dir / "_init_source.pt"
        if init_from_path:
            cand = Path(init_from_path)
            if cand.exists():
                src_file = cand
            else:
                print(f"[WARN] init_from_path not found: {cand}")
        elif init_from_run and github_repo and gh_token:
            if sync_download_init_checkpoint(github_repo, init_from_run, tmp_src, gh_token):
                src_file = tmp_src
            else:
                print(f"[WARN] Could not download init checkpoint from release run-{init_from_run}")
        if src_file is not None:
            try:
                src_ckpt = torch.load(src_file, map_location=device, weights_only=False)
                src_state = src_ckpt.get("ema_model", src_ckpt.get("model"))
                if src_state is None:
                    raise ValueError("Source checkpoint missing both ema_model and model state_dict")
                model.load_state_dict(src_state, strict=True)
                ema_model.load_state_dict(src_state, strict=True)
                if reset_value_head:
                    for layer in model.value_head:
                        if hasattr(layer, "reset_parameters"):
                            layer.reset_parameters()
                    ema_model.value_head.load_state_dict(model.value_head.state_dict())
                print(
                    f"Warm-started weights from {src_file} (source_iter={src_ckpt.get('iteration', '?')}, "
                    f"reset_value_head={reset_value_head})"
                )
            except Exception as exc:
                print(f"[WARN] Failed to warm-start from {src_file}: {exc}")
            finally:
                tmp_src.unlink(missing_ok=True)

    best_model = CaptureGomokuNet(preset=preset).to(device)
    best_ckpt = None
    if best_path.exists():
        try:
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        except Exception as exc:
            print(f"[WARN] Corrupted local best.pt ({exc}); re-initializing from ema_model.")
            best_path.unlink(missing_ok=True)
    if best_ckpt is None:
        best_ckpt = {"model": ema_model.state_dict(), "preset": preset, "iteration": max(0, start_iter - 1)}
        _atomic_torch_save(best_ckpt, best_path)
    best_model.load_state_dict(best_ckpt["model"])
    best_model.eval()

    komi_stats = _load_json_or(
        komi_stats_path,
        {
            "total_games": 0,
            "total_captures": 0,
            "max_chain_seen": 0,
            "term_counts": {"wiped_out": 0, "reserve_exhausted": 0, "board_full": 0, "max_plies": 0},
            "buckets": {},
        },
    )
    rolling_games: List[Dict[str, object]] = _load_json_or(games_json_path, [])

    all_metrics: List[Dict[str, object]] = []
    if metrics_path.exists():
        seen_iters: set[int] = set()
        raw_lines = metrics_path.read_text(encoding="utf-8").splitlines()
        cleaned_rows: List[Dict[str, object]] = []
        had_orphans = False
        for line in raw_lines:
            if line.strip():
                try:
                    row = json.loads(line)
                    row_it = row.get("iteration")
                    if isinstance(row_it, int) and (row_it >= start_iter or row_it in seen_iters):
                        had_orphans = True
                        continue
                    if isinstance(row_it, int):
                        seen_iters.add(row_it)
                    cleaned_rows.append(row)
                except Exception:
                    had_orphans = True
        all_metrics = cleaned_rows
        if had_orphans and start_iter > 1:
            rewritten = "\n".join(json.dumps(r, ensure_ascii=False) for r in all_metrics)
            if rewritten:
                rewritten += "\n"
            _atomic_write_text(metrics_path, rewritten)

    anchors: List[Dict[str, object]] = _load_json_or(anchors_path, [])
    if not anchors:
        a1_file = "anchor_iter_0000.pt"
        _atomic_torch_save({"model": ema_model.state_dict(), "preset": preset, "iteration": 0}, ckpt_dir / a1_file)
        anchors = [{"iteration": 0, "elo": 0.0, "file": a1_file}]
        _atomic_write_text(anchors_path, json.dumps(anchors, indent=2))

    anchor_model = CaptureGomokuNet(preset=preset).to(device)
    cur_anchor = anchors[-1]
    anchor_file_path = ckpt_dir / str(cur_anchor["file"])
    anchor_loaded = False
    if anchor_file_path.exists():
        try:
            a_ckpt = torch.load(anchor_file_path, map_location=device, weights_only=False)
            anchor_model.load_state_dict(a_ckpt["model"])
            anchor_loaded = True
        except Exception as exc:
            print(f"[WARN] Corrupted anchor checkpoint {anchor_file_path}: {exc}")
            anchor_file_path.unlink(missing_ok=True)
    if not anchor_loaded:
        # Fallback to best_model and align anchor Elo with latest recorded Elo to prevent drift.
        anchor_model.load_state_dict(best_model.state_dict())
        fallback_elo = next(
            (float(m["elo_estimate"]) for m in reversed(all_metrics) if "elo_estimate" in m),
            float(cur_anchor.get("elo", 0.0)),
        )
        fallback_iter = max(0, start_iter - 1)
        fallback_file = f"anchor_iter_{fallback_iter:04d}.pt"
        _atomic_torch_save({"model": best_model.state_dict(), "preset": preset, "iteration": fallback_iter}, ckpt_dir / fallback_file)
        anchors.append({"iteration": fallback_iter, "elo": round(fallback_elo, 1), "file": fallback_file})
        _atomic_write_text(anchors_path, json.dumps(anchors, indent=2))
    anchor_model.eval()

    effective_cu_rate = float(cu_per_hour) if cu_per_hour is not None else estimate_cu_per_hour(device)
    gpu_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    budget = _load_json_or(
        budget_path,
        {
            "start_cu": float(init_cu_used),
            "cu_used": float(init_cu_used),
            "max_cu": float(max_cu),
            "gpu_name": gpu_label,
            "cu_per_hour": effective_cu_rate,
        },
    )
    budget.setdefault("start_cu", float(init_cu_used))
    budget["max_cu"] = float(max_cu)
    budget["gpu_name"] = gpu_label
    budget["cu_per_hour"] = effective_cu_rate
    _atomic_write_text(budget_path, json.dumps(budget, indent=2))

    if mode == "finetune" and (
        budget.get("finetune_start_cu") is None
        or int(budget.get("finetune_reset_iter", -1)) >= start_iter
    ):
        if budget.get("finetune_start_cu") is None:
            budget["finetune_start_cu"] = round(float(budget["cu_used"]), 4)
        budget["finetune_reset_iter"] = int(start_iter)
        if reset_to_best and ckpt is not None and best_path.exists():
            model.load_state_dict(best_model.state_dict())
            ema_model.load_state_dict(best_model.state_dict())
            optimizer.state.clear()
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            best_iter_src = best_ckpt.get("iteration", "?") if isinstance(best_ckpt, dict) else "?"
            budget["finetune_reset_from_best_iter"] = best_iter_src
            print(
                f"[FINETUNE] Reset model & EMA weights to best.pt (iter={best_iter_src}) "
                f"and cleared optimizer state before iter {start_iter} "
                f"(finetune_start_cu={float(budget['finetune_start_cu']):.3f}/{max_cu:.2f})."
            )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Pipeline start: run={run_name}, preset={preset} ({n_params:,} params), "
        f"mode={mode}, device={device} ({gpu_label}, ~{effective_cu_rate:.2f} CU/hr), "
        f"budget={budget['cu_used']:.2f}/{max_cu:.2f} CU, iters={start_iter}..{max_iters}"
    )

    buffer = ReplayBuffer(
        max_samples=int(
            _stage_defaults(
                resolve_active_stage(
                    mode,
                    start_iter,
                    float(budget["cu_used"]),
                    float(max_cu),
                    float(budget.get("start_cu", 0.0)),
                    skip_stage1=skip_stage1,
                )
            )["max_buffer_samples"]
        ),
        initial_seen_samples=restored_seen_samples,
    )
    if start_iter > 1:
        # Remove orphan shards from a previous crashed attempt at iteration >= start_iter
        # so changing allowed_sizes/sizes_per_iter on resume cannot mix stale shards in.
        if replay_dir.exists():
            for fp in replay_dir.glob("iter_*.npz"):
                parts = fp.stem.split("_")
                try:
                    shard_it = int(parts[1]) if len(parts) >= 2 and parts[0] == "iter" else None
                except ValueError:
                    shard_it = None
                if shard_it is not None and shard_it >= start_iter:
                    fp.unlink(missing_ok=True)
        buffer.load_from_dir(replay_dir, max_iter=start_iter - 1)

    for it in range(start_iter, max_iters + 1):
        if max_cu > 0 and float(budget["cu_used"]) >= float(max_cu):
            print(f"[BUDGET] Reached hard cap {float(budget['cu_used']):.2f} / {max_cu:.2f} CU. Exiting cleanly.")
            break
        t_iter = time.perf_counter()
        active_stage = resolve_active_stage(
            mode,
            it,
            float(budget["cu_used"]),
            float(max_cu),
            float(budget.get("start_cu", 0.0)),
            skip_stage1=skip_stage1,
        )
        cfg = _stage_defaults(active_stage)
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

        buffer.max_samples = int(cfg["max_buffer_samples"])
        base_lr = lr if lr is not None else float(cfg["lr"])
        cu_progress: Optional[float] = None
        if max_cu > 0:
            if active_stage == "finetune" and budget.get("finetune_start_cu") is not None:
                base_cu = float(budget["finetune_start_cu"])
            else:
                base_cu = float(budget.get("start_cu", 0.0))
            span = max(1e-6, float(max_cu) - base_cu)
            cu_progress = (float(budget["cu_used"]) - base_cu) / span
        cur_lr = _compute_lr(it, max_iters, base_lr, mode, cu_progress=cu_progress)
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
            temp_moves=int(cfg["temp_moves"]),
            late_temp=float(cfg["late_temp"]),
            allowed_sizes=list(cfg["allowed_sizes"]),
            sizes_per_iter=int(cfg["sizes_per_iter"]),
            size_weights=cfg["size_weights"],  # type: ignore[arg-type]
            compile_mode=compile_mode,
            use_async=use_async,
            seed=seed,
        )

        buf_count = buffer.load_from_dir(replay_dir, max_shards=400)
        if train_steps_per_iter is not None:
            active_train_steps = int(train_steps_per_iter)
        elif cfg.get("target_sample_reuse") is not None:
            active_train_steps = compute_adaptive_train_steps(
                sp_samples=int(sp_stats["total_samples"]),
                batch_size=int(cfg["batch_size"]),
                target_reuse=float(cfg["target_sample_reuse"]),
                min_steps=int(cfg["min_train_steps"]),
                max_steps=int(cfg["max_train_steps"]),
            )
        else:
            active_train_steps = int(cfg["train_steps"])

        # Out-of-sample validation on newly generated shards before training on them
        val_stats = eval_validation_shards(
            ema_model,
            list(sp_stats.get("shard_paths", [])),
            device,
            batch_size=int(cfg["batch_size"]),
            max_batches=16,
            seed=seed + it,
        )

        tr_stats, global_step = train_steps(
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            buffer=buffer,
            device=device,
            num_steps=active_train_steps,
            batch_size=int(cfg["batch_size"]),
            global_step=global_step,
            seed=seed + it,
            scaler=scaler,
        )

        # Accumulate game analytics & rolling replays
        komi_stats["total_games"] = int(komi_stats["total_games"]) + int(sp_stats["total_games"])
        komi_stats["total_captures"] = int(komi_stats["total_captures"]) + int(
            round(float(sp_stats["avg_captures"]) * int(sp_stats["total_games"]))
        )
        komi_stats["max_chain_seen"] = max(int(komi_stats["max_chain_seen"]), int(sp_stats["max_chain_seen"]))
        for k_tc, v_tc in sp_stats["term_counts"].items():  # type: ignore[union-attr]
            komi_stats["term_counts"][k_tc] = int(komi_stats["term_counts"].get(k_tc, 0)) + int(v_tc)
        for kb_k, kb_v in sp_stats["komi_buckets"].items():  # type: ignore[union-attr]
            cur_b = komi_stats["buckets"].setdefault(
                kb_k, {"games": 0, "black_wins": 0, "white_wins": 0, "draws": 0}
            )
            cur_b["games"] += int(kb_v["games"])
            cur_b["black_wins"] += int(kb_v["black_wins"])
            cur_b["white_wins"] += int(kb_v["white_wins"])
            cur_b["draws"] += int(kb_v["draws"])

        new_replays = list(sp_stats.get("sample_replays", []))
        if new_replays:
            rolling_games = (rolling_games + new_replays)[-30:]

        record: Dict[str, object] = {
            "iteration": it,
            "stage": active_stage,
            "global_step": global_step,
            "lr": round(cur_lr, 6),
            "preset": preset,
            "n_params": n_params,
            "has_cpp": sp_stats["has_cpp_engine"],
            "train_steps": active_train_steps,
            "buffer_samples": buf_count,
            "sp_games": sp_stats["total_games"],
            "sp_samples": sp_stats["total_samples"],
            "sp_policy_samples": sp_stats["total_policy_samples"],
            "sp_nn_evals": sp_stats["total_nn_evals"],
            "sp_black_wins": sp_stats["black_wins"],
            "sp_white_wins": sp_stats["white_wins"],
            "sp_draws": sp_stats["draws"],
            "sp_avg_plies": round(float(sp_stats["avg_plies"]), 2),
            "avg_captures": round(float(sp_stats["avg_captures"]), 2),
            "avg_max_chain": round(float(sp_stats["avg_max_chain"]), 2),
            "max_chain_seen": int(sp_stats["max_chain_seen"]),
            "term_counts": sp_stats["term_counts"],
            "sp_evals_per_sec": round(float(sp_stats["evals_per_sec"]), 1),
            "sp_games_per_min": round(float(sp_stats["games_per_min"]), 2),
            "train_loss": round(float(tr_stats["train_loss"]), 4),
            "policy_loss": round(float(tr_stats["policy_loss"]), 4),
            "value_loss": round(float(tr_stats["value_loss"]), 4),
            "aux_loss": round(float(tr_stats["aux_loss"]), 4),
            "train_samples_per_sec": round(float(tr_stats["samples_per_sec"]), 1),
        }
        if val_stats:
            record["val_loss"] = round(float(val_stats["val_loss"]), 4)
            record["val_policy_loss"] = round(float(val_stats["val_policy_loss"]), 4)
            record["val_value_loss"] = round(float(val_stats["val_value_loss"]), 4)
            record["val_aux_loss"] = round(float(val_stats["val_aux_loss"]), 4)
            record["val_value_acc"] = round(float(val_stats["val_value_acc"]), 4)

        do_eval = (it % int(cfg["eval_every"]) == 0) or (it == max_iters) or (it <= 2 and active_stage != "smoke")
        if do_eval:
            if active_stage == "smoke":
                eval_cfgs = [(7, 15, 15), (9, 20, 20), (11, 25, 25)]
            else:
                stage_allowed = set(int(x) for x in cfg["allowed_sizes"])  # type: ignore[arg-type]
                eval_cfgs = [c for c in EVAL_CONFIGS if c[0] in stage_allowed] or EVAL_CONFIGS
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
            if float(a_res["win_score"]) >= 0.575:
                _atomic_torch_save({"model": ema_model.state_dict(), "preset": preset, "iteration": it}, best_path)
                best_model.load_state_dict(ema_model.state_dict())
                record["promoted_best"] = True
            else:
                record["promoted_best"] = False

            cur_anchor = anchors[-1]
            anc_res = eval_vs_model(
                ema_model,
                anchor_model,
                device,
                configs=eval_cfgs,
                games_per_config=int(cfg["arena_games_per_cfg"]),
                num_sims=int(cfg["arena_sims"]),
                seed=seed + it * 53,
            )
            anc_score = float(anc_res["win_score"])
            est_elo = _score_to_elo(float(cur_anchor["elo"]), anc_score)
            record["anchor_iter"] = int(cur_anchor["iteration"])
            record["vs_anchor_score"] = round(anc_score, 4)
            record["elo_estimate"] = round(est_elo, 1)

            if (
                (bool(record.get("promoted_best")) and anc_score >= 0.62 and (it - int(cur_anchor["iteration"]) >= int(cfg["anchor_every"])))
                or (anc_score >= 0.85 and (it - int(cur_anchor["iteration"]) >= int(cfg["anchor_every"])))
                or (int(cur_anchor["iteration"]) == 0 and it >= 5 and anc_score >= 0.95)
            ):
                new_a_file = f"anchor_iter_{it:04d}.pt"
                _atomic_torch_save({"model": ema_model.state_dict(), "preset": preset, "iteration": it}, ckpt_dir / new_a_file)
                anchors.append({"iteration": it, "elo": round(est_elo, 1), "file": new_a_file})
                _atomic_write_text(anchors_path, json.dumps(anchors, indent=2))
                anchor_model.load_state_dict(ema_model.state_dict())

            komi_probe = evaluate_opening_komi(ema_model, device, num_sims=32 if active_stage == "smoke" else 96)
            komi_probe_json = json.dumps(komi_probe, indent=2, ensure_ascii=False)
            _atomic_write_text(run_dir / "opening_komi_probe.json", komi_probe_json)
            _atomic_write_text(dash_dir / "opening_komi.json", komi_probe_json)

        iter_sec = time.perf_counter() - t_iter
        iter_cu = (iter_sec / 3600.0) * effective_cu_rate
        budget["cu_used"] = round(float(budget["cu_used"]) + iter_cu, 4)
        _atomic_write_text(budget_path, json.dumps(budget, indent=2))

        record["iter_total_sec"] = round(iter_sec, 2)
        record["iter_cu"] = round(iter_cu, 4)
        record["cu_used"] = round(float(budget["cu_used"]), 3)
        record["max_cu"] = round(float(max_cu), 2)

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        all_metrics.append(record)

        # Write dashboard_data bundle atomically BEFORE committing latest.pt
        _atomic_write_text(komi_stats_path, json.dumps(komi_stats, indent=2, ensure_ascii=False))
        _atomic_write_text(games_json_path, json.dumps(rolling_games, ensure_ascii=False, separators=(",", ":")))
        _atomic_write_text(dash_dir / "metrics.json", json.dumps(all_metrics, ensure_ascii=False))
        if not (dash_dir / "opening_komi.json").exists():
            komi_probe = evaluate_opening_komi(ema_model, device, num_sims=32 if active_stage == "smoke" else 96)
            _atomic_write_text(dash_dir / "opening_komi.json", json.dumps(komi_probe, indent=2, ensure_ascii=False))

        latest_elo = next((m["elo_estimate"] for m in reversed(all_metrics) if "elo_estimate" in m), 0.0)
        latest_heur = next((m["vs_heur_score"] for m in reversed(all_metrics) if "vs_heur_score" in m), None)
        summary = {
            "run_name": run_name,
            "preset": preset,
            "n_params": n_params,
            "mode": mode,
            "stage": active_stage,
            "iteration": it,
            "max_iters": max_iters,
            "total_games": int(komi_stats["total_games"]),
            "elo_estimate": latest_elo,
            "vs_heur_score": latest_heur,
            "sp_evals_per_sec": record["sp_evals_per_sec"],
            "sp_games_per_min": record["sp_games_per_min"],
            "train_loss": record["train_loss"],
            "policy_loss": record["policy_loss"],
            "value_loss": record["value_loss"],
            "val_value_loss": record.get("val_value_loss"),
            "val_policy_loss": record.get("val_policy_loss"),
            "aux_loss": record["aux_loss"],
            "avg_captures": record["avg_captures"],
            "max_chain_seen": int(komi_stats["max_chain_seen"]),
            "cu_used": record["cu_used"],
            "max_cu": record["max_cu"],
            "gpu_name": gpu_label,
            "updated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
        _atomic_write_text(dash_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))

        # Commit latest.pt last so a crash mid-save never skips recording metrics/stats for iteration `it`.
        _atomic_torch_save(
            {
                "iteration": it,
                "global_step": global_step,
                "preset": preset,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "total_seen_samples": buffer.total_seen_samples,
            },
            latest_path,
        )

        val_oos_str = f", val_oos={record['val_value_loss']:.4f}" if "val_value_loss" in record else ""
        print(
            f"[Iter {it:03d} | {active_stage}] evals/s={record['sp_evals_per_sec']} | "
            f"games/m={record['sp_games_per_min']} | "
            f"loss={record['train_loss']:.4f} (pol={record['policy_loss']:.4f}, val={record['value_loss']:.4f}{val_oos_str}) | "
            f"elo={record.get('elo_estimate', '-')} | vs_heur={record.get('vs_heur_score', '-')} | "
            f"cu={record['cu_used']:.2f}/{record['max_cu']:.1f}"
        )

        budget_hit = (max_cu > 0) and (float(budget["cu_used"]) >= float(max_cu))
        should_sync = (it % max(1, sync_every) == 0) or (it == max_iters) or budget_hit
        if github_repo and gh_token and should_sync:
            synced_ok = False
            for attempt in range(1, 4):
                try:
                    sync_upload_run(
                        github_repo,
                        run_name,
                        run_dir,
                        gh_token,
                        max_replay_shards=max_replay_shards,
                        dashboard_repo=dashboard_repo,
                    )
                    synced_ok = True
                    print(f"[Iter {it:03d}] Synced checkpoints, metrics & gh-pages dashboard ({github_repo} / run-{run_name})")
                    break
                except Exception as exc:
                    wait_s = 5 * (3 ** (attempt - 1))
                    print(f"[Iter {it:03d}] GitHub sync attempt {attempt}/3 failed: {exc}")
                    if attempt < 3:
                        time.sleep(wait_s)
            if not synced_ok:
                print(f"[Iter {it:03d}] WARNING: GitHub sync failed after 3 attempts; continuing training.")

        if budget_hit:
            print(f"[BUDGET] Reached hard cap {float(budget['cu_used']):.2f} / {max_cu:.2f} CU. Exiting cleanly.")
            break

    print(f"Finished pipeline run '{run_name}'. Metrics: {metrics_path}")
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="CaptureGomoku KataGo-Transformer Training Pipeline")
    parser.add_argument("--drive-dir", type=str, required=True, help="Local working root directory")
    parser.add_argument("--run-name", type=str, default="main_v1")
    parser.add_argument("--preset", type=str, default="main", choices=["tiny", "small", "main", "large"])
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["smoke", "train", "stage1", "stage2", "stage3", "finetune", "auto"],
    )
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--github-repo", type=str, default="", help="Private repo owner/name for zero-click sync")
    parser.add_argument("--dashboard-repo", type=str, default="", help="Optional repo owner/name for gh-pages dashboard")
    parser.add_argument("--sync-every", type=int, default=1)
    parser.add_argument("--sizes-per-iter", type=int, default=None)
    parser.add_argument("--num-concurrent", type=int, default=None)
    parser.add_argument("--parallel-leaves", type=int, default=None)
    parser.add_argument("--games-per-iter", type=int, default=None)
    parser.add_argument("--max-replay-shards", type=int, default=120)
    parser.add_argument("--compile-mode", type=str, default=None, choices=["none", "default", "reduce-overhead"])
    parser.add_argument("--no-async", action="store_true")
    parser.add_argument("--max-cu", type=float, default=30.0, help="Hard CU budget cap (0 to disable)")
    parser.add_argument("--cu-per-hour", type=float, default=None, help="Override estimated CU/hr burn rate")
    parser.add_argument("--init-cu-used", type=float, default=0.0, help="Initial spent CU if budget.json missing")
    parser.add_argument("--init-from-run", type=str, default="", help="Warm-start weights from another run's GitHub Release (e.g. main_v3)")
    parser.add_argument("--init-from-path", type=str, default="", help="Warm-start weights from a local checkpoint .pt file")
    parser.add_argument("--skip-stage1", action="store_true", help="Skip stage1 in auto curriculum (warm-start directly into stage2/3)")
    parser.add_argument("--reset-value-head", action="store_true", help="Re-initialize value_head when warm-starting from another run")
    parser.add_argument("--reset-to-best", action="store_true", help="On first entry to finetune mode, load best.pt into model/EMA and reset optimizer state")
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
        dashboard_repo=args.dashboard_repo,
        sync_every=args.sync_every,
        sizes_per_iter=args.sizes_per_iter,
        num_concurrent=args.num_concurrent,
        parallel_leaves=args.parallel_leaves,
        games_per_iter=args.games_per_iter,
        max_replay_shards=args.max_replay_shards,
        compile_mode=args.compile_mode,
        use_async=(not args.no_async),
        max_cu=args.max_cu,
        cu_per_hour=args.cu_per_hour,
        init_cu_used=args.init_cu_used,
        init_from_run=args.init_from_run,
        init_from_path=args.init_from_path,
        skip_stage1=args.skip_stage1,
        reset_value_head=args.reset_value_head,
        reset_to_best=args.reset_to_best,
    )


if __name__ == "__main__":
    main()
