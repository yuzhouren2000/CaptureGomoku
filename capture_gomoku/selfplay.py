"""Bucketed self-play data generation with variable board sizes and asymmetric reserves."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .engine import HAS_CPP_ENGINE, make_async_nn_eval, run_selfplay_bucket


# Board size sampling weights across 7..15 (odd sizes weighted 2x, even sizes 1x)
DEFAULT_SIZE_WEIGHTS: Dict[int, float] = {
    7: 1.5,
    8: 0.75,
    9: 2.0,
    10: 1.0,
    11: 2.2,
    12: 1.0,
    13: 2.0,
    14: 1.0,
    15: 2.5,
}


def sample_game_configs(
    num_games: int,
    seed: int = 0,
    allowed_sizes: Optional[List[int]] = None,
    sizes_per_iter: Optional[int] = None,
    min_reserve: int = 10,
    max_reserve: int = 60,
) -> Dict[int, List[Tuple[int, int]]]:
    """Sample (board_size, init_rb, init_rw) configs grouped by board size.

    If `sizes_per_iter` is set (< len(allowed_sizes)), first sample up to `sizes_per_iter`
    board sizes for this iteration so each bucket stays large for maximum GPU batch efficiency.

    Reserve distribution (user-confirmed):
      - 75% equal reserves: R_B == R_W in [min_reserve, max_reserve]
      - 20% small/medium komi diff: |R_B - R_W| in [1, 8] (for first-mover advantage / komi calibration)
      - 5% wide independent asymmetric reserves in [min_reserve, max_reserve]
    """
    rng = np.random.default_rng(seed)
    if allowed_sizes is None:
        sizes = list(DEFAULT_SIZE_WEIGHTS.keys())
        weights = np.array([DEFAULT_SIZE_WEIGHTS[s] for s in sizes], dtype=np.float64)
    else:
        sizes = list(allowed_sizes)
        weights = np.array([DEFAULT_SIZE_WEIGHTS.get(s, 1.0) for s in sizes], dtype=np.float64)
    weights /= weights.sum()

    if sizes_per_iter is not None and 0 < sizes_per_iter < len(sizes):
        active_sizes = rng.choice(sizes, size=sizes_per_iter, replace=False, p=weights)
        active_w = np.array([DEFAULT_SIZE_WEIGHTS.get(int(s), 1.0) for s in active_sizes], dtype=np.float64)
        active_w /= active_w.sum()
    else:
        active_sizes = sizes
        active_w = weights

    buckets: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    chosen_sizes = rng.choice(active_sizes, size=num_games, p=active_w)

    for s in chosen_sizes:
        n = int(s)
        u = float(rng.random())
        if u < 0.75:
            r = int(rng.integers(min_reserve, max_reserve + 1))
            rb, rw = r, r
        elif u < 0.95:
            base = int(rng.integers(min_reserve, max_reserve + 1))
            delta = int(rng.integers(1, 9))
            if rng.random() < 0.5:
                rb = base
                rw = max(min_reserve, min(max_reserve, base + (delta if rng.random() < 0.5 else -delta)))
                if rb == rw:
                    rw = min(max_reserve, rb + 1) if rb < max_reserve else rb - 1
            else:
                rw = base
                rb = max(min_reserve, min(max_reserve, base + (delta if rng.random() < 0.5 else -delta)))
                if rb == rw:
                    rb = min(max_reserve, rw + 1) if rw < max_reserve else rw - 1
        else:
            rb = int(rng.integers(min_reserve, max_reserve + 1))
            rw = int(rng.integers(min_reserve, max_reserve + 1))
        buckets[n].append((rb, rw))

    return dict(buckets)


def generate_selfplay_iteration(
    model: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    iteration: int,
    num_games: int = 128,
    full_sims: int = 200,
    fast_sims: int = 40,
    full_prob: float = 0.25,
    num_concurrent: int = 96,
    parallel_leaves: int = 4,
    allowed_sizes: Optional[List[int]] = None,
    sizes_per_iter: Optional[int] = 2,
    compile_mode: str = "default",
    use_async: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Run bucketed self-play for one iteration and save compressed .npz shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    eval_fn, launch_fn, finish_fn = make_async_nn_eval(
        model, device, use_amp=True, compile_mode=compile_mode
    )
    if not use_async:
        launch_fn = None
        finish_fn = None
    buckets = sample_game_configs(
        num_games=num_games,
        seed=seed + iteration * 1009,
        allowed_sizes=allowed_sizes,
        sizes_per_iter=sizes_per_iter,
    )

    total_games = 0
    total_samples = 0
    total_policy_samples = 0
    total_nn_evals = 0
    black_wins = 0
    white_wins = 0
    draws = 0
    weighted_plies = 0.0
    shard_paths: List[str] = []

    for idx, (n, configs) in enumerate(sorted(buckets.items())):
        rb_list = [c[0] for c in configs]
        rw_list = [c[1] for c in configs]
        res = run_selfplay_bucket(
            n=n,
            init_rb_list=rb_list,
            init_rw_list=rw_list,
            eval_fn=eval_fn,
            num_concurrent=num_concurrent,
            full_sims=full_sims,
            fast_sims=fast_sims,
            full_prob=full_prob,
            parallel_leaves=parallel_leaves,
            seed=seed + iteration * 1009 + n * 37 + idx,
            launch_fn=launch_fn,
            finish_fn=finish_fn,
        )

        m = int(res["num_samples"])
        g = int(res["total_games"])
        total_games += g
        total_samples += m
        total_nn_evals += int(res["total_nn_evals"])
        black_wins += int(res["black_wins"])
        white_wins += int(res["white_wins"])
        draws += int(res["draws"])
        weighted_plies += float(res["avg_plies"]) * g

        if m > 0:
            tp = res["train_policy"]
            total_policy_samples += int(np.sum(tp))
            shard_path = out_dir / f"iter_{iteration:04d}_n{n:02d}.npz"
            np.savez_compressed(
                shard_path,
                n=np.int32(n),
                spatial=res["spatial"].astype(np.float16),
                global_feats=res["global_feats"].astype(np.float32),
                policies=res["policies"].astype(np.float16),
                values=res["values"].astype(np.float32),
                aux_targets=res["aux_targets"].astype(np.float32),
                last_place_idx=res["last_place_idx"].astype(np.int32),
                phases=res["phases"].astype(np.int32),
                train_policy=tp.astype(np.uint8),
            )
            shard_paths.append(str(shard_path))

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "has_cpp_engine": HAS_CPP_ENGINE,
        "total_games": total_games,
        "total_samples": total_samples,
        "total_policy_samples": total_policy_samples,
        "total_nn_evals": total_nn_evals,
        "black_wins": black_wins,
        "white_wins": white_wins,
        "draws": draws,
        "avg_plies": weighted_plies / max(1, total_games),
        "elapsed_sec": elapsed,
        "evals_per_sec": total_nn_evals / elapsed,
        "games_per_min": total_games / (elapsed / 60.0),
        "shard_paths": shard_paths,
    }
