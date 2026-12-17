"""Bucketed self-play data generation with variable board sizes, asymmetric reserves, and game analytics."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .engine import HAS_CPP_ENGINE, get_optimal_amp_dtype, make_async_nn_eval, run_selfplay_bucket
from .game_py import (
    BLACK,
    WHITE,
    CaptureGomokuState,
    TERM_BOARD_FULL,
    TERM_MAX_PLIES,
    TERM_RESERVE_EXHAUSTED,
    TERM_WIPED_OUT,
)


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


def _komi_bucket_key(rb: int, rw: int) -> str:
    d = rw - rb
    if d == 0:
        return "equal"
    if 1 <= d <= 2:
        return "w_plus_1_2"
    if 3 <= d <= 5:
        return "w_plus_3_5"
    if -2 <= d <= -1:
        return "b_plus_1_2"
    if -5 <= d <= -3:
        return "b_plus_3_5"
    return "other"


def _build_cycle_groups(
    sizes: List[int],
    size_weights: Dict[int, float],
    sizes_per_iter: int,
    cycle_idx: int,
) -> List[List[int]]:
    # Allocate slots via Hamilton / Largest Remainder method onto a multiple of sizes_per_iter
    # so empirical board-size frequencies match size_weights without small-integer rounding skew.
    base_slots = max(14, len(sizes) * 2)
    total_slots = ((base_slots + sizes_per_iter - 1) // sizes_per_iter) * sizes_per_iter
    max_per_size = max(1, total_slots // sizes_per_iter)

    w_vals = [max(1e-6, float(size_weights.get(s, 1.0))) for s in sizes]
    w_sum = sum(w_vals)
    quotas = [total_slots * (w / w_sum) for w in w_vals]
    counts = [max(1, min(max_per_size, int(q))) for q in quotas]

    # Adjust counts to hit total_slots exactly using largest/smallest remainders (tie-broken by cycle_idx)
    n_sz = len(sizes)
    while sum(counts) < total_slots:
        cands = [i for i in range(n_sz) if counts[i] < max_per_size]
        if not cands:
            break
        best_i = max(cands, key=lambda i: (quotas[i] - counts[i], ((i + cycle_idx) % n_sz)))
        counts[best_i] += 1
    while sum(counts) > total_slots:
        cands = [i for i in range(n_sz) if counts[i] > 1]
        if not cands:
            break
        worst_i = min(cands, key=lambda i: (quotas[i] - counts[i], ((i + cycle_idx) % n_sz)))
        counts[worst_i] -= 1

    deck: List[int] = []
    for s, cnt in zip(sizes, counts):
        deck.extend([int(s)] * cnt)

    pairs_per_cycle = max(1, len(deck) // sizes_per_iter)
    rng = np.random.default_rng(10007 + cycle_idx * 97 + len(sizes) * 13)
    perm = list(rng.permutation(len(deck)))
    shuffled = [deck[i] for i in perm]
    groups = [shuffled[i * sizes_per_iter : (i + 1) * sizes_per_iter] for i in range(pairs_per_cycle)]

    for gi in range(len(groups)):
        if len(set(groups[gi])) == sizes_per_iter:
            continue
        for pos in range(sizes_per_iter):
            if groups[gi].count(groups[gi][pos]) <= 1:
                continue
            swapped = False
            for gj in range(len(groups)):
                if gj == gi:
                    continue
                for pos2 in range(sizes_per_iter):
                    a, b = groups[gi][pos], groups[gj][pos2]
                    if a == b:
                        continue
                    if b not in groups[gi] and a not in groups[gj]:
                        groups[gi][pos], groups[gj][pos2] = b, a
                        swapped = True
                        break
                if swapped:
                    break
        if len(set(groups[gi])) < sizes_per_iter:
            w = np.array([float(size_weights.get(s, 1.0)) for s in sizes], dtype=np.float64)
            w /= w.sum()
            groups[gi] = [int(x) for x in rng.choice(sizes, size=sizes_per_iter, replace=False, p=w)]
    return groups


def _select_balanced_sizes(
    sizes: List[int],
    size_weights: Dict[int, float],
    sizes_per_iter: int,
    iteration: int,
) -> List[int]:
    """Deterministically cycle through weighted board sizes, prioritizing least-recently-seen sizes."""
    sample_groups = _build_cycle_groups(sizes, size_weights, sizes_per_iter, cycle_idx=0)
    pairs_per_cycle = max(1, len(sample_groups))
    idx0 = max(0, int(iteration) - 1)
    target_cycle = idx0 // pairs_per_cycle
    target_slot = idx0 % pairs_per_cycle

    last_seen: Dict[int, int] = {int(s): -1 for s in sizes}
    cur_iter = 0
    for c_idx in range(target_cycle + 1):
        groups = sample_groups if c_idx == 0 else _build_cycle_groups(sizes, size_weights, sizes_per_iter, c_idx)
        remaining = list(groups)
        for s_idx in range(len(groups)):
            # Pick the group whose stalest board size has gone longest without appearing
            best_i = min(
                range(len(remaining)),
                key=lambda k: (min(last_seen[int(sz)] for sz in remaining[k]), sum(last_seen[int(sz)] for sz in remaining[k])),
            )
            chosen = remaining.pop(best_i)
            for sz in chosen:
                last_seen[int(sz)] = cur_iter
            if c_idx == target_cycle and s_idx == target_slot:
                return chosen
            cur_iter += 1
    return sample_groups[0]


def scale_sims_for_board_size(
    base_sims: int,
    board_size: int,
    ref_size: int = 11,
    min_sims: int = 8,
) -> int:
    """Scale MCTS simulation budget with board size so larger boards get deeper search."""
    scale = max(0.75, min(1.35, (float(board_size) / float(ref_size)) ** 0.75))
    return max(int(min_sims), int(round(float(base_sims) * scale)))


@torch.inference_mode()
def annotate_replay_predictions(
    model: torch.nn.Module,
    device: torch.device,
    replays: List[Dict[str, object]],
    use_amp: bool = True,
) -> None:
    """Attach per-move NN auxiliary predictions (`pred_diff` in 0.1 stones B-W, `pred_rem` plies) to sample replays."""
    if not replays:
        return
    amp_dtype = get_optimal_amp_dtype(device) if use_amp else torch.float32
    amp_enabled = bool(use_amp and device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16))
    was_training = model.training
    model.eval()
    try:
        for rep in replays:
            moves = rep.get("moves")
            if not isinstance(moves, list) or not moves:
                rep["pred_diff"] = []
                rep["pred_rem"] = []
                continue
            n = int(rep["n"])  # type: ignore[arg-type]
            rb = int(rep["rb"])  # type: ignore[arg-type]
            rw = int(rep["rw"])  # type: ignore[arg-type]
            st = CaptureGomokuState(n, rb, rw)
            sp_list: List[np.ndarray] = []
            gf_list: List[np.ndarray] = []
            lp_list: List[int] = []
            to_play_list: List[int] = []
            for mv in moves:
                if st.done:
                    break
                sp, gf = st.encode_features()
                sp_list.append(sp)
                gf_list.append(gf)
                lp_list.append(int(st.last_place_idx))
                to_play_list.append(int(st.to_play))
                st.step(int(mv))
            if not sp_list:
                rep["pred_diff"] = []
                rep["pred_rem"] = []
                continue

            pred_diff: List[int] = []
            pred_rem: List[int] = []
            chunk = 128
            for start in range(0, len(sp_list), chunk):
                end = min(len(sp_list), start + chunk)
                sp_t = torch.from_numpy(np.stack(sp_list[start:end])).to(device=device, dtype=torch.float32)
                gf_t = torch.from_numpy(np.stack(gf_list[start:end])).to(device=device, dtype=torch.float32)
                lp_t = torch.tensor(lp_list[start:end], device=device, dtype=torch.long)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(sp_t, gf_t, last_place_idx=lp_t, include_train_aux=False)
                aux = out["aux_pred"].float().detach().cpu().numpy()
                for idx_r, row in enumerate(aux):
                    tp = to_play_list[start + idx_r]
                    # aux[:, 0] predicts final (my_tot - opp_tot) / 20.0; convert to Black - White in 0.1-stone units.
                    diff_black = float(row[0]) * 20.0 * float(tp)
                    # aux[:, 1] predicts log1p(remaining_plies) / 5.0; clamp to avoid exp overflow on untrained weights.
                    rem_plies = math.expm1(max(0.0, min(1.5, float(row[1]))) * 5.0)
                    pred_diff.append(int(round(diff_black * 10.0)))
                    pred_rem.append(int(round(max(0.0, rem_plies))))
            rep["pred_diff"] = pred_diff
            rep["pred_rem"] = pred_rem
    finally:
        if was_training:
            model.train()


def sample_game_configs(
    num_games: int,
    seed: int = 0,
    allowed_sizes: Optional[List[int]] = None,
    sizes_per_iter: Optional[int] = None,
    size_weights: Optional[Dict[int, float]] = None,
    min_reserve: int = 10,
    max_reserve: int = 60,
    iteration: Optional[int] = None,
) -> Dict[int, List[Tuple[int, int]]]:
    """Sample (board_size, init_rb, init_rw) configs grouped by board size."""
    rng = np.random.default_rng(seed)
    wmap = size_weights if size_weights is not None else DEFAULT_SIZE_WEIGHTS
    if allowed_sizes is None:
        sizes = list(wmap.keys())
        weights = np.array([wmap[s] for s in sizes], dtype=np.float64)
    else:
        sizes = list(allowed_sizes)
        weights = np.array([wmap.get(s, 1.0) for s in sizes], dtype=np.float64)
    weights /= weights.sum()

    buckets: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    if sizes_per_iter is not None and 0 < sizes_per_iter < len(sizes):
        if int(sizes_per_iter) > 1 and float(np.max(weights)) > (1.0 / float(sizes_per_iter)) + 1e-9:
            dom_idx = int(np.argmax(weights))
            dom_size = int(sizes[dom_idx])
            p_dom = float(weights[dom_idx])
            rem_slots = int(sizes_per_iter) - 1
            other_sizes = [int(s) for i, s in enumerate(sizes) if i != dom_idx]
            if iteration is not None:
                other_active = _select_balanced_sizes(other_sizes, wmap, rem_slots, int(iteration))
            else:
                other_w = np.array([wmap.get(s, 1.0) for s in other_sizes], dtype=np.float64)
                other_w /= other_w.sum()
                other_active = [int(x) for x in rng.choice(other_sizes, size=rem_slots, replace=False, p=other_w)]
            dom_games = max(1, min(int(num_games) - rem_slots, int(round(float(num_games) * p_dom))))
            rem_games = int(num_games) - dom_games
            chosen_sizes = [dom_size] * dom_games
            if other_active:
                base_g, rem_g = divmod(rem_games, len(other_active))
                for idx_s, sz in enumerate(other_active):
                    chosen_sizes.extend([int(sz)] * (base_g + (1 if idx_s < rem_g else 0)))
        else:
            if iteration is not None:
                active_sizes = _select_balanced_sizes(sizes, wmap, int(sizes_per_iter), int(iteration))
            else:
                active_sizes = [int(x) for x in rng.choice(sizes, size=sizes_per_iter, replace=False, p=weights)]
            # active_sizes already reflects size_weights across cycles; split num_games evenly
            # so total proportions stay ~w (not w^2) and each bucket fills GPU concurrency.
            base_g, rem_g = divmod(int(num_games), len(active_sizes))
            chosen_sizes = []
            for idx_s, sz in enumerate(active_sizes):
                chosen_sizes.extend([int(sz)] * (base_g + (1 if idx_s < rem_g else 0)))
    else:
        chosen_sizes = [int(x) for x in rng.choice(sizes, size=num_games, p=weights)]

    for s in chosen_sizes:
        n = int(s)
        lo_r = max(min_reserve, int(round(1.6 * n)))
        hi_r = min(max_reserve, int(round(min(3.4 * n, 2.2 * n + 11.0))))
        if lo_r > hi_r:
            lo_r, hi_r = min_reserve, max_reserve
        u = float(rng.random())
        if u < 0.75:
            r = int(rng.integers(lo_r, hi_r + 1))
            rb, rw = r, r
        elif u < 0.95:
            base = int(rng.integers(lo_r, hi_r + 1))
            delta = int(rng.integers(1, 9))
            if rng.random() < 0.5:
                rb = base
                rw = max(lo_r, min(hi_r, base + (delta if rng.random() < 0.5 else -delta)))
                if rb == rw and lo_r < hi_r:
                    rw = min(hi_r, rb + 1) if rb < hi_r else max(lo_r, rb - 1)
            else:
                rw = base
                rb = max(lo_r, min(hi_r, base + (delta if rng.random() < 0.5 else -delta)))
                if rb == rw and lo_r < hi_r:
                    rb = min(hi_r, rw + 1) if rw < hi_r else max(lo_r, rw - 1)
        else:
            rb = int(rng.integers(lo_r, hi_r + 1))
            rw = int(rng.integers(lo_r, hi_r + 1))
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
    temp_moves: int = 20,
    late_temp: float = 0.15,
    allowed_sizes: Optional[List[int]] = None,
    sizes_per_iter: Optional[int] = 2,
    size_weights: Optional[Dict[int, float]] = None,
    compile_mode: str = "none",
    use_async: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Run bucketed self-play for one iteration, save compressed .npz shards, and return analytics."""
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
        size_weights=size_weights,
        iteration=iteration,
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

    term_counts = {"wiped_out": 0, "reserve_exhausted": 0, "board_full": 0, "max_plies": 0}
    total_captures = 0
    sum_max_chain = 0
    max_chain_seen = 0
    komi_buckets: Dict[str, Dict[str, int]] = {}
    sample_replays: List[Dict[str, object]] = []

    for idx, (n, configs) in enumerate(sorted(buckets.items())):
        rb_list = [c[0] for c in configs]
        rw_list = [c[1] for c in configs]
        bucket_full_sims = scale_sims_for_board_size(full_sims, n, min_sims=min(full_sims, 12))
        bucket_fast_sims = scale_sims_for_board_size(fast_sims, n, min_sims=min(fast_sims, 8))
        res = run_selfplay_bucket(
            n=n,
            init_rb_list=rb_list,
            init_rw_list=rw_list,
            eval_fn=eval_fn,
            num_concurrent=num_concurrent,
            full_sims=bucket_full_sims,
            fast_sims=bucket_fast_sims,
            full_prob=full_prob,
            temp_moves=temp_moves,
            late_temp=late_temp,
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

        for gs in res.get("game_summaries", []):
            tr = int(gs["term_reason"])
            if tr == TERM_WIPED_OUT:
                term_counts["wiped_out"] += 1
            elif tr == TERM_RESERVE_EXHAUSTED:
                term_counts["reserve_exhausted"] += 1
            elif tr == TERM_BOARD_FULL:
                term_counts["board_full"] += 1
            elif tr == TERM_MAX_PLIES:
                term_counts["max_plies"] += 1

            cap = int(gs["captures"])
            mc = int(gs["max_chain"])
            total_captures += cap
            sum_max_chain += mc
            if mc > max_chain_seen:
                max_chain_seen = mc

            kb_key = f"{int(gs['n'])}x{int(gs['n'])}|{ _komi_bucket_key(int(gs['rb']), int(gs['rw'])) }"
            kb = komi_buckets.setdefault(kb_key, {"games": 0, "black_wins": 0, "white_wins": 0, "draws": 0})
            kb["games"] += 1
            w = int(gs["winner"])
            if w == BLACK:
                kb["black_wins"] += 1
            elif w == WHITE:
                kb["white_wins"] += 1
            else:
                kb["draws"] += 1

        bucket_replays: List[Dict[str, object]] = []
        for rep in res.get("sample_replays", []):
            r_copy = dict(rep)
            r_copy["iteration"] = iteration
            bucket_replays.append(r_copy)
        annotate_replay_predictions(model, device, bucket_replays, use_amp=True)
        sample_replays.extend(bucket_replays)

        if m > 0:
            tp = res["train_policy"]
            total_policy_samples += int(np.sum(tp))
            shard_path = out_dir / f"iter_{iteration:04d}_n{n:02d}.npz"
            tmp_shard = shard_path.with_name(f".{shard_path.stem}.tmp.npz")
            np.savez_compressed(
                tmp_shard,
                n=np.int32(n),
                spatial=res["spatial"].astype(np.float16),
                global_feats=res["global_feats"].astype(np.float32),
                policies=res["policies"].astype(np.float16),
                values=res["values"].astype(np.float32),
                aux_targets=res["aux_targets"].astype(np.float32),
                last_place_idx=res["last_place_idx"].astype(np.int32),
                phases=res["phases"].astype(np.int32),
                train_policy=tp.astype(np.uint8),
                opp_move_idx=res["opp_move_idx"].astype(np.int32),
                ownership=res["ownership"].astype(np.int8),
            )
            os.replace(tmp_shard, shard_path)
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
        "term_counts": term_counts,
        "avg_captures": total_captures / max(1, total_games),
        "avg_max_chain": sum_max_chain / max(1, total_games),
        "max_chain_seen": max_chain_seen,
        "komi_buckets": komi_buckets,
        "sample_replays": sample_replays,
        "elapsed_sec": elapsed,
        "evals_per_sec": total_nn_evals / elapsed,
        "games_per_min": total_games / (elapsed / 60.0),
        "shard_paths": shard_paths,
    }
