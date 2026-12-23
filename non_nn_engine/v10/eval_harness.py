"""Evaluation harness: pit our C++17 non-NN engine against lv10.onnx @ 64po."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capture_gomoku import _capture_gomoku_cpp as _cpp  # type: ignore

BLACK = 1
WHITE = -1
EMPTY = 0
PHASE_PLACE = 0
PHASE_CHOOSE_LINE = 1
PHASE_REMOVE = 2
NUM_LINE_ACTIONS = 20

EVAL_CONFIGS: List[Tuple[int, int, int]] = [
    (9, 20, 20),
    (11, 25, 25),
    (13, 32, 32),
    (15, 36, 36),
    (15, 40, 40),
]


def make_onnx_eval_fn(
    onnx_path: str,
    score_utility_weight: float = 0.15,
    num_threads: int = 2,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Build an eval_fn compatible with _capture_gomoku_cpp.run_single_mcts."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def eval_fn(
        sp_np: np.ndarray,
        gf_np: np.ndarray,
        ph_np: np.ndarray,
        lp_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        sp = np.ascontiguousarray(sp_np, dtype=np.float32)
        gf = np.ascontiguousarray(gf_np, dtype=np.float32)
        lp = np.ascontiguousarray(lp_np, dtype=np.int32)
        ph = np.asarray(ph_np, dtype=np.int32)
        b = sp.shape[0]
        hw = sp.shape[2] * sp.shape[3]

        out = sess.run(
            ["place_logits", "remove_logits", "line_logits", "value_logit", "aux_pred"],
            {"spatial": sp, "global_feats": gf, "last_place_idx": lp},
        )
        place_logits, remove_logits, line_logits, value_logit, aux_pred = out

        policy = np.full((b, hw + NUM_LINE_ACTIONS), -1e4, dtype=np.float32)
        for i in range(b):
            p = int(ph[i])
            if p == PHASE_PLACE:
                policy[i, :hw] = place_logits[i]
            elif p == PHASE_REMOVE:
                policy[i, :hw] = remove_logits[i]
            elif p == PHASE_CHOOSE_LINE:
                policy[i, hw:] = line_logits[i]

        # Exact match with CaptureGomokuNet.infer_mcts
        vl = value_logit.astype(np.float64)
        sig = np.where(vl >= 0, 1.0 / (1.0 + np.exp(-vl)), np.exp(vl) / (1.0 + np.exp(vl)))
        win_val = 2.0 * sig - 1.0
        if score_utility_weight > 0.0:
            pred_score = aux_pred[:, 0].astype(np.float64)
            score_util = np.tanh(pred_score / 0.75)
            values = np.clip((1.0 - score_utility_weight) * win_val + score_utility_weight * score_util, -1.0, 1.0)
        else:
            values = win_val
        return policy, np.ascontiguousarray(values, dtype=np.float32)

    return eval_fn


class CppEngineWrapper:
    """Wrapper around our compiled C++17 non-NN shared library."""

    def __init__(self, so_path: str) -> None:
        self.lib = ctypes.CDLL(so_path)
        self.lib.cg_engine_create.restype = ctypes.c_void_p
        self.lib.cg_engine_create.argtypes = []
        self.lib.cg_engine_destroy.restype = None
        self.lib.cg_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.cg_engine_clear.restype = None
        self.lib.cg_engine_clear.argtypes = [ctypes.c_void_p]
        self.lib.cg_engine_search.restype = ctypes.c_int
        self.lib.cg_engine_search.argtypes = [
            ctypes.c_void_p,                  # engine ptr
            ctypes.c_int,                     # n
            ctypes.c_int,                     # init_rb
            ctypes.c_int,                     # init_rw
            ctypes.POINTER(ctypes.c_int8),    # board (n*n)
            ctypes.c_int,                     # to_play
            ctypes.c_int,                     # phase
            ctypes.c_int,                     # reserve_black
            ctypes.c_int,                     # reserve_white
            ctypes.c_int,                     # last_place_idx
            ctypes.c_uint32,                  # candidate_lines_mask
            ctypes.c_int,                     # is_bonus_move
            ctypes.c_int,                     # chain_length
            ctypes.c_int,                     # ply
            ctypes.c_int,                     # time_limit_ms
            ctypes.POINTER(ctypes.c_int64),   # out_nodes
            ctypes.POINTER(ctypes.c_int),     # out_depth
            ctypes.POINTER(ctypes.c_int),     # out_score
        ]
        self.handle = self.lib.cg_engine_create()

    def clear(self) -> None:
        self.lib.cg_engine_clear(self.handle)

    def select_move(self, st: Any, time_limit_ms: int = 480) -> Tuple[int, int, int, int, float]:
        board_arr = np.asarray(st.board, dtype=np.int8)
        out_nodes = ctypes.c_int64(0)
        out_depth = ctypes.c_int(0)
        out_score = ctypes.c_int(0)
        t0 = time.perf_counter()
        action = int(self.lib.cg_engine_search(
            self.handle,
            int(st.n),
            int(st.init_reserve_black),
            int(st.init_reserve_white),
            board_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(st.to_play),
            int(st.phase),
            int(st.reserve_black),
            int(st.reserve_white),
            int(st.last_place_idx),
            ctypes.c_uint32(int(st.candidate_lines_mask)),
            int(bool(st.is_bonus_move)),
            int(st.chain_length),
            int(st.ply),
            int(time_limit_ms),
            ctypes.byref(out_nodes),
            ctypes.byref(out_depth),
            ctypes.byref(out_score),
        ))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, int(out_nodes.value), int(out_depth.value), int(out_score.value), elapsed_ms

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cg_engine_destroy(self.handle)
            self.handle = None


def play_game(
    engine: CppEngineWrapper,
    onnx_eval_fn: Any,
    n: int,
    rb: int,
    rw: int,
    engine_is_black: bool,
    nn_sims: int = 64,
    time_limit_ms: int = 480,
    opening_temp_moves: int = 4,
    opening_temp: float = 0.25,
    seed: int = 42,
    max_plies: int = 600,
) -> Dict[str, Any]:
    st = _cpp.CppGame(n, rb, rw)
    engine.clear()
    moves: List[int] = []
    eng_times: List[float] = []
    eng_depths: List[int] = []
    eng_nodes: List[int] = []
    nn_times: List[float] = []

    while not st.done and st.ply < max_plies:
        legal = st.legal_actions()
        if not legal:
            break
        if len(legal) == 1:
            st.step(legal[0])
            moves.append(int(legal[0]))
            continue

        is_eng_turn = (st.to_play == BLACK) == engine_is_black
        if is_eng_turn:
            action, nodes, depth, score, dt_ms = engine.select_move(st, time_limit_ms=time_limit_ms)
            eng_times.append(dt_ms)
            eng_depths.append(depth)
            eng_nodes.append(nodes)
        else:
            t0 = time.perf_counter()
            temp = opening_temp if st.ply < opening_temp_moves else 0.0
            action, _, _ = _cpp.run_single_mcts(
                st,
                onnx_eval_fn,
                nn_sims,
                1.5,   # c_puct
                0.25,  # fpu_reduction
                4,     # parallel_leaves
                False, # add_noise
                10.0,  # dirichlet_alpha_scale
                0.25,  # dirichlet_eps
                temp,
                seed + st.ply * 37,
            )
            nn_times.append((time.perf_counter() - t0) * 1000.0)
            action = int(action)

        st.step(action)
        moves.append(action)

    winner = int(st.winner) if st.done else EMPTY
    if winner == EMPTY:
        result = 0.5
    elif (winner == BLACK) == engine_is_black:
        result = 1.0
    else:
        result = 0.0

    return {
        "n": n,
        "rb": rb,
        "rw": rw,
        "engine_is_black": engine_is_black,
        "winner": winner,
        "result": result,
        "term_reason": int(st.term_reason),
        "plies": int(st.ply),
        "total_captures": int(st.total_captures),
        "final_rb": int(st.reserve_black),
        "final_rw": int(st.reserve_white),
        "final_tot_b": int(st.total_stones(BLACK)),
        "final_tot_w": int(st.total_stones(WHITE)),
        "eng_max_ms": round(max(eng_times), 1) if eng_times else 0.0,
        "eng_avg_ms": round(sum(eng_times) / len(eng_times), 1) if eng_times else 0.0,
        "eng_avg_depth": round(sum(eng_depths) / len(eng_depths), 2) if eng_depths else 0.0,
        "eng_avg_nodes": int(sum(eng_nodes) / len(eng_nodes)) if eng_nodes else 0,
        "nn_avg_ms": round(sum(nn_times) / len(nn_times), 1) if nn_times else 0.0,
        "moves": moves,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", required=True, help="Path to compiled C++17 engine .so")
    parser.add_argument("--onnx", default=str(ROOT / "models_onnx" / "lv10.onnx"))
    parser.add_argument("--suite", choices=["15x15", "eval_configs", "quick"], default="15x15")
    parser.add_argument("--games", type=int, default=6, help="Games per config (even recommended)")
    parser.add_argument("--nn-sims", type=int, default=64)
    parser.add_argument("--time-ms", type=int, default=460)
    parser.add_argument("--opening-temp", type=float, default=0.25)
    parser.add_argument("--opening-temp-moves", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--save-json", default="")
    args = parser.parse_args()

    if args.suite == "15x15":
        configs = [(15, 40, 40)]
    elif args.suite == "quick":
        configs = [(9, 20, 20), (15, 40, 40)]
    else:
        configs = EVAL_CONFIGS

    engine = CppEngineWrapper(args.so)
    onnx_eval = make_onnx_eval_fn(args.onnx)

    all_games: List[Dict[str, Any]] = []
    wins = 0
    losses = 0
    draws = 0
    b_wins = 0
    b_total = 0
    w_wins = 0
    w_total = 0
    max_move_ms = 0.0

    t_start = time.perf_counter()
    for c_idx, (n, rb, rw) in enumerate(configs):
        cfg_score = 0.0
        for g in range(args.games):
            eng_is_black = (g % 2 == 0)
            res = play_game(
                engine=engine,
                onnx_eval_fn=onnx_eval,
                n=n,
                rb=rb,
                rw=rw,
                engine_is_black=eng_is_black,
                nn_sims=args.nn_sims,
                time_limit_ms=args.time_ms,
                opening_temp_moves=args.opening_temp_moves,
                opening_temp=args.opening_temp,
                seed=args.seed + c_idx * 10000 + g * 1000,
            )
            all_games.append(res)
            cfg_score += res["result"]
            if res["result"] == 1.0:
                wins += 1
            elif res["result"] == 0.0:
                losses += 1
            else:
                draws += 1
            if eng_is_black:
                b_total += 1
                b_wins += res["result"]
            else:
                w_total += 1
                w_wins += res["result"]
            max_move_ms = max(max_move_ms, res["eng_max_ms"])
            side = "B" if eng_is_black else "W"
            tag = "WIN " if res["result"] == 1.0 else ("DRAW" if res["result"] == 0.5 else "LOSS")
            print(
                f"[{n}x{n} {rb}v{rw} g{g+1}/{args.games} {side}] {tag} "
                f"plies={res['plies']} cap={res['total_captures']} reason={res['term_reason']} "
                f"tot={res['final_tot_b']}:{res['final_tot_w']} res={res['final_rb']}:{res['final_rw']} "
                f"eng_avg={res['eng_avg_ms']}ms max={res['eng_max_ms']}ms "
                f"d={res['eng_avg_depth']} nodes={res['eng_avg_nodes']}",
                flush=True,
            )
        print(
            f"==> Config {n}x{n}_{rb}v{rw}: {cfg_score}/{args.games} ({100.0*cfg_score/args.games:.1f}%)",
            flush=True,
        )

    total = wins + losses + draws
    win_rate = 100.0 * (wins + 0.5 * draws) / max(1, total)
    elapsed = time.perf_counter() - t_start
    print(
        f"\nSUMMARY ({total} games, {elapsed:.1f}s): "
        f"W={wins} L={losses} D={draws} | WinRate={win_rate:.1f}% | "
        f"Black={b_wins:.1f}/{b_total} White={w_wins:.1f}/{w_total} | "
        f"MaxMove={max_move_ms:.1f}ms",
        flush=True,
    )
    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps({
            "summary": {
                "wins": wins, "losses": losses, "draws": draws,
                "win_rate": win_rate, "max_move_ms": max_move_ms,
                "black_score": b_wins, "black_total": b_total,
                "white_score": w_wins, "white_total": w_total,
            },
            "games": all_games,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
