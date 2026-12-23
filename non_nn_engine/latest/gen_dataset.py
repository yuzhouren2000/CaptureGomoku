"""Generate balanced grandmaster positions via batched lv10.onnx self-play for Texel tuning."""
import os, sys, time, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "engine"))

from capture_gomoku import _capture_gomoku_cpp as _cpp
import onnxruntime as ort

PHASE_PLACE = 0
PHASE_CHOOSE_LINE = 1
PHASE_REMOVE = 2

def make_batch_eval(onnx_path: str, num_threads: int = 2):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def eval_batch(games):
        b = len(games)
        n = games[0].n
        s0, f0 = games[0].encode_features(); sp = np.empty((b,) + s0.shape, dtype=np.float32)
        gf = np.empty((b,) + f0.shape, dtype=np.float32)
        lp = np.empty((b,), dtype=np.int32)
        ph = np.empty((b,), dtype=np.int32)
        for i, g in enumerate(games):
            s, f = g.encode_features()
            sp[i] = s
            gf[i] = f
            lp[i] = g.last_place_idx
            ph[i] = g.phase
        out = sess.run(
            ["place_logits", "remove_logits", "line_logits", "value_logit", "aux_pred"],
            {"spatial": sp, "global_feats": gf, "last_place_idx": lp},
        )
        return out, ph
    return eval_batch

def play_batch(eval_batch, n: int, rb: int, rw: int, num_games: int, rng: np.random.Generator):
    games = [_cpp.CppGame(n, rb, rw) for _ in range(num_games)]
    trajs = [[] for _ in range(num_games)]
    active = list(range(num_games))
    step = 0
    while active:
        active_games = [games[i] for i in active]
        (place_l, remove_l, line_l, val_l, aux_p), ph = eval_batch(active_games)
        next_active = []
        for idx_in_batch, gi in enumerate(active):
            g = games[gi]
            p = int(ph[idx_in_batch])
            vl = float(val_l[idx_in_batch])
            # Record position (only PHASE_PLACE and PHASE_REMOVE, mostly PHASE_PLACE)
            if p == PHASE_PLACE or p == PHASE_REMOVE:
                # Board as int8 flat array
                board = np.array(g.board, dtype=np.int8).reshape(n, n)
                trajs[gi].append({
                    "n": n,
                    "init_rb": rb,
                    "init_rw": rw,
                    "board": board.tobytes(),
                    "to_play": int(g.to_play),
                    "phase": p,
                    "rb": int(g.reserve_black),
                    "rw": int(g.reserve_white),
                    "is_bonus": int(g.is_bonus_move),
                    "val_logit": vl,
                    "ply": step,
                })
            # Choose action
            legal = g.legal_actions()
            if len(legal) == 1:
                act = legal[0]
            else:
                if p == PHASE_PLACE:
                    logits = place_l[idx_in_batch][legal]
                elif p == PHASE_REMOVE:
                    logits = remove_l[idx_in_batch][legal]
                else:
                    hw = n * n
                    logits = line_l[idx_in_batch][[a - hw for a in legal]]
                # Opening diversity for first 12 plies, then sharp play
                if step < 12 and p == PHASE_PLACE:
                    temp = 0.75
                elif step < 24 and p == PHASE_PLACE:
                    temp = 0.30
                else:
                    temp = 0.12
                logits = logits.astype(np.float64) / temp
                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= np.sum(probs)
                act = int(legal[rng.choice(len(legal), p=probs)])
            g.step(act)
            if not g.done and step < 300:
                next_active.append(gi)
        active = next_active
        step += 1

    # Attach game outcome from side-to-move perspective
    samples = []
    wins_b = wins_w = draws = 0
    for gi in range(num_games):
        w = int(games[gi].winner)
        if w == 1: wins_b += 1
        elif w == -1: wins_w += 1
        else: draws += 1
        for rec in trajs[gi]:
            rec["outcome"] = 1.0 if w == rec["to_play"] else (-1.0 if w == -rec["to_play"] else 0.0)
            samples.append(rec)
    return samples, wins_b, wins_w, draws

def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261223)
    eval_batch = make_batch_eval(str(ROOT / "models_onnx/lv10.onnx"), num_threads=2)
    configs = [
        (9, 20, 20, 48),   # 3 batches of 16
        (11, 25, 25, 32),  # 2 batches of 16
        (15, 40, 40, 48),  # 3 batches of 16
    ]
    all_samples = []
    for n, rb, rw, total_g in configs:
        wb = ww = wd = 0
        for b_start in range(0, total_g, 16):
            bs = min(16, total_g - b_start)
            s, b1, w1, d1 = play_batch(eval_batch, n, rb, rw, bs, rng)
            all_samples.extend(s)
            wb += b1; ww += w1; wd += d1
        print(f"Done {n}x{n} ({total_g} games): B={wb} W={ww} D={wd}, total_pos={len(all_samples)}, elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Save compact npz
    out_path = ROOT / "engine/logs/texel_dataset.npz"
    # Pack variable-size boards cleanly
    ns = np.array([s["n"] for s in all_samples], dtype=np.int16)
    init_rb = np.array([s["init_rb"] for s in all_samples], dtype=np.int16)
    init_rw = np.array([s["init_rw"] for s in all_samples], dtype=np.int16)
    to_play = np.array([s["to_play"] for s in all_samples], dtype=np.int8)
    phase = np.array([s["phase"] for s in all_samples], dtype=np.int8)
    rb = np.array([s["rb"] for s in all_samples], dtype=np.int16)
    rw = np.array([s["rw"] for s in all_samples], dtype=np.int16)
    is_bonus = np.array([s["is_bonus"] for s in all_samples], dtype=np.int8)
    val_logit = np.array([s["val_logit"] for s in all_samples], dtype=np.float32)
    outcome = np.array([s["outcome"] for s in all_samples], dtype=np.float32)
    ply = np.array([s["ply"] for s in all_samples], dtype=np.int16)
    # Pad boards to 15x15 with 0
    boards = np.zeros((len(all_samples), 15, 15), dtype=np.int8)
    for i, s in enumerate(all_samples):
        n = s["n"]
        boards[i, :n, :n] = np.frombuffer(s["board"], dtype=np.int8).reshape(n, n)
    np.savez_compressed(
        out_path,
        n=ns, init_rb=init_rb, init_rw=init_rw, to_play=to_play, phase=phase,
        rb=rb, rw=rw, is_bonus=is_bonus, val_logit=val_logit, outcome=outcome,
        ply=ply, boards=boards,
    )
    print(f"Saved {len(all_samples)} positions to {out_path} in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
