"""Fit clean O(1) 2D pattern LUTs (2x2, Plus5, Diag5) + compact CaptureGomoku features."""
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def decode_base3(code, k):
    arr = [0] * k
    for i in range(k):
        arr[i] = code % 3
        code //= 3
    return tuple(arr)

def swap_color(arr):
    return tuple(0 if v == 0 else (3 - v) for v in arr)

def build_canon_table(k, perms):
    n_states = 3 ** k
    canon_to_id = {}
    idx_arr = np.zeros(n_states, dtype=np.int32)
    sign_arr = np.zeros(n_states, dtype=np.int8)
    def min_orbit(t):
        return min(tuple(t[i] for i in p) for p in perms)
    for s in range(n_states):
        t = decode_base3(s, k)
        c1 = min_orbit(t)
        c2 = min_orbit(swap_color(t))
        if c1 == c2:
            idx_arr[s] = 0; sign_arr[s] = 0
        elif c1 < c2:
            if c1 not in canon_to_id: canon_to_id[c1] = len(canon_to_id)
            idx_arr[s] = canon_to_id[c1]; sign_arr[s] = 1
        else:
            if c2 not in canon_to_id: canon_to_id[c2] = len(canon_to_id)
            idx_arr[s] = canon_to_id[c2]; sign_arr[s] = -1
    return idx_arr, sign_arr, len(canon_to_id), canon_to_id

PERMS_2x2 = [
    (0,1,2,3), (2,0,3,1), (3,2,1,0), (1,3,0,2),
    (1,0,3,2), (2,3,0,1), (0,2,1,3), (3,1,2,0),
]
PERMS_PLUS5 = [
    (0,1,2,3,4), (0,4,3,1,2), (0,2,1,4,3), (0,3,4,2,1),
    (0,1,2,4,3), (0,2,1,3,4), (0,3,4,1,2), (0,4,3,2,1),
]
PERMS_DIAG5 = [
    (0,1,2,3,4), (0,3,1,4,2), (0,4,3,2,1), (0,2,4,1,3),
    (0,2,1,4,3), (0,3,4,1,2), (0,1,3,2,4), (0,4,2,3,1),
]

IDX_2x2, SGN_2x2, N_2x2, MAP_2x2 = build_canon_table(4, PERMS_2x2)
IDX_PLUS5, SGN_PLUS5, N_PLUS5, MAP_PLUS5 = build_canon_table(5, PERMS_PLUS5)
IDX_DIAG5, SGN_DIAG5, N_DIAG5, MAP_DIAG5 = build_canon_table(5, PERMS_DIAG5)

N_PAT = N_2x2 + N_PLUS5 + N_DIAG5  # 8 + 29 + 29 = 66
N_COMPACT = 22  # compact 1D + tactical + reserve features
D = N_PAT + N_COMPACT

def extract_all(data):
    N_pos = len(data["n"])
    X = np.empty((N_pos, 2 * D), dtype=np.float32)
    for i in range(N_pos):
        n = int(data["n"][i])
        board = data["boards"][i, :n, :n]
        init_rb = int(data["init_rb"][i])
        init_rw = int(data["init_rw"][i])
        to_play = int(data["to_play"][i])
        phase = int(data["phase"][i])
        rb = int(data["rb"][i])
        rw = int(data["rw"][i])
        is_bonus = int(data["is_bonus"][i])

        b3 = np.where(board == 1, 1, np.where(board == -1, 2, 0)).astype(np.int32)
        vec = np.zeros(D, dtype=np.float32)

        # 2x2
        c2 = (b3[:-1, :-1] + 3*b3[:-1, 1:] + 9*b3[1:, :-1] + 27*b3[1:, 1:]).ravel()
        np.add.at(vec, IDX_2x2[c2], SGN_2x2[c2])
        # PLUS5
        off = N_2x2
        cp = (b3[1:-1, 1:-1] + 3*b3[:-2, 1:-1] + 9*b3[2:, 1:-1] + 27*b3[1:-1, 2:] + 81*b3[1:-1, :-2]).ravel()
        np.add.at(vec, off + IDX_PLUS5[cp], SGN_PLUS5[cp])
        # DIAG5
        off += N_PLUS5
        cd = (b3[1:-1, 1:-1] + 3*b3[:-2, :-2] + 9*b3[:-2, 2:] + 27*b3[2:, :-2] + 81*b3[2:, 2:]).ravel()
        np.add.at(vec, off + IDX_DIAG5[cd], SGN_DIAG5[cd])

        if to_play == -1:
            vec[:N_PAT] = -vec[:N_PAT]

        # Compact 1D line counts (fast vectorized)
        l4_b_cells = np.zeros((n, n), dtype=np.int8)
        l4_w_cells = np.zeros((n, n), dtype=np.int8)
        b4_b = b4_w = c3_b = c3_w = s3_b = s3_w = c2_b = c2_w = 0

        for (w0, w1, w2, w3, w4, r0, c0, dr, dc) in [
            (b3[:, :-4], b3[:, 1:-3], b3[:, 2:-2], b3[:, 3:-1], b3[:, 4:], 0, 0, 0, 1),
            (b3[:-4, :], b3[1:-3, :], b3[2:-2, :], b3[3:-1, :], b3[4:, :], 0, 0, 1, 0),
            (b3[:-4, :-4], b3[1:-3, 1:-3], b3[2:-2, 2:-2], b3[3:-1, 3:-1], b3[4:, 4:], 0, 0, 1, 1),
            (b3[:-4, 4:], b3[1:-3, 3:-1], b3[2:-2, 2:-2], b3[3:-1, 1:-3], b3[4:, :-4], 0, 4, 1, -1),
        ]:
            bc = (w0==1).astype(np.int8) + (w1==1) + (w2==1) + (w3==1) + (w4==1)
            wc = (w0==2).astype(np.int8) + (w1==2) + (w2==2) + (w3==2) + (w4==2)
            b4_b += int(np.sum((bc == 4) & (wc == 1)))
            b4_w += int(np.sum((wc == 4) & (bc == 1)))
            c3_b += int(np.sum((bc == 3) & (wc == 0)))
            c3_w += int(np.sum((wc == 3) & (bc == 0)))
            s3_b += int(np.sum((bc == 3) & (wc == 1)))
            s3_w += int(np.sum((wc == 3) & (bc == 1)))
            c2_b += int(np.sum((bc == 2) & (wc == 0)))
            c2_w += int(np.sum((wc == 2) & (bc == 0)))

            m4b = (bc == 4) & (wc == 0)
            if np.any(m4b):
                rr, cc = np.where(m4b)
                for k, wk in enumerate((w0, w1, w2, w3, w4)):
                    em = (wk[rr, cc] == 0)
                    if np.any(em): l4_b_cells[r0 + rr[em] + k*dr, c0 + cc[em] + k*dc] += 1
            m4w = (wc == 4) & (bc == 0)
            if np.any(m4w):
                rr, cc = np.where(m4w)
                for k, wk in enumerate((w0, w1, w2, w3, w4)):
                    em = (wk[rr, cc] == 0)
                    if np.any(em): l4_w_cells[r0 + rr[em] + k*dr, c0 + cc[em] + k*dc] += 1

        ob_b = int(np.sum(b3 == 1)); ob_w = int(np.sum(b3 == 2))
        l4_b = int(np.sum(l4_b_cells > 0)); l4_w = int(np.sum(l4_w_cells > 0))
        if to_play == 1:
            my_res, opp_res = rb, rw
            my_ob, opp_ob = ob_b, ob_w
            my_l4, opp_l4 = l4_b, l4_w
            b4_d, c3_d, s3_d, c2_d = b4_b - b4_w, c3_b - c3_w, s3_b - s3_w, c2_b - c2_w
        else:
            my_res, opp_res = rw, rb
            my_ob, opp_ob = ob_w, ob_b
            my_l4, opp_l4 = l4_w, l4_b
            b4_d, c3_d, s3_d, c2_d = b4_w - b4_b, c3_w - c3_b, s3_w - s3_b, c2_w - c2_b

        res_frac = max(0.0, min(1.0, (my_res + opp_res) / max(1.0, float(init_rb + init_rw))))
        pt = 1.0 - res_frac

        g = vec[N_PAT:]
        g[0] = 1.0
        g[1] = my_res - opp_res
        g[2] = my_ob - opp_ob
        g[3] = 1.0 if (is_bonus == 0 and my_res == opp_res) else 0.0
        g[4] = 1.0 if is_bonus else 0.0
        g[5] = 1.0 if phase == 2 else 0.0
        g[6] = 1.0 if my_l4 >= 1 else 0.0        # STEP: immediate capture available!
        g[7] = 1.0 if opp_l4 >= 1 else 0.0       # STEP: opp has live4
        g[8] = 1.0 if opp_l4 >= 2 else 0.0       # STEP: opp has UNBLOCKABLE double-4!
        g[9] = min(my_l4, 8)
        g[10] = min(opp_l4, 8)
        g[11] = b4_d
        g[12] = c3_d
        g[13] = s3_d
        g[14] = c2_d
        g[15] = 1.0 / (my_res + 1.0)
        g[16] = 1.0 / (opp_res + 1.0)
        g[17] = (1.0 / (my_res + 1.0)) if my_l4 == 0 else 0.0
        g[18] = (1.0 / (opp_res + 1.0)) if opp_l4 == 0 else 0.0
        g[19] = (my_res + my_ob) - (opp_res + opp_ob)
        g[20] = 1.0 if (my_l4 >= opp_res and my_l4 > 0) else 0.0
        g[21] = 1.0 if (opp_l4 >= my_res and opp_l4 > 0) else 0.0

        X[i, :D] = vec * (1.0 - pt)
        X[i, D:] = vec * pt
    return X

def main():
    t0 = time.perf_counter()
    data = np.load(ROOT / "engine/logs/texel_dataset.npz")
    X = extract_all(data)
    print(f"Extracted {X.shape} in {time.perf_counter()-t0:.1f}s")

    plys = data["ply"]
    game_ids = np.zeros(len(plys), dtype=np.int32)
    gid = 0
    for i in range(1, len(plys)):
        if plys[i] == 0: gid += 1
        game_ids[i] = gid

    # Fit on bounded win_val = tanh(val_logit / 2) in [-1, 1]
    y = np.tanh(data["val_logit"].astype(np.float64) * 0.5)
    val_m = (game_ids % 5 == 0)
    tr_m = ~val_m
    Xtr, ytr = X[tr_m].astype(np.float64), y[tr_m]
    Xva, yva = X[val_m].astype(np.float64), y[val_m]

    XtX = Xtr.T @ Xtr; Xty = Xtr.T @ ytr
    best = (-1e9, 0, None)
    for alpha in [20, 80, 250, 600, 1500]:
        w = np.linalg.solve(XtX + alpha * np.eye(2 * D), Xty)
        r2_tr = 1 - np.sum((ytr - Xtr@w)**2)/np.sum((ytr - ytr.mean())**2)
        r2_va = 1 - np.sum((yva - Xva@w)**2)/np.sum((yva - yva.mean())**2)
        print(f"alpha={alpha:5d} | Train R2={r2_tr:.4f} | Val R2={r2_va:.4f}")
        if r2_va > best[0]: best = (r2_va, alpha, w)

    w_all = np.linalg.solve(X.T.astype(np.float64) @ X.astype(np.float64) + best[1] * np.eye(2 * D),
                            X.T.astype(np.float64) @ y)

    # Scale: win_val=1.0 -> 800 cp
    SCALE = 800.0
    print("\n=== Learned 2x2 Pattern Weights (cp) ===")
    rev_2x2 = {v: k for k, v in MAP_2x2.items()}
    for fid in range(N_2x2):
        pat = rev_2x2[fid]
        print(f"  2x2 {pat}: early={w_all[fid]*SCALE:+6.1f}  late={w_all[D+fid]*SCALE:+6.1f}")

    gnames = ["bias","res_diff","ob_diff","parity","bonus","remove",
              "my_l4>=1","opp_l4>=1","opp_l4>=2","my_l4","opp_l4",
              "b4_d","c3_d","s3_d","c2_d","inv_my_r","inv_opp_r",
              "st_my","st_opp","tot_diff","my_l4_win","opp_l4_win"]
    print("\n=== Learned Compact 1D & Global Weights (cp) ===")
    for k, nm in enumerate(gnames):
        print(f"  {nm:10s}: early={w_all[N_PAT+k]*SCALE:+7.1f}  late={w_all[D+N_PAT+k]*SCALE:+7.1f}")

    # Export ONLY the 2D pattern LUTs (2x2, Plus5, Diag5) as clean int16_t tables!
    def expand_lut(idx_arr, sign_arr, we, wl):
        le = np.zeros(len(idx_arr), dtype=np.int16)
        ll = np.zeros(len(idx_arr), dtype=np.int16)
        for s in range(len(idx_arr)):
            sg = int(sign_arr[s])
            if sg != 0:
                fi = int(idx_arr[s])
                le[s] = int(np.clip(round(sg * we[fi] * SCALE), -10000, 10000))
                ll[s] = int(np.clip(round(sg * wl[fi] * SCALE), -10000, 10000))
        return le, ll

    o = 0
    l2e, l2l = expand_lut(IDX_2x2, SGN_2x2, w_all[o:o+N_2x2], w_all[D+o:D+o+N_2x2]); o += N_2x2
    lpe, lpl = expand_lut(IDX_PLUS5, SGN_PLUS5, w_all[o:o+N_PLUS5], w_all[D+o:D+o+N_PLUS5]); o += N_PLUS5
    lde, ldl = expand_lut(IDX_DIAG5, SGN_DIAG5, w_all[o:o+N_DIAG5], w_all[D+o:D+o+N_DIAG5]); o += N_DIAG5

    def fmt_arr(name, arr):
        return f"static constexpr int16_t {name}[{len(arr)}] = {{\n    " + ", ".join(str(int(x)) for x in arr) + "\n};\n"

    hdr = "// Auto-generated Texel-tuned 2D Fortress Pattern LUTs (zero NN)\n#pragma once\n#include <cstdint>\n\nnamespace cg_pat {\n\n"
    hdr += fmt_arr("LUT_2x2_E", l2e) + fmt_arr("LUT_2x2_L", l2l)
    hdr += fmt_arr("LUT_P5_E", lpe)  + fmt_arr("LUT_P5_L", lpl)
    hdr += fmt_arr("LUT_D5_E", lde)  + fmt_arr("LUT_D5_L", ldl)
    hdr += "\n} // namespace cg_pat\n"
    (ROOT / "engine/pat2d_luts.hpp").write_text(hdr)
    print(f"Wrote engine/pat2d_luts.hpp ({len(hdr)} bytes)")

if __name__ == "__main__":
    main()
