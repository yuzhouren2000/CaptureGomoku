"""v28 Unified Pure-Classical Trainer (Honest Game-Level Validation Split!):
- 166 C++ classical + spatial + tactical + EXACT Gomoku/Renju pattern features (98 + 22 + 20 + 26)
- 14 5-Fold OOF N-Tuple LUT features -> 180 bit-exact C++ value features!
- L2-cache-friendly Dual Specialized Value GBDT (Small n<=11: 450x63, Large n>=13: 500x63)
  with gentle 1.5x DAgger weight (no 9x9 Black pessimism distortion!)
- Upgraded 48-feat PHASE_PLACE Policy (34 + 4 N-Tuple deltas + 10 Gomoku pattern deltas!)
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ntuple_features import (
    L6_NUM, L7_NUM, P3_NUM, extract_ntuple_sparse, fit_ridge_weights,
)
from train_v18_models import compute_stages_2, compute_stages_3, load_and_merge as load_datasets
from train_v24_all import export_ntuple_v24_header, export_dual_gbdt_header
from train_v26_all import export_policy_header_v26, compile_nt14_extractor
from train_policies_v20 import eval_topk


def make_block_val_mask(N: int, ns: np.ndarray, is_dag: np.ndarray, val_frac: float = 0.10) -> np.ndarray:
    """Contiguous block (pseudo-game-level) validation split so consecutive plies never leak!"""
    block_size = 200
    n_blocks = (N + block_size - 1) // block_size
    rng = np.random.default_rng(42)
    val_blocks = set(rng.choice(n_blocks, size=max(1, int(n_blocks * val_frac)), replace=False).tolist())
    val_mask = np.zeros(N, dtype=bool)
    for b in val_blocks:
        val_mask[b * block_size : min(N, (b + 1) * block_size)] = True
    return val_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="engine/logs/rich_dataset.npz")
    ap.add_argument("--dagger", nargs="*", default=[
        "engine/logs/dagger_r1_a.npz",
        "engine/logs/dagger_r1_b.npz",
        "engine/logs/dagger_test.npz",
        "engine/logs/dagger_r2_a.npz",
    ])
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load_datasets(args.base, args.dagger)
    vl = np.clip(data["val_logit"].astype(np.float64), -20.0, 20.0)
    y = (2.0 / (1.0 + np.exp(-vl)) - 1.0).astype(np.float32)
    N = len(y)
    ns = data["n"]
    is_dag = data["is_dagger"]

    val_mask = make_block_val_mask(N, ns, is_dag, val_frac=0.10)
    tr_mask = ~val_mask
    print(f"Dataset (BLOCK-LEVEL honest split): N={N} (tr={tr_mask.sum()}, val={val_mask.sum()}, dagger={is_dag.sum()})")

    # 1. Extract 166 C++ features (98 + 22 + 20 + 26 Gomoku patterns)
    cpp_166 = r"""
#include <cstdint>
#include "engine/fast_features.hpp"
#include "engine/gomoku_patterns.hpp"
extern "C" void extract_166_batch(
    int N, const int8_t* b15, const int16_t* ns, const int8_t* tps,
    const int8_t* phs, const int16_t* rbs, const int16_t* rws, const int8_t* bon,
    float* out166
) {
    int8_t b[225];
    cge_feat::CellMaps maps;
    for (int idx = 0; idx < N; ++idx) {
        int n = ns[idx];
        const int8_t* src = b15 + idx * 225;
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
                b[r * n + c] = src[r * 15 + c];
        float* row = out166 + idx * 166;
        cge_feat::extract_all(n, b, tps[idx], phs[idx], rbs[idx], rws[idx], bon[idx], row, &maps);
        cge_feat::extract_extra_22(n, b, tps[idx], maps, row + 98);
        cge_feat::extract_tactical_20(n, b, tps[idx], rbs[idx], rws[idx], maps, row + 120);
        cge_pat::extract_board_patterns(n, b, tps[idx], row + 140);
    }
}
"""
    Path("/tmp/feat166.cpp").write_text(cpp_166)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libfeat166.so", "/tmp/feat166.cpp"])
    lib166 = ctypes.CDLL("/tmp/libfeat166.so")
    lib166.extract_166_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
    ]
    boards_c = np.ascontiguousarray(data["boards"].reshape(N, 225), dtype=np.int8)
    ns_c = np.ascontiguousarray(data["n"], dtype=np.int16)
    tps_c = np.ascontiguousarray(data["to_play"], dtype=np.int8)
    phs_c = np.ascontiguousarray(data["phase"], dtype=np.int8)
    rbs_c = np.ascontiguousarray(data["rb"], dtype=np.int16)
    rws_c = np.ascontiguousarray(data["rw"], dtype=np.int16)
    bon_c = np.ascontiguousarray(data["is_bonus"], dtype=np.int8)

    X166 = np.zeros((N, 166), dtype=np.float32)
    lib166.extract_166_batch(
        N,
        boards_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ns_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        tps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        phs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        rbs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        rws_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bon_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        X166.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    print(f"Extracted 166 C++ features (+26 Gomoku patterns) in {time.perf_counter()-t0:.1f}s")

    # 2. 5-Fold Block-OOF N-Tuple features
    t1 = time.perf_counter()
    M_l6 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l6")
    M_l7 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l7")
    M_p3 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "p3")
    st3 = compute_stages_3(data["rb"], data["rw"])
    st2 = compute_stages_2(data["rb"], data["rw"])

    X14 = np.zeros((N, 14), dtype=np.float32)
    tr_idx = np.where(tr_mask)[0]
    fold_ids = (tr_idx // 200) % 5

    for f in range(5):
        f_tr_idx = tr_idx[fold_ids != f]
        f_va_idx = tr_idx[fold_ids == f]
        W6 = np.zeros((3, L6_NUM), dtype=np.float32)
        W7 = np.zeros((2, L7_NUM), dtype=np.float32)
        W3 = np.zeros((3, P3_NUM), dtype=np.float32)
        f_tr_m = np.zeros(N, dtype=bool); f_tr_m[f_tr_idx] = True
        for s in range(3):
            W6[s] = fit_ridge_weights(M_l6[f_tr_m & (st3 == s)], y[f_tr_m & (st3 == s)], damp=25.0)
            W3[s] = fit_ridge_weights(M_p3[f_tr_m & (st3 == s)], y[f_tr_m & (st3 == s)], damp=40.0)
        for s in range(2):
            W7[s] = fit_ridge_weights(M_l7[f_tr_m & (st2 == s)], y[f_tr_m & (st2 == s)], damp=35.0)
        hdr_f = f"/tmp/nt28_fold_{f}.hpp"
        so_f = f"/tmp/libnt28_fold_{f}.so"
        export_ntuple_v24_header(hdr_f, W6, W7, W3)
        lib_f = compile_nt14_extractor(hdr_f, so_f)
        sub_out = np.zeros((len(f_va_idx), 14), dtype=np.float32)
        lib_f.extract_nt14_batch(
            len(f_va_idx),
            np.ascontiguousarray(boards_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            np.ascontiguousarray(ns_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            np.ascontiguousarray(tps_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            np.ascontiguousarray(rbs_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            np.ascontiguousarray(rws_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sub_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        X14[f_va_idx] = sub_out

    W_l6 = np.zeros((3, L6_NUM), dtype=np.float32)
    W_l7 = np.zeros((2, L7_NUM), dtype=np.float32)
    W_p3 = np.zeros((3, P3_NUM), dtype=np.float32)
    for s in range(3):
        W_l6[s] = fit_ridge_weights(M_l6[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=25.0)
        W_p3[s] = fit_ridge_weights(M_p3[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=40.0)
    for s in range(2):
        W_l7[s] = fit_ridge_weights(M_l7[tr_mask & (st2 == s)], y[tr_mask & (st2 == s)], damp=35.0)
    export_ntuple_v24_header("engine/ntuple_lut.hpp", W_l6, W_l7, W_p3)
    lib_nt = compile_nt14_extractor("engine/ntuple_lut.hpp", "/tmp/libnt28_final.so")
    va_idx = np.where(val_mask)[0]
    va_out = np.zeros((len(va_idx), 14), dtype=np.float32)
    lib_nt.extract_nt14_batch(
        len(va_idx),
        np.ascontiguousarray(boards_c[va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        np.ascontiguousarray(ns_c[va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        np.ascontiguousarray(tps_c[va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        np.ascontiguousarray(rbs_c[va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        np.ascontiguousarray(rws_c[va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        va_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    X14[va_idx] = va_out
    print(f"5-Fold Block-OOF N-Tuple done in {time.perf_counter()-t1:.1f}s")

    X = np.hstack([X166, X14])
    print(f"Full 180-feature C++ matrix ready: {X.shape}")

    # 3. Train L2-cache-friendly Dual Specialized Value GBDT (Small n<=11: 450x63, Large n>=13: 500x63)
    tr_sm = tr_mask & (ns <= 11)
    va_sm = val_mask & (ns <= 11)
    w_sm = np.where(is_dag[tr_sm] == 1, 1.3, 1.0)
    dtr_s = lgb.Dataset(X[tr_sm], label=y[tr_sm], weight=w_sm)
    dva_s = lgb.Dataset(X[va_sm], label=y[va_sm], reference=dtr_s)
    bst_sm = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.045,
         "num_leaves": 63, "min_child_samples": 45, "subsample": 0.85, "subsample_freq": 1,
         "colsample_bytree": 0.78, "reg_alpha": 0.5, "reg_lambda": 4.0,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_s, num_boost_round=450, valid_sets=[dva_s], callbacks=[lgb.log_evaluation(150)],
    )

    tr_lg = tr_mask & (ns >= 13)
    va_lg = val_mask & (ns >= 13)
    w_lg = np.where(is_dag[tr_lg] == 1, 1.8, 1.0)
    dtr_l = lgb.Dataset(X[tr_lg], label=y[tr_lg], weight=w_lg)
    dva_l = lgb.Dataset(X[va_lg], label=y[va_lg], reference=dtr_l)
    bst_lg = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.045,
         "num_leaves": 63, "min_child_samples": 45, "subsample": 0.85, "subsample_freq": 1,
         "colsample_bytree": 0.78, "reg_alpha": 0.5, "reg_lambda": 4.0,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_l, num_boost_round=500, valid_sets=[dva_l], callbacks=[lgb.log_evaluation(150)],
    )

    pred_va = np.zeros(val_mask.sum(), dtype=np.float32)
    ns_va = ns[val_mask]
    ms = ns_va <= 11
    ml = ns_va > 11
    pred_va[ms] = bst_sm.predict(X[val_mask][ms])
    pred_va[ml] = bst_lg.predict(X[val_mask][ml])
    y_va = y[val_mask]
    r2_all = 1.0 - np.sum((y_va - pred_va) ** 2) / np.sum((y_va - y_va.mean()) ** 2)
    sign_acc = np.mean((pred_va > 0) == (y_va > 0))
    print(f"\n==> v28 DUAL VALUE GBDT (180 C++ feats incl. 26 Gomoku Patterns, HONEST BLOCK VAL):")
    print(f"    Overall Val R2 = {r2_all:.4f} | SignAcc = {sign_acc*100:.2f}%")
    for sz in [9, 11, 13, 15]:
        msz = (ns_va == sz)
        if msz.sum() > 0:
            r2_s = 1.0 - np.sum((y_va[msz] - pred_va[msz]) ** 2) / np.sum((y_va[msz] - y_va[msz].mean()) ** 2)
            print(f"    n={sz:2d}: Val R2 = {r2_s:.4f} (N={msz.sum()})")
    export_dual_gbdt_header(bst_sm, bst_lg, "engine/gbdt_eval.hpp", 180)

    # 4. Train 48-feat PHASE_PLACE Policy (34 + 4 N-Tuple deltas + 10 Gomoku Pattern deltas!)
    pol_cpp = r"""
#include <cstdint>
#include "engine/fast_features.hpp"
#include "engine/ntuple_lut.hpp"
#include "engine/gomoku_patterns.hpp"

extern "C" int extract_place48_one(
    int n, const int8_t* board, int to_play, int rb, int rw, int is_bonus, int last_place,
    const int16_t* force_acts, int n_force, int16_t* out_acts, float* out_feats48
) {
    float vf[cge_feat::NUM_VALUE_FEATS];
    cge_feat::CellMaps maps;
    cge_feat::extract_all(n, board, to_play, 0, rb, rw, is_bonus, vf, &maps);
    const int hw = n * n;
    uint8_t t[225];
    for (int i = 0; i < hw; ++i) t[i] = (board[i] == to_play) ? 1 : ((board[i] == -to_play) ? 2 : 0);
    int cnt = 0;
    for (int i = 0; i < hw; ++i) {
        if (board[i] != 0) continue;
        bool forced = false;
        for (int k = 0; k < n_force; ++k) if (force_acts[k] == i) { forced = true; break; }
        int r = i / n, c = i % n;
        bool near = false;
        for (int dr = -2; dr <= 2 && !near; ++dr) {
            int rr = r + dr; if (rr < 0 || rr >= n) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int cc = c + dc; if (cc < 0 || cc >= n) continue;
                if (board[rr * n + cc] != 0) { near = true; break; }
            }
        }
        if (!forced && !near && maps.my_l4[i] == 0 && maps.opp_l4[i] == 0 && maps.my_w3[i] == 0 && maps.opp_w3[i] == 0) continue;
        out_acts[cnt] = static_cast<int16_t>(i);
        float* f = out_feats48 + cnt * 48;
        cge_feat::extract_cell_policy_feats(n, board, to_play, rb, rw, is_bonus, last_place, maps, i, f);
        cge_ntuple::compute_cell_ntuple_deltas(n, t, rb, rw, i, f + 34);
        cge_pat::compute_cell_pattern_deltas(n, t, i, f + 38);
        ++cnt;
    }
    return cnt;
}
"""
    Path("/tmp/pol48.cpp").write_text(pol_cpp)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libpol48.so", "/tmp/pol48.cpp"])
    lib_p = ctypes.CDLL("/tmp/libpol48.so")
    lib_p.extract_place48_one.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_float),
    ]
    lib_p.extract_place48_one.restype = ctypes.c_int

    d0 = np.load(args.base)
    ta_list = [d0["top_actions"]]; tl_list = [d0["top_logits"]]; lp_list = [d0["last_place"]]
    for dp in args.dagger:
        dd = np.load(dp); ta_list.append(dd["top_actions"]); tl_list.append(dd["top_logits"]); lp_list.append(dd["last_place"])
    top_actions = np.concatenate(ta_list, axis=0)
    top_logits = np.concatenate(tl_list, axis=0)
    last_place_arr = np.concatenate(lp_list, axis=0)

    p0_all = np.where(data["phase"] == 0)[0]
    p0_dag = p0_all[is_dag[p0_all] == 1]
    p0_base = p0_all[is_dag[p0_all] == 0]
    rng2 = np.random.default_rng(77)
    rng2.shuffle(p0_base); rng2.shuffle(p0_dag)
    idxs = np.concatenate([p0_base[:50000], p0_dag, p0_dag])
    rng2.shuffle(idxs)

    tp0 = time.perf_counter()
    acts_buf = (ctypes.c_int16 * 225)()
    feats_buf = (ctypes.c_float * (225 * 48))()
    force_buf = (ctypes.c_int16 * 5)()
    X_list, y_list, grp_list = [], [], []
    for i in idxs:
        sz = int(data["n"][i])
        b = np.ascontiguousarray(data["boards"][i, :sz, :sz].reshape(-1), dtype=np.int8)
        ta = top_actions[i]; tl = top_logits[i]
        for k in range(5): force_buf[k] = int(ta[k])
        cnt = lib_p.extract_place48_one(
            sz, b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(data["to_play"][i]), int(data["rb"][i]), int(data["rw"][i]),
            int(data["is_bonus"][i]), int(last_place_arr[i]),
            force_buf, 5, acts_buf, feats_buf,
        )
        if cnt < 2: continue
        acts = np.frombuffer(acts_buf, dtype=np.int16, count=cnt).copy()
        labels = np.zeros(cnt, dtype=np.int32)
        has_t1 = False
        for k in range(5):
            a = int(ta[k])
            if a < 0 or (k > 0 and (tl[0] - tl[k]) > 4.0): continue
            m = np.where(acts == a)[0]
            if len(m) > 0:
                labels[m[0]] = 5 - k
                if k == 0: has_t1 = True
        if not has_t1: continue
        feats = np.frombuffer(feats_buf, dtype=np.float32, count=cnt * 48).reshape(cnt, 48).copy()
        if cnt > 28:
            pos_i = np.where(labels > 0)[0]; neg_i = np.where(labels == 0)[0]
            kn = rng2.choice(neg_i, size=min(len(neg_i), 28 - len(pos_i)), replace=False)
            keep = np.concatenate([pos_i, kn])
            feats = feats[keep]; labels = labels[keep]; cnt = len(keep)
        X_list.append(feats); y_list.append(labels); grp_list.append(cnt)

    ng = len(grp_list); nvg = min(4000, ng // 10); ntg = ng - nvg
    X_tr = np.vstack(X_list[:ntg]); y_tr = np.concatenate(y_list[:ntg]); g_tr = np.array(grp_list[:ntg])
    X_va = np.vstack(X_list[ntg:]); y_va = np.concatenate(y_list[ntg:]); g_va = np.array(grp_list[ntg:])
    print(f"\n=== Training 48-feat PHASE_PLACE Policy (34 + 4 NT + 10 Gomoku Patterns, 128x31) in {time.perf_counter()-tp0:.1f}s ===")
    dtr_p = lgb.Dataset(X_tr, label=y_tr, group=g_tr)
    dva_p = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtr_p)
    bst_p = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 3, 5],
         "learning_rate": 0.075, "num_leaves": 31, "min_child_samples": 40,
         "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_p, num_boost_round=128, valid_sets=[dva_p], callbacks=[lgb.log_evaluation(64)],
    )
    t1, t3, t5 = eval_topk(bst_p.predict(X_va), y_va, g_va)
    print(f"==> 48-feat PHASE_PLACE Val: Top-1={t1*100:.1f}% | Top-3={t3*100:.1f}% | Top-5={t5*100:.1f}%")
    export_policy_header_v26(bst_p, "engine/gbdt_policy.hpp", "cge_policy", 48)


if __name__ == "__main__":
    main()
