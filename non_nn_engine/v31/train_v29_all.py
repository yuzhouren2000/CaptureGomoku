"""v29 Pure-Classical Residual N-Tuple Trainer (Honest Block-Level Validation!):
Key Innovation:
  1. Fit 5-fold Block-OOF baseline Value GBDT on 166 classical+Gomoku features -> y_base_oof.
  2. Fit Line-6, Line-7, 3x3 D4 N-Tuple LUTs on the DE-CONFOUNDED RESIDUAL `r = y - y_base_oof`!
     (Eliminates reserve_diff confounding so N-Tuple weights learn pure 2D shape/positional value!)
  3. Train Dual Specialized Value GBDTs (Small n<=11: 550x63, Large n>=13: 650x63) on 180 feats.
  4. Retrain 48-feat PHASE_PLACE Policy with de-confounded positional N-Tuple deltas!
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
from train_v28_all import make_block_val_mask
from train_policies_v20 import eval_topk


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

    # 1. Extract 166 C++ features (reuse /tmp/libfeat166.so if present, else compile)
    so166 = Path("/tmp/libfeat166.so")
    if not so166.exists():
        raise RuntimeError("Run train_v28_all.py first or compile /tmp/libfeat166.so")
    lib166 = ctypes.CDLL(str(so166))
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
    print(f"Extracted 166 C++ features in {time.perf_counter()-t0:.1f}s")

    # 2. Compute 5-fold Block-OOF baseline prediction y_base so N-Tuple fits PURE POSITIONAL RESIDUAL!
    t_b = time.perf_counter()
    tr_idx = np.where(tr_mask)[0]
    fold_ids = (tr_idx // 200) % 5
    y_base_oof = np.zeros(N, dtype=np.float32)
    for f in range(5):
        f_tr = tr_idx[fold_ids != f]
        f_va = tr_idx[fold_ids == f]
        bst_b = lgb.train(
            {"objective": "regression", "metric": "rmse", "learning_rate": 0.08,
             "num_leaves": 31, "min_child_samples": 60, "subsample": 0.85, "subsample_freq": 1,
             "colsample_bytree": 0.8, "n_jobs": 2, "verbose": -1, "seed": 42 + f},
            lgb.Dataset(X166[f_tr], label=y[f_tr]),
            num_boost_round=120,
        )
        y_base_oof[f_va] = bst_b.predict(X166[f_va])
    y_res = (y - y_base_oof).astype(np.float32)
    print(f"Computed 5-fold OOF baseline residual (std(y)={y[tr_mask].std():.3f} -> std(res)={y_res[tr_mask].std():.3f}) in {time.perf_counter()-t_b:.1f}s")

    # 3. 5-Fold Block-OOF Residual N-Tuple extraction
    t1 = time.perf_counter()
    M_l6 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l6")
    M_l7 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l7")
    M_p3 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "p3")
    st3 = compute_stages_3(data["rb"], data["rw"])
    st2 = compute_stages_2(data["rb"], data["rw"])

    X14 = np.zeros((N, 14), dtype=np.float32)
    for f in range(5):
        f_tr_idx = tr_idx[fold_ids != f]
        f_va_idx = tr_idx[fold_ids == f]
        W6 = np.zeros((3, L6_NUM), dtype=np.float32)
        W7 = np.zeros((2, L7_NUM), dtype=np.float32)
        W3 = np.zeros((3, P3_NUM), dtype=np.float32)
        f_tr_m = np.zeros(N, dtype=bool); f_tr_m[f_tr_idx] = True
        for s in range(3):
            W6[s] = fit_ridge_weights(M_l6[f_tr_m & (st3 == s)], y_res[f_tr_m & (st3 == s)], damp=35.0)
            W3[s] = fit_ridge_weights(M_p3[f_tr_m & (st3 == s)], y_res[f_tr_m & (st3 == s)], damp=55.0)
        for s in range(2):
            W7[s] = fit_ridge_weights(M_l7[f_tr_m & (st2 == s)], y_res[f_tr_m & (st2 == s)], damp=45.0)
        hdr_f = f"/tmp/nt29_fold_{f}.hpp"
        so_f = f"/tmp/libnt29_fold_{f}.so"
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
        W_l6[s] = fit_ridge_weights(M_l6[tr_mask & (st3 == s)], y_res[tr_mask & (st3 == s)], damp=35.0)
        W_p3[s] = fit_ridge_weights(M_p3[tr_mask & (st3 == s)], y_res[tr_mask & (st3 == s)], damp=55.0)
    for s in range(2):
        W_l7[s] = fit_ridge_weights(M_l7[tr_mask & (st2 == s)], y_res[tr_mask & (st2 == s)], damp=45.0)
    export_ntuple_v24_header("engine/ntuple_lut.hpp", W_l6, W_l7, W_p3)
    lib_nt = compile_nt14_extractor("engine/ntuple_lut.hpp", "/tmp/libnt29_final.so")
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
    print(f"5-Fold Residual N-Tuple done in {time.perf_counter()-t1:.1f}s")

    X = np.hstack([X166, X14])

    # 4. Train Dual Specialized Value GBDTs (Small 550x63, Large 650x63)
    tr_sm = tr_mask & (ns <= 11)
    va_sm = val_mask & (ns <= 11)
    w_sm = np.where(is_dag[tr_sm] == 1, 1.3, 1.0)
    dtr_s = lgb.Dataset(X[tr_sm], label=y[tr_sm], weight=w_sm)
    dva_s = lgb.Dataset(X[va_sm], label=y[va_sm], reference=dtr_s)
    bst_sm = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.04,
         "num_leaves": 63, "min_child_samples": 55, "subsample": 0.85, "subsample_freq": 1,
         "colsample_bytree": 0.75, "reg_alpha": 1.0, "reg_lambda": 8.0,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_s, num_boost_round=550, valid_sets=[dva_s], callbacks=[lgb.log_evaluation(150)],
    )

    tr_lg = tr_mask & (ns >= 13)
    va_lg = val_mask & (ns >= 13)
    w_lg = np.where(is_dag[tr_lg] == 1, 1.8, 1.0)
    dtr_l = lgb.Dataset(X[tr_lg], label=y[tr_lg], weight=w_lg)
    dva_l = lgb.Dataset(X[va_lg], label=y[va_lg], reference=dtr_l)
    bst_lg = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.04,
         "num_leaves": 63, "min_child_samples": 55, "subsample": 0.85, "subsample_freq": 1,
         "colsample_bytree": 0.75, "reg_alpha": 1.0, "reg_lambda": 8.0,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_l, num_boost_round=650, valid_sets=[dva_l], callbacks=[lgb.log_evaluation(150)],
    )

    pred_va = np.zeros(val_mask.sum(), dtype=np.float32)
    ns_va = ns[val_mask]
    ms = ns_va <= 11; ml = ns_va > 11
    pred_va[ms] = bst_sm.predict(X[val_mask][ms])
    pred_va[ml] = bst_lg.predict(X[val_mask][ml])
    y_va = y[val_mask]
    r2_all = 1.0 - np.sum((y_va - pred_va) ** 2) / np.sum((y_va - y_va.mean()) ** 2)
    sign_acc = np.mean((pred_va > 0) == (y_va > 0))
    print(f"\n==> v29 RESIDUAL N-TUPLE DUAL VALUE GBDT (180 C++ feats, HONEST BLOCK VAL):")
    print(f"    Overall Val R2 = {r2_all:.4f} | SignAcc = {sign_acc*100:.2f}%")
    for sz in [9, 11, 13, 15]:
        msz = (ns_va == sz)
        if msz.sum() > 0:
            r2_s = 1.0 - np.sum((y_va[msz] - pred_va[msz]) ** 2) / np.sum((y_va[msz] - y_va[msz].mean()) ** 2)
            print(f"    n={sz:2d}: Val R2 = {r2_s:.4f} (N={msz.sum()})")
    export_dual_gbdt_header(bst_sm, bst_lg, "engine/gbdt_eval.hpp", 180)

    # 5. Recompile pol48 against new residual ntuple_lut.hpp and retrain 48-feat Policy
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libpol48_v29.so", "/tmp/pol48.cpp"])
    lib_p = ctypes.CDLL("/tmp/libpol48_v29.so")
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
    print(f"==> v29 48-feat Residual-NT PHASE_PLACE Val: Top-1={t1*100:.1f}% | Top-3={t3*100:.1f}% | Top-5={t5*100:.1f}%")
    export_policy_header_v26(bst_p, "engine/gbdt_policy.hpp", "cge_policy", 48)


if __name__ == "__main__":
    main()
