"""v26 Unified C++-Backed Trainer:
- 140 C++ classical + spatial + tactical fork/parity features (98 + 22 + 20)
- 5-Fold Out-of-Fold (OOF) 14-feat N-Tuple LUTs (eliminates in-sample overfitting!)
- 3-Head Board-Specialized Value GBDT:
    * Head 0 (n <= 9):  450 x 63
    * Head 1 (10..13):  450 x 63
    * Head 2 (n >= 14): 600 x 95 (15x15 specialist with 3.5x DAgger upsampling!)
- Retrained 38-feat PHASE_PLACE Policy (128x31, with score_move_n)
- Retrained 24-feat PHASE_REMOVE Policy (96x31)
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
from train_v24_all import export_ntuple_v24_header
from train_policies_v20 import eval_topk


def export_tri_gbdt_header(bst_9: lgb.Booster, bst_mid: lgb.Booster, bst_15: lgb.Booster, path: str, num_feats: int):
    def dump_one(bst: lgb.Booster, pfx: str):
        trees = bst.dump_model()["tree_info"]
        nodes_out, roots = [], []
        for t in trees:
            roots.append(len(nodes_out))
            def dfs(nd):
                idx = len(nodes_out)
                nodes_out.append(None)
                if "leaf_value" in nd:
                    nodes_out[idx] = (-1, -1, -1, float(nd["leaf_value"]))
                else:
                    l_i = dfs(nd["left_child"])
                    r_i = dfs(nd["right_child"])
                    nodes_out[idx] = (int(nd["split_feature"]), l_i, r_i, float(nd["threshold"]))
                return idx
            dfs(t["tree_structure"])
        lines = [
            f"static constexpr int {pfx}_TREES = {len(roots)};",
            f"static constexpr int {pfx}_NODES = {len(nodes_out)};",
            f"alignas(64) static constexpr int32_t {pfx}_ROOTS[{len(roots)}] = {{" +
            ", ".join(str(r) for r in roots) + "};",
            f"alignas(64) static constexpr Node {pfx}_ARR[{len(nodes_out)}] = {{",
        ]
        for feat, li, ri, val in nodes_out:
            lines.append(f"    {{{feat}, 0, {li}, {ri}, {val:.8e}f}},")
        lines[-1] = lines[-1].rstrip(",")
        lines.append("};")
        return "\n".join(lines), len(roots), len(nodes_out)

    s9, t9, n9 = dump_one(bst_9, "B9")
    sm, tm, nm = dump_one(bst_mid, "BM")
    s15, t15, n15 = dump_one(bst_15, "B15")
    code = f"""#pragma once
#include <cstdint>

namespace cge_gbdt {{

static constexpr int NUM_FEATS = {num_feats};

struct Node {{
    int16_t feat;
    int16_t pad;
    int32_t left;
    int32_t right;
    float val;
}};

{s9}

{sm}

{s15}

inline float eval_ensemble(const int32_t* roots, const Node* arr, int n_trees, const float* __restrict__ feats) {{
    float acc = 0.0f;
    for (int t = 0; t < n_trees; ++t) {{
        int idx = roots[t];
        while (true) {{
            const Node& nd = arr[idx];
            if (nd.feat < 0) {{ acc += nd.val; break; }}
            idx = (feats[nd.feat] <= nd.val) ? nd.left : nd.right;
        }}
    }}
    return acc;
}}

inline float predict_raw(const float* __restrict__ feats) {{
    // feats[12] is board size `n`
    if (feats[12] <= 9.5f) {{
        return eval_ensemble(B9_ROOTS, B9_ARR, B9_TREES, feats);
    }} else if (feats[12] <= 13.5f) {{
        return eval_ensemble(BM_ROOTS, BM_ARR, BM_TREES, feats);
    }}
    return eval_ensemble(B15_ROOTS, B15_ARR, B15_TREES, feats);
}}

}} // namespace cge_gbdt
"""
    Path(path).write_text(code)
    print(f"Exported Tri-Head GBDT -> {path} (9x9:{t9}t/{n9}n, 11-13:{tm}t/{nm}n, 15x15:{t15}t/{n15}n, {Path(path).stat().st_size/1024:.1f} KB)")


def export_policy_header_v26(bst: lgb.Booster, path: str, ns: str, num_feats: int):
    trees = bst.dump_model()["tree_info"]
    nodes_out, roots = [], []
    for t in trees:
        roots.append(len(nodes_out))
        def dfs(nd):
            idx = len(nodes_out)
            nodes_out.append(None)
            if "leaf_value" in nd:
                nodes_out[idx] = (-1, -1, -1, float(nd["leaf_value"]))
            else:
                l_i = dfs(nd["left_child"])
                r_i = dfs(nd["right_child"])
                nodes_out[idx] = (int(nd["split_feature"]), l_i, r_i, float(nd["threshold"]))
            return idx
        dfs(t["tree_structure"])
    lines = [
        "#pragma once",
        "#include <cstdint>",
        f"namespace {ns} {{",
        f"static constexpr int NUM_FEATS = {num_feats};",
        f"static constexpr int NUM_TREES = {len(roots)};",
        f"static constexpr int NUM_NODES = {len(nodes_out)};",
        "struct Node { int16_t feat; int16_t pad; int32_t left; int32_t right; float val; };",
        f"alignas(64) static constexpr int32_t TREE_ROOTS[{len(roots)}] = {{" +
        ", ".join(str(r) for r in roots) + "};",
        f"alignas(64) static constexpr Node NODES[{len(nodes_out)}] = {{",
    ]
    for feat, li, ri, val in nodes_out:
        lines.append(f"    {{{feat}, 0, {li}, {ri}, {val:.8e}f}},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("};")
    lines.append("""
inline float score_move_n(const float* __restrict__ feats, int n_trees) {
    float acc = 0.0f;
    int lim = (n_trees < NUM_TREES) ? n_trees : NUM_TREES;
    for (int t = 0; t < lim; ++t) {
        int idx = TREE_ROOTS[t];
        while (true) {
            const Node& nd = NODES[idx];
            if (nd.feat < 0) { acc += nd.val; break; }
            idx = (feats[nd.feat] <= nd.val) ? nd.left : nd.right;
        }
    }
    return acc;
}

inline float score_move(const float* __restrict__ feats) {
    return score_move_n(feats, NUM_TREES);
}
""")
    lines.append(f"}} // namespace {ns}\n")
    Path(path).write_text("\n".join(lines))
    print(f"Exported {ns} -> {path} ({len(roots)} trees, {len(nodes_out)} nodes, {Path(path).stat().st_size/1024:.1f} KB)")


def compile_nt14_extractor(hdr_path: str, so_path: str):
    cpp = f"""
#include <cstdint>
#include "{hdr_path}"
extern "C" void extract_nt14_batch(int N, const int8_t* b15, const int16_t* ns, const int8_t* tps, const int16_t* rbs, const int16_t* rws, float* out14) {{
    int8_t b[225];
    for (int idx = 0; idx < N; ++idx) {{
        int n = ns[idx];
        const int8_t* src = b15 + idx * 225;
        for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) b[r * n + c] = src[r * 15 + c];
        cge_ntuple::extract_ntuple_feats(n, b, tps[idx], rbs[idx], rws[idx], out14 + idx * 14);
    }}
}}
"""
    cpp_path = so_path + ".cpp"
    Path(cpp_path).write_text(cpp)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", so_path, cpp_path])
    lib = ctypes.CDLL(so_path)
    lib.extract_nt14_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
    ]
    return lib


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
    y = np.tanh(data["val_logit"].astype(np.float32))
    N = len(y)
    ns = data["n"]
    is_dag = data["is_dagger"]

    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    n_val = min(14000, N // 10)
    val_mask = np.zeros(N, dtype=bool)
    val_mask[perm[:n_val]] = True
    tr_mask = ~val_mask
    print(f"Dataset: N={N} (tr={tr_mask.sum()}, val={val_mask.sum()}, dagger={is_dag.sum()})")

    # 1. Extract 140 C++ classical + spatial + tactical features
    cpp_140 = r"""
#include <cstdint>
#include "engine/fast_features.hpp"
extern "C" void extract_140_batch(
    int N, const int8_t* b15, const int16_t* ns, const int8_t* tps,
    const int8_t* phs, const int16_t* rbs, const int16_t* rws, const int8_t* bon,
    float* out140
) {
    int8_t b[225];
    cge_feat::CellMaps maps;
    for (int idx = 0; idx < N; ++idx) {
        int n = ns[idx];
        const int8_t* src = b15 + idx * 225;
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
                b[r * n + c] = src[r * 15 + c];
        float* row = out140 + idx * 140;
        cge_feat::extract_all(n, b, tps[idx], phs[idx], rbs[idx], rws[idx], bon[idx], row, &maps);
        cge_feat::extract_extra_22(n, b, tps[idx], maps, row + 98);
        cge_feat::extract_tactical_20(n, b, tps[idx], rbs[idx], rws[idx], maps, row + 120);
    }
}
"""
    Path("/tmp/feat140.cpp").write_text(cpp_140)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libfeat140.so", "/tmp/feat140.cpp"])
    lib140 = ctypes.CDLL("/tmp/libfeat140.so")
    lib140.extract_140_batch.argtypes = [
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

    X140 = np.zeros((N, 140), dtype=np.float32)
    lib140.extract_140_batch(
        N,
        boards_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ns_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        tps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        phs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        rbs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        rws_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bon_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        X140.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    print(f"Extracted 140 C++ features in {time.perf_counter()-t0:.1f}s")

    # 2. 5-Fold Out-of-Fold (OOF) N-Tuple features to eliminate in-sample leakage!
    t1 = time.perf_counter()
    M_l6 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l6")
    M_l7 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l7")
    M_p3 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "p3")
    st3 = compute_stages_3(data["rb"], data["rw"])
    st2 = compute_stages_2(data["rb"], data["rw"])

    X14 = np.zeros((N, 14), dtype=np.float32)
    tr_idx = np.where(tr_mask)[0]
    fold_ids = np.zeros(len(tr_idx), dtype=np.int32)
    rng_f = np.random.default_rng(123)
    fold_ids[:] = rng_f.integers(0, 5, size=len(tr_idx))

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
        hdr_f = f"/tmp/nt_fold_{f}.hpp"
        so_f = f"/tmp/libnt_fold_{f}.so"
        export_ntuple_v24_header(hdr_f, W6, W7, W3)
        lib_f = compile_nt14_extractor(hdr_f, so_f)
        sub_n = len(f_va_idx)
        sub_out = np.zeros((sub_n, 14), dtype=np.float32)
        lib_f.extract_nt14_batch(
            sub_n,
            np.ascontiguousarray(boards_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            np.ascontiguousarray(ns_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            np.ascontiguousarray(tps_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            np.ascontiguousarray(rbs_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            np.ascontiguousarray(rws_c[f_va_idx]).ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sub_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        X14[f_va_idx] = sub_out

    # Fit final N-Tuple weights on full tr_mask for val_mask & C++ export
    W_l6 = np.zeros((3, L6_NUM), dtype=np.float32)
    W_l7 = np.zeros((2, L7_NUM), dtype=np.float32)
    W_p3 = np.zeros((3, P3_NUM), dtype=np.float32)
    for s in range(3):
        W_l6[s] = fit_ridge_weights(M_l6[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=25.0)
        W_p3[s] = fit_ridge_weights(M_p3[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=40.0)
    for s in range(2):
        W_l7[s] = fit_ridge_weights(M_l7[tr_mask & (st2 == s)], y[tr_mask & (st2 == s)], damp=35.0)
    export_ntuple_v24_header("engine/ntuple_lut.hpp", W_l6, W_l7, W_p3)
    lib_nt = compile_nt14_extractor("engine/ntuple_lut.hpp", "/tmp/libnt_final.so")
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
    print(f"5-Fold OOF N-Tuple extraction + final export done in {time.perf_counter()-t1:.1f}s")

    X = np.hstack([X140, X14])
    print(f"Full 154-feature C++ matrix ready: {X.shape}")

    # 3. Train 3-Head Board-Specialized Value GBDT
    def train_head(tr_sel, va_sel, weights_tr, num_rounds, num_leaves, lr=0.045, name="Head"):
        dtr = lgb.Dataset(X[tr_sel], label=y[tr_sel], weight=weights_tr)
        dva = lgb.Dataset(X[va_sel], label=y[va_sel], reference=dtr)
        bst = lgb.train(
            {
                "objective": "regression", "metric": "rmse",
                "learning_rate": lr, "num_leaves": num_leaves,
                "min_child_samples": 45, "subsample": 0.85, "subsample_freq": 1,
                "colsample_bytree": 0.78, "reg_alpha": 0.5, "reg_lambda": 4.0,
                "n_jobs": 2, "verbose": -1, "seed": 42,
            },
            dtr, num_boost_round=num_rounds, valid_sets=[dva],
            callbacks=[lgb.log_evaluation(150)],
        )
        p = bst.predict(X[va_sel])
        r2 = 1.0 - np.sum((y[va_sel] - p) ** 2) / np.sum((y[va_sel] - y[va_sel].mean()) ** 2)
        print(f"  [{name}] Val R2 = {r2:.4f} (N_va={va_sel.sum()})")
        return bst

    # Head 0: 9x9 specialist (train on n<=11 with 3x weight on n==9 & DAgger)
    tr_9 = tr_mask & (ns <= 11)
    va_9 = val_mask & (ns <= 9)
    w_9 = np.where(ns[tr_9] == 9, 2.5, 0.8) * np.where(is_dag[tr_9] == 1, 2.5, 1.0)
    bst_9 = train_head(tr_9, va_9, w_9, 450, 63, lr=0.045, name="Head-9x9")

    # Head 1: 11x11 & 13x13 specialist
    tr_m = tr_mask & (ns >= 9) & (ns <= 15)
    va_m = val_mask & (ns >= 11) & (ns <= 13)
    w_m = np.where((ns[tr_m] >= 11) & (ns[tr_m] <= 13), 2.5, 0.5) * np.where(is_dag[tr_m] == 1, 2.0, 1.0)
    bst_m = train_head(tr_m, va_m, w_m, 450, 63, lr=0.045, name="Head-11/13")

    # Head 2: 15x15 heavyweight specialist (600 x 95, 3.5x weight on 15x15 DAgger!)
    tr_15 = tr_mask & (ns >= 13)
    va_15 = val_mask & (ns >= 14)
    w_15 = np.where(ns[tr_15] == 15, 2.5, 0.7) * np.where(is_dag[tr_15] == 1, 3.5, 1.0)
    bst_15 = train_head(tr_15, va_15, w_15, 600, 95, lr=0.04, name="Head-15x15")

    pred_va = np.zeros(val_mask.sum(), dtype=np.float32)
    ns_va = ns[val_mask]
    m9 = ns_va <= 9
    mm = (ns_va > 9) & (ns_va <= 13)
    m15 = ns_va > 13
    pred_va[m9] = bst_9.predict(X[val_mask][m9])
    pred_va[mm] = bst_m.predict(X[val_mask][mm])
    pred_va[m15] = bst_15.predict(X[val_mask][m15])

    y_va = y[val_mask]
    r2_all = 1.0 - np.sum((y_va - pred_va) ** 2) / np.sum((y_va - y_va.mean()) ** 2)
    sign_acc = np.mean((pred_va > 0) == (y_va > 0))
    print(f"\n==> v26 TRI-HEAD VALUE GBDT (154 C++ OOF feats):")
    print(f"    Overall Val R2 = {r2_all:.4f} | SignAcc = {sign_acc*100:.2f}%")
    for sz in [9, 11, 13, 15]:
        msz = (ns_va == sz)
        if msz.sum() > 0:
            r2_s = 1.0 - np.sum((y_va[msz] - pred_va[msz]) ** 2) / np.sum((y_va[msz] - y_va[msz].mean()) ** 2)
            print(f"    n={sz:2d}: Val R2 = {r2_s:.4f} (N={msz.sum()})")
    dag_va = (is_dag[val_mask] == 1)
    if dag_va.sum() > 50:
        r2_d = 1.0 - np.sum((y_va[dag_va] - pred_va[dag_va]) ** 2) / np.sum((y_va[dag_va] - y_va[dag_va].mean()) ** 2)
        print(f"    DAgger Val R2 = {r2_d:.4f} (N={dag_va.sum()})")

    export_tri_gbdt_header(bst_9, bst_m, bst_15, "engine/gbdt_eval.hpp", 154)

    # 4. Retrain 38-feat PHASE_PLACE Policy (128x31) + 24-feat PHASE_REMOVE Policy (96x31)
    pol_cpp = r"""
#include <cstdint>
#include "engine/fast_features.hpp"
#include "engine/ntuple_lut.hpp"

extern "C" int extract_place38_one(
    int n, const int8_t* board, int to_play, int rb, int rw, int is_bonus, int last_place,
    const int16_t* force_acts, int n_force, int16_t* out_acts, float* out_feats38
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
        float* f = out_feats38 + cnt * 38;
        cge_feat::extract_cell_policy_feats(n, board, to_play, rb, rw, is_bonus, last_place, maps, i, f);
        cge_ntuple::compute_cell_ntuple_deltas(n, t, rb, rw, i, f + 34);
        ++cnt;
    }
    return cnt;
}

extern "C" int extract_remove24_one(
    int n, const int8_t* board, int to_play, int rb, int rw, int is_bonus, int last_place,
    int16_t* out_acts, float* out_feats24
) {
    float vf[cge_feat::NUM_VALUE_FEATS];
    cge_feat::CellMaps maps;
    cge_feat::extract_all(n, board, to_play, 2, rb, rw, is_bonus, vf, &maps);
    const int hw = n * n;
    int cnt = 0;
    for (int i = 0; i < hw; ++i) {
        if (board[i] != -to_play) continue;
        out_acts[cnt] = static_cast<int16_t>(i);
        cge_feat::extract_remove_policy_feats(n, board, to_play, rb, rw, is_bonus, last_place, maps, i, out_feats24 + cnt * 24);
        ++cnt;
    }
    return cnt;
}
"""
    Path("/tmp/pol26.cpp").write_text(pol_cpp)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libpol26.so", "/tmp/pol26.cpp"])
    lib_p = ctypes.CDLL("/tmp/libpol26.so")
    lib_p.extract_place38_one.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_float),
    ]
    lib_p.extract_place38_one.restype = ctypes.c_int
    lib_p.extract_remove24_one.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_float),
    ]
    lib_p.extract_remove24_one.restype = ctypes.c_int

    d0 = np.load(args.base)
    ta_list = [d0["top_actions"]]; tl_list = [d0["top_logits"]]; lp_list = [d0["last_place"]]
    for dp in args.dagger:
        dd = np.load(dp); ta_list.append(dd["top_actions"]); tl_list.append(dd["top_logits"]); lp_list.append(dd["last_place"])
    top_actions = np.concatenate(ta_list, axis=0)
    top_logits = np.concatenate(tl_list, axis=0)
    last_place_arr = np.concatenate(lp_list, axis=0)

    # PHASE_PLACE 38-feat
    p0_all = np.where(data["phase"] == 0)[0]
    p0_dag = p0_all[is_dag[p0_all] == 1]
    p0_base = p0_all[is_dag[p0_all] == 0]
    rng2 = np.random.default_rng(77)
    rng2.shuffle(p0_base); rng2.shuffle(p0_dag)
    idxs = np.concatenate([p0_base[:50000], p0_dag, p0_dag])
    rng2.shuffle(idxs)

    tp0 = time.perf_counter()
    acts_buf = (ctypes.c_int16 * 225)()
    feats_buf = (ctypes.c_float * (225 * 38))()
    force_buf = (ctypes.c_int16 * 5)()
    X_list, y_list, grp_list = [], [], []
    for i in idxs:
        sz = int(data["n"][i])
        b = np.ascontiguousarray(data["boards"][i, :sz, :sz].reshape(-1), dtype=np.int8)
        ta = top_actions[i]; tl = top_logits[i]
        for k in range(5): force_buf[k] = int(ta[k])
        cnt = lib_p.extract_place38_one(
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
        feats = np.frombuffer(feats_buf, dtype=np.float32, count=cnt * 38).reshape(cnt, 38).copy()
        if cnt > 28:
            pos_i = np.where(labels > 0)[0]; neg_i = np.where(labels == 0)[0]
            kn = rng2.choice(neg_i, size=min(len(neg_i), 28 - len(pos_i)), replace=False)
            keep = np.concatenate([pos_i, kn])
            feats = feats[keep]; labels = labels[keep]; cnt = len(keep)
        X_list.append(feats); y_list.append(labels); grp_list.append(cnt)

    ng = len(grp_list); nvg = min(4000, ng // 10); ntg = ng - nvg
    X_tr = np.vstack(X_list[:ntg]); y_tr = np.concatenate(y_list[:ntg]); g_tr = np.array(grp_list[:ntg])
    X_va = np.vstack(X_list[ntg:]); y_va = np.concatenate(y_list[ntg:]); g_va = np.array(grp_list[ntg:])
    print(f"\n=== Training 38-feat PHASE_PLACE Policy (128x31) in {time.perf_counter()-tp0:.1f}s ===")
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
    print(f"==> 38-feat PHASE_PLACE Val: Top-1={t1*100:.1f}% | Top-3={t3*100:.1f}% | Top-5={t5*100:.1f}%")
    export_policy_header_v26(bst_p, "engine/gbdt_policy.hpp", "cge_policy", 38)

    # PHASE_REMOVE 24-feat
    p2_all = np.where(data["phase"] == 2)[0]
    p2_dag = p2_all[is_dag[p2_all] == 1]
    p2_base = p2_all[is_dag[p2_all] == 0]
    idxs2 = np.concatenate([p2_base, p2_dag, p2_dag])
    rng2.shuffle(idxs2)
    feats24_buf = (ctypes.c_float * (225 * 24))()
    Xr_list, yr_list, gr_list = [], [], []
    for i in idxs2:
        sz = int(data["n"][i])
        b = np.ascontiguousarray(data["boards"][i, :sz, :sz].reshape(-1), dtype=np.int8)
        ta = top_actions[i]; tl = top_logits[i]
        cnt = lib_p.extract_remove24_one(
            sz, b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(data["to_play"][i]), int(data["rb"][i]), int(data["rw"][i]),
            int(data["is_bonus"][i]), int(last_place_arr[i]),
            acts_buf, feats24_buf,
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
        feats = np.frombuffer(feats24_buf, dtype=np.float32, count=cnt * 24).reshape(cnt, 24).copy()
        Xr_list.append(feats); yr_list.append(labels); gr_list.append(cnt)

    ngr = len(gr_list); nvgr = min(2000, ngr // 10); ntgr = ngr - nvgr
    Xr_tr = np.vstack(Xr_list[:ntgr]); yr_tr = np.concatenate(yr_list[:ntgr]); gr_tr = np.array(gr_list[:ntgr])
    Xr_va = np.vstack(Xr_list[ntgr:]); yr_va = np.concatenate(yr_list[ntgr:]); gr_va = np.array(gr_list[ntgr:])
    print(f"\n=== Training 24-feat PHASE_REMOVE Policy (96x31, groups={ngr}) ===")
    dtr_r = lgb.Dataset(Xr_tr, label=yr_tr, group=gr_tr)
    dva_r = lgb.Dataset(Xr_va, label=yr_va, group=gr_va, reference=dtr_r)
    bst_r = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 3, 5],
         "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 30,
         "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_r, num_boost_round=96, valid_sets=[dva_r], callbacks=[lgb.log_evaluation(48)],
    )
    t1r, t3r, t5r = eval_topk(bst_r.predict(Xr_va), yr_va, gr_va)
    print(f"==> 24-feat PHASE_REMOVE Val: Top-1={t1r*100:.1f}% | Top-3={t3r*100:.1f}% | Top-5={t5r*100:.1f}%")
    export_policy_header_v26(bst_r, "engine/gbdt_remove_policy.hpp", "cge_remove_policy", 24)


if __name__ == "__main__":
    main()
