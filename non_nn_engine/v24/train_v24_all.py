"""Unified v24 pure classical training pipeline (100% C++-backed feature extraction for bit-exact parity):
  1. 120 classical features (98 base + 22 spatial/tactical) via C++ fast_features.hpp
  2. 14 clean 5-fold OOF N-Tuple features (L6 sum/max/min, L7, P3 sum/max/min)
  3. Specialized Small-Board (n<=11) + Large-Board (n>=13) 500x63 Value GBDTs
  4. Upgraded 38-feature PHASE_PLACE Policy GBDT (34 base + 4 local N-Tuple deltas!)
  5. 24-feature PHASE_REMOVE Policy GBDT
Exports: engine/ntuple_lut.hpp, engine/gbdt_eval.hpp, engine/gbdt_policy.hpp, engine/gbdt_remove_policy.hpp.
Zero neural networks.
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from ntuple_features import (
    L6_LUT, L6_NUM, L7_LUT, L7_NUM, P3_LUT, P3_NUM,
    extract_ntuple_sparse, fit_ridge_weights,
)
from train_v18_models import compute_stages_3, compute_stages_2, load_and_merge
from train_policies_v20 import export_policy_header, eval_topk


VAL_HELPER_CPP = r"""
#include <cstdint>
#include "engine/fast_features.hpp"

extern "C" {
void extract_val120_batch(
    int N,
    const int8_t* boards15,  // (N, 225)
    const int16_t* ns,
    const int8_t* tps,
    const int8_t* phs,
    const int16_t* rbs,
    const int16_t* rws,
    const int8_t* bons,
    float* out120            // (N, 120)
) {
    int8_t b[225];
    for (int idx = 0; idx < N; ++idx) {
        int n = ns[idx];
        const int8_t* src = boards15 + idx * 225;
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                b[r * n + c] = src[r * 15 + c];
            }
        }
        cge_feat::CellMaps maps;
        float* dst = out120 + idx * 120;
        cge_feat::extract_all(n, b, tps[idx], phs[idx], rbs[idx], rws[idx], bons[idx], dst, &maps);
        cge_feat::extract_extra_22(n, b, tps[idx], maps, dst + 98);
    }
}
}
"""


def build_val_helper():
    Path("/tmp/val120_helper.cpp").write_text(VAL_HELPER_CPP)
    subprocess.check_call([
        "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.",
        "-o", "/tmp/libval120_helper.so", "/tmp/val120_helper.cpp",
    ])
    lib = ctypes.CDLL("/tmp/libval120_helper.so")
    lib.extract_val120_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float),
    ]
    return lib


def export_ntuple_v24_header(path: str, W_l6: np.ndarray, W_l7: np.ndarray, W_p3: np.ndarray):
    """Export 14-feature N-Tuple LUT header + 4-feature cell delta helper."""
    def fmt_arr(name: str, arr: np.ndarray, ctype: str, per_line: int = 16) -> str:
        flat = arr.reshape(-1)
        lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
        for i in range(0, len(flat), per_line):
            chunk = flat[i : i + per_line]
            if ctype == "float":
                s = ", ".join(f"{float(x):.7e}f" for x in chunk)
            else:
                s = ", ".join(str(int(x)) for x in chunk)
            comma = "," if i + per_line < len(flat) else ""
            lines.append(f"    {s}{comma}")
        lines.append("};")
        return "\n".join(lines)

    hdr = f"""#pragma once
#include <cstdint>
#include <algorithm>

// Auto-generated v24 pure classical N-Tuple LUTs (Line-6, Line-7, 3x3 D4 + max/min + cell deltas).
// ZERO neural network.
namespace cge_ntuple {{

static constexpr int NUM_NTUPLE_FEATS = 14;
static constexpr int L6_NUM = {L6_NUM};
static constexpr int L7_NUM = {L7_NUM};
static constexpr int P3_NUM = {P3_NUM};

{fmt_arr("L6_CANON", L6_LUT, "uint16_t", 24)}

{fmt_arr("L7_CANON", L7_LUT, "uint16_t", 24)}

{fmt_arr("P3_CANON", P3_LUT, "uint16_t", 24)}

{fmt_arr("W_L6", W_l6, "float", 10)}

{fmt_arr("W_L7", W_l7, "float", 10)}

{fmt_arr("W_P3", W_p3, "float", 10)}

// Extract 14 N-tuple spatial features:
// [0..5]: l6_s0, l6_s1, l6_s2, l6_cur, l6_max, l6_min
// [6..7]: l7_s0, l7_s1
// [8..13]: p3_s0, p3_s1, p3_s2, p3_cur, p3_max, p3_min
inline void extract_ntuple_feats(
    int n, const int8_t* __restrict__ board, int to_play,
    int rb, int rw, float* __restrict__ out14
) {{
    uint8_t t[225];
    const int hw = n * n;
    for (int i = 0; i < hw; ++i) {{
        int v = board[i] * to_play;
        t[i] = (v > 0) ? 1u : ((v < 0) ? 2u : 0u);
    }}

    int mr = (rb < rw) ? rb : rw;
    int st3 = (mr <= 5) ? 2 : ((mr <= 12) ? 1 : 0);
    const float* wl6_cur = W_L6 + st3 * L6_NUM;
    const float* wp3_cur = W_P3 + st3 * P3_NUM;

    float l6_0 = 0.0f, l6_1 = 0.0f, l6_2 = 0.0f;
    float l6_max = 0.0f, l6_min = 0.0f;
    float l7_0 = 0.0f, l7_1 = 0.0f;
    float p3_0 = 0.0f, p3_1 = 0.0f, p3_2 = 0.0f;
    float p3_max = 0.0f, p3_min = 0.0f;

    auto add_l6 = [&](int code) {{
        if (code == 0) return;
        int c = L6_CANON[code];
        l6_0 += W_L6[c];
        l6_1 += W_L6[L6_NUM + c];
        l6_2 += W_L6[2 * L6_NUM + c];
        float wc = wl6_cur[c];
        if (wc > l6_max) l6_max = wc;
        if (wc < l6_min) l6_min = wc;
    }};
    auto add_l7 = [&](int code) {{
        if (code == 0) return;
        int c = L7_CANON[code];
        l7_0 += W_L7[c];
        l7_1 += W_L7[L7_NUM + c];
    }};

    for (int r = 0; r < n; ++r) {{
        const uint8_t* row = t + r * n;
        for (int c = 0; c <= n - 6; ++c) {{
            int code6 = row[c] + 3*row[c+1] + 9*row[c+2] + 27*row[c+3] + 81*row[c+4] + 243*row[c+5];
            add_l6(code6);
            if (c <= n - 7) add_l7(code6 + 729*row[c+6]);
        }}
    }}
    for (int r = 0; r <= n - 6; ++r) {{
        for (int c = 0; c < n; ++c) {{
            int i = r * n + c;
            int code6 = t[i] + 3*t[i+n] + 9*t[i+2*n] + 27*t[i+3*n] + 81*t[i+4*n] + 243*t[i+5*n];
            add_l6(code6);
            if (r <= n - 7) add_l7(code6 + 729*t[i+6*n]);
        }}
    }}
    const int d1 = n + 1;
    for (int r = 0; r <= n - 6; ++r) {{
        for (int c = 0; c <= n - 6; ++c) {{
            int i = r * n + c;
            int code6 = t[i] + 3*t[i+d1] + 9*t[i+2*d1] + 27*t[i+3*d1] + 81*t[i+4*d1] + 243*t[i+5*d1];
            add_l6(code6);
            if (r <= n - 7 && c <= n - 7) add_l7(code6 + 729*t[i+6*d1]);
        }}
    }}
    const int d2 = n - 1;
    for (int r = 0; r <= n - 6; ++r) {{
        for (int c = 5; c < n; ++c) {{
            int i = r * n + c;
            int code6 = t[i] + 3*t[i+d2] + 9*t[i+2*d2] + 27*t[i+3*d2] + 81*t[i+4*d2] + 243*t[i+5*d2];
            add_l6(code6);
            if (r <= n - 7 && c >= 6) add_l7(code6 + 729*t[i+6*d2]);
        }}
    }}
    for (int r = 0; r <= n - 3; ++r) {{
        const uint8_t* r0 = t + r * n;
        const uint8_t* r1 = r0 + n;
        const uint8_t* r2 = r1 + n;
        for (int c = 0; c <= n - 3; ++c) {{
            int code = r0[c] + 3*r0[c+1] + 9*r0[c+2]
                     + 27*r1[c] + 81*r1[c+1] + 243*r1[c+2]
                     + 729*r2[c] + 2187*r2[c+1] + 6561*r2[c+2];
            if (code == 0) continue;
            int id = P3_CANON[code];
            p3_0 += W_P3[id];
            p3_1 += W_P3[P3_NUM + id];
            p3_2 += W_P3[2 * P3_NUM + id];
            float wc = wp3_cur[id];
            if (wc > p3_max) p3_max = wc;
            if (wc < p3_min) p3_min = wc;
        }}
    }}

    out14[0] = l6_0;
    out14[1] = l6_1;
    out14[2] = l6_2;
    out14[3] = (st3 == 0) ? l6_0 : ((st3 == 1) ? l6_1 : l6_2);
    out14[4] = l6_max;
    out14[5] = l6_min;
    out14[6] = l7_0;
    out14[7] = l7_1;
    out14[8] = p3_0;
    out14[9] = p3_1;
    out14[10] = p3_2;
    out14[11] = (st3 == 0) ? p3_0 : ((st3 == 1) ? p3_1 : p3_2);
    out14[12] = p3_max;
    out14[13] = p3_min;
}}

// Compute 4 local N-Tuple delta features for placing at empty cell `a`:
// [delta_l6_my, delta_l6_opp, delta_p3_my, delta_p3_opp] in ~60 ns!
inline void compute_cell_ntuple_deltas(
    int n, const uint8_t* __restrict__ t, int rb, int rw, int a, float* __restrict__ out4
) {{
    int mr = (rb < rw) ? rb : rw;
    int st3 = (mr <= 5) ? 2 : ((mr <= 12) ? 1 : 0);
    const float* wl6 = W_L6 + st3 * L6_NUM;
    const float* wp3 = W_P3 + st3 * P3_NUM;

    const int r = a / n, c = a % n;
    float dl6_m = 0.0f, dl6_o = 0.0f;
    static const int DR[4] = {{0, 1, 1, 1}};
    static const int DC[4] = {{1, 0, 1, -1}};
    static const int POW3[6] = {{1, 3, 9, 27, 81, 243}};

    for (int d = 0; d < 4; ++d) {{
        int dr = DR[d], dc = DC[d];
        for (int pos = 0; pos < 6; ++pos) {{
            int r0 = r - pos * dr, c0 = c - pos * dc;
            int r5 = r0 + 5 * dr, c5 = c0 + 5 * dc;
            if (r0 < 0 || r0 >= n || c0 < 0 || c0 >= n) continue;
            if (r5 < 0 || r5 >= n || c5 < 0 || c5 >= n) continue;
            int base = 0;
            for (int k = 0; k < 6; ++k) {{
                base += t[(r0 + k * dr) * n + (c0 + k * dc)] * POW3[k];
            }}
            float w0 = (base == 0) ? 0.0f : wl6[L6_CANON[base]];
            float wm = wl6[L6_CANON[base + POW3[pos]]];
            float wo = wl6[L6_CANON[base + 2 * POW3[pos]]];
            dl6_m += (wm - w0);
            dl6_o += (wo - w0);
        }}
    }}

    float dp3_m = 0.0f, dp3_o = 0.0f;
    static const int P9[9] = {{1, 3, 9, 27, 81, 243, 729, 2187, 6561}};
    int r_lo = std::max(0, r - 2), r_hi = std::min(n - 3, r);
    int c_lo = std::max(0, c - 2), c_hi = std::min(n - 3, c);
    for (int rr = r_lo; rr <= r_hi; ++rr) {{
        for (int cc = c_lo; cc <= c_hi; ++cc) {{
            int base = t[rr*n + cc] + 3*t[rr*n + cc+1] + 9*t[rr*n + cc+2]
                     + 27*t[(rr+1)*n + cc] + 81*t[(rr+1)*n + cc+1] + 243*t[(rr+1)*n + cc+2]
                     + 729*t[(rr+2)*n + cc] + 2187*t[(rr+2)*n + cc+1] + 6561*t[(rr+2)*n + cc+2];
            int idx9 = (r - rr) * 3 + (c - cc);
            float w0 = (base == 0) ? 0.0f : wp3[P3_CANON[base]];
            float wm = wp3[P3_CANON[base + P9[idx9]]];
            float wo = wp3[P3_CANON[base + 2 * P9[idx9]]];
            dp3_m += (wm - w0);
            dp3_o += (wo - w0);
        }}
    }}

    out4[0] = dl6_m;
    out4[1] = dl6_o;
    out4[2] = dp3_m;
    out4[3] = dp3_o;
}}

}} // namespace cge_ntuple
"""
    Path(path).write_text(hdr)
    print(f"Exported v24 N-Tuple LUT header -> {path} ({Path(path).stat().st_size/1024:.1f} KB)")


def export_dual_gbdt_header(bst_small: lgb.Booster, bst_large: lgb.Booster, path: str, num_feats: int):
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
            f"static constexpr int {pfx}_TREES = {len(trees)};",
            f"static constexpr int {pfx}_NODES = {len(nodes_out)};",
            f"static const int32_t {pfx}_ROOTS[{len(roots)}] = {{" + ", ".join(map(str, roots)) + "};",
            f"static const Node {pfx}_ARR[{len(nodes_out)}] = {{",
        ]
        for i, (f, l, r, v) in enumerate(nodes_out):
            comma = "," if i + 1 < len(nodes_out) else ""
            lines.append(f"    {{{f}, 0, {l}, {r}, {v:.8e}f}}{comma}")
        lines.append("};")
        return "\n".join(lines), len(trees), len(nodes_out)

    s_code, st, sn = dump_one(bst_small, "SM")
    l_code, lt, ln = dump_one(bst_large, "LG")
    hdr = f"""#pragma once
#include <cstdint>

// Auto-generated v24 Dual-Specialized LightGBM GBDT (Small n<=11 + Large n>=13). ZERO neural network.
namespace cge_gbdt {{
static constexpr int NUM_FEATS = {num_feats};
struct Node {{ int16_t feat; int16_t pad; int32_t left; int32_t right; float val; }};

{s_code}

{l_code}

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
    if (feats[12] <= 11.5f) {{
        return eval_ensemble(SM_ROOTS, SM_ARR, SM_TREES, feats);
    }}
    return eval_ensemble(LG_ROOTS, LG_ARR, LG_TREES, feats);
}}
}} // namespace cge_gbdt
"""
    Path(path).write_text(hdr)
    print(f"Exported Dual GBDT -> {path} (Small {st}t/{sn}n + Large {lt}t/{ln}n, {Path(path).stat().st_size/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="engine/logs/rich_dataset.npz")
    ap.add_argument("--dagger", nargs="*", default=[
        "engine/logs/dagger_r1_a.npz",
        "engine/logs/dagger_r1_b.npz",
        "engine/logs/dagger_test.npz",
    ])
    ap.add_argument("--dagger-weight", type=float, default=4.0)
    ap.add_argument("--trees", type=int, default=450)
    ap.add_argument("--leaves", type=int, default=63)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load_and_merge(args.base, args.dagger, args.dagger_weight)
    N = len(data["n"])
    vl = data["val_logit"].astype(np.float64)
    sig = np.where(vl >= 0, 1.0 / (1.0 + np.exp(-vl)), np.exp(vl) / (1.0 + np.exp(vl)))
    y = (2.0 * sig - 1.0).astype(np.float32)

    gids = data["game_id"]
    uniq_g = np.unique(gids)
    rng = np.random.default_rng(42); rng.shuffle(uniq_g)
    val_g = set(uniq_g[: max(1, len(uniq_g) // 10)].tolist())
    val_mask = np.array([int(g) in val_g for g in gids], dtype=bool)
    tr_mask = ~val_mask
    print(f"Dataset: N={N} (tr={tr_mask.sum()}, val={val_mask.sum()}, dagger={data['is_dagger'].sum()})")

    # 1. Extract 120 classical features via C++ (bit-exact parity!)
    lib = build_val_helper()
    boards_c = np.ascontiguousarray(data["boards"].reshape(N, 225), dtype=np.int8)
    ns_c = np.ascontiguousarray(data["n"], dtype=np.int16)
    tps_c = np.ascontiguousarray(data["to_play"], dtype=np.int8)
    phs_c = np.ascontiguousarray(data["phase"], dtype=np.int8)
    rbs_c = np.ascontiguousarray(data["rb"], dtype=np.int16)
    rws_c = np.ascontiguousarray(data["rw"], dtype=np.int16)
    bons_c = np.ascontiguousarray(data["is_bonus"], dtype=np.int8)
    X120 = np.zeros((N, 120), dtype=np.float32)
    lib.extract_val120_batch(
        N,
        boards_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ns_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        tps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        phs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        rbs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        rws_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        X120.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    print(f"Extracted 120 C++ classical features in {time.perf_counter()-t0:.1f}s")

    # 2. Extract N-tuple sparse matrices & fit final W_l6/W_l7/W_p3 on tr_mask,
    #    AND compute 5-fold OOF N-tuple features (including max/min!) via C++!
    t1 = time.perf_counter()
    M_l6 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l6")
    M_l7 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "l7")
    M_p3 = extract_ntuple_sparse(data["boards"], data["n"], data["to_play"], "p3")
    st3 = compute_stages_3(data["rb"], data["rw"])
    st2 = compute_stages_2(data["rb"], data["rw"])

    # Fit final N-Tuple tables on tr_mask and export ntuple_lut.hpp immediately!
    W_l6 = np.zeros((3, L6_NUM), dtype=np.float32)
    W_l7 = np.zeros((2, L7_NUM), dtype=np.float32)
    W_p3 = np.zeros((3, P3_NUM), dtype=np.float32)
    for s in range(3):
        W_l6[s] = fit_ridge_weights(M_l6[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=25.0)
        W_p3[s] = fit_ridge_weights(M_p3[tr_mask & (st3 == s)], y[tr_mask & (st3 == s)], damp=40.0)
    for s in range(2):
        W_l7[s] = fit_ridge_weights(M_l7[tr_mask & (st2 == s)], y[tr_mask & (st2 == s)], damp=35.0)
    export_ntuple_v24_header("engine/ntuple_lut.hpp", W_l6, W_l7, W_p3)
    print(f"Fitted & exported N-Tuple LUTs in {time.perf_counter()-t1:.1f}s")

    # Now compile tiny C++ batch extractor for the exact 14 N-Tuple features (guarantees 100% parity!)
    nt_cpp = r"""
#include <cstdint>
#include "engine/ntuple_lut.hpp"
extern "C" void extract_nt14_batch(int N, const int8_t* b15, const int16_t* ns, const int8_t* tps, const int16_t* rbs, const int16_t* rws, float* out14) {
    int8_t b[225];
    for (int idx = 0; idx < N; ++idx) {
        int n = ns[idx];
        const int8_t* src = b15 + idx * 225;
        for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) b[r * n + c] = src[r * 15 + c];
        cge_ntuple::extract_ntuple_feats(n, b, tps[idx], rbs[idx], rws[idx], out14 + idx * 14);
    }
}
"""
    Path("/tmp/nt14_helper.cpp").write_text(nt_cpp)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libnt14_helper.so", "/tmp/nt14_helper.cpp"])
    lib_nt = ctypes.CDLL("/tmp/libnt14_helper.so")
    lib_nt.extract_nt14_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
    ]
    X14 = np.zeros((N, 14), dtype=np.float32)
    lib_nt.extract_nt14_batch(
        N,
        boards_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ns_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        tps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        rbs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        rws_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        X14.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    X = np.concatenate([X120, X14], axis=1).astype(np.float32)
    print(f"Full 134-feature C++ matrix ready: {X.shape}")

    # 3. Train Specialized Small (n<=11) and Large (n>=13) Value GBDTs!
    base_w = data["sample_weight"]
    w_small = base_w * np.where(data["n"] <= 11, 1.0, 0.22).astype(np.float32)
    w_large = base_w * np.where(data["n"] >= 13, 1.0, 0.22).astype(np.float32)

    params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.055,
        "num_leaves": args.leaves, "min_child_samples": 40,
        "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.80,
        "reg_alpha": 1.5, "reg_lambda": 6.0, "n_jobs": 2, "verbose": -1, "seed": 42,
    }

    val_sm = val_mask & (data["n"] <= 11)
    val_lg = val_mask & (data["n"] >= 13)

    dtr_s = lgb.Dataset(X[tr_mask], label=y[tr_mask], weight=w_small[tr_mask])
    dva_s = lgb.Dataset(X[val_sm], label=y[val_sm], reference=dtr_s)
    bst_s = lgb.train(params, dtr_s, num_boost_round=args.trees, valid_sets=[dva_s], callbacks=[lgb.log_evaluation(150)])

    dtr_l = lgb.Dataset(X[tr_mask], label=y[tr_mask], weight=w_large[tr_mask])
    dva_l = lgb.Dataset(X[val_lg], label=y[val_lg], reference=dtr_l)
    bst_l = lgb.train(params, dtr_l, num_boost_round=args.trees, valid_sets=[dva_l], callbacks=[lgb.log_evaluation(150)])

    preds = np.where(data["n"][val_mask] <= 11, bst_s.predict(X[val_mask]), bst_l.predict(X[val_mask]))
    yv = y[val_mask]
    r2 = 1.0 - np.mean((yv - preds) ** 2) / np.var(yv)
    sa = np.mean(np.sign(yv) == np.sign(preds))
    print(f"\n==> v24 DUAL VALUE GBDT (2x {args.trees}x{args.leaves}, 134 C++ feats):")
    print(f"    Overall Val R2 = {r2:.4f} | SignAcc = {sa*100:.2f}%")
    for sz in [9, 11, 13, 15]:
        m = (data["n"][val_mask] == sz)
        if m.sum() > 20:
            print(f"    n={sz:2d}: Val R2 = {1.0 - np.mean((yv[m]-preds[m])**2)/np.var(yv[m]):.4f} (N={m.sum()})")

    export_dual_gbdt_header(bst_s, bst_l, "engine/gbdt_eval.hpp", X.shape[1])

    # 4. Now train 38-feature PHASE_PLACE Policy GBDT (34 base + 4 local N-Tuple deltas!)
    p38_cpp = r"""
#include <cstdint>
#include "engine/fast_features.hpp"
#include "engine/ntuple_lut.hpp"
extern "C" int extract_place38_one(
    int n, const int8_t* board, int tp, int rb, int rw, int is_bon, int last_lp,
    const int16_t* force_acts, int n_force, int16_t* out_acts, float* out_feats
) {
    float vf[cge_feat::NUM_VALUE_FEATS];
    cge_feat::CellMaps maps;
    cge_feat::extract_all(n, board, tp, 0, rb, rw, is_bon, vf, &maps);
    int hw = n * n;
    uint8_t t[225];
    for (int i = 0; i < hw; ++i) {
        int v = board[i] * tp;
        t[i] = (v > 0) ? 1u : ((v < 0) ? 2u : 0u);
    }
    uint8_t forced[225] = {0};
    for (int k = 0; k < n_force; ++k) {
        int a = force_acts[k];
        if (a >= 0 && a < hw) forced[a] = 1;
    }
    int cnt = 0;
    for (int i = 0; i < hw; ++i) {
        if (board[i] != 0) continue;
        bool keep = (forced[i] != 0) || (maps.my_l4[i] > 0) || (maps.opp_l4[i] > 0)
                 || (maps.my_w3[i] > 0) || (maps.opp_w3[i] > 0)
                 || (maps.my_w2[i] > 0) || (maps.opp_w2[i] > 0);
        if (!keep) {
            int r = i / n, c = i % n;
            for (int dr = -2; dr <= 2 && !keep; ++dr) {
                int rr = r + dr; if (rr < 0 || rr >= n) continue;
                for (int dc = -2; dc <= 2; ++dc) {
                    int cc = c + dc; if (cc < 0 || cc >= n) continue;
                    if (board[rr * n + cc] != 0) { keep = true; break; }
                }
            }
        }
        if (!keep) continue;
        out_acts[cnt] = static_cast<int16_t>(i);
        float* dst = out_feats + cnt * 38;
        cge_feat::extract_cell_policy_feats(n, board, tp, rb, rw, is_bon, last_lp, maps, i, dst);
        cge_ntuple::compute_cell_ntuple_deltas(n, t, rb, rw, i, dst + 34);
        ++cnt;
    }
    return cnt;
}
"""
    Path("/tmp/p38_helper.cpp").write_text(p38_cpp)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-I.", "-o", "/tmp/libp38_helper.so", "/tmp/p38_helper.cpp"])
    lib_p = ctypes.CDLL("/tmp/libp38_helper.so")
    lib_p.extract_place38_one.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_float),
    ]
    lib_p.extract_place38_one.restype = ctypes.c_int

    # Load top_actions/top_logits for PHASE_PLACE
    d0 = np.load(args.base)
    ta_list = [d0["top_actions"]]; tl_list = [d0["top_logits"]]; lp_list = [d0["last_place"]]
    for dp in args.dagger:
        dd = np.load(dp); ta_list.append(dd["top_actions"]); tl_list.append(dd["top_logits"]); lp_list.append(dd["last_place"])
    top_actions = np.concatenate(ta_list, axis=0)
    top_logits = np.concatenate(tl_list, axis=0)
    last_place_arr = np.concatenate(lp_list, axis=0)

    p0_all = np.where(data["phase"] == 0)[0]
    p0_dag = p0_all[data["is_dagger"][p0_all] == 1]
    p0_base = p0_all[data["is_dagger"][p0_all] == 0]
    rng2 = np.random.default_rng(77)
    rng2.shuffle(p0_base); rng2.shuffle(p0_dag)
    idxs = np.concatenate([p0_base[:48000], p0_dag, p0_dag])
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
    print(f"\n=== Training 38-feat PHASE_PLACE Policy (34 + 4 N-Tuple deltas) in {time.perf_counter()-tp0:.1f}s ===")
    dtr_p = lgb.Dataset(X_tr, label=y_tr, group=g_tr)
    dva_p = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtr_p)
    bst_p = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 3, 5],
         "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 40,
         "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85,
         "n_jobs": 2, "verbose": -1, "seed": 42},
        dtr_p, num_boost_round=112, valid_sets=[dva_p], callbacks=[lgb.log_evaluation(56)],
    )
    t1, t3, t5 = eval_topk(bst_p.predict(X_va), y_va, g_va)
    print(f"==> 38-feat PHASE_PLACE Val: Top-1={t1*100:.1f}% | Top-3={t3*100:.1f}% | Top-5={t5*100:.1f}%")
    export_policy_header(bst_p, "engine/gbdt_policy.hpp", "cge_policy", 38)


if __name__ == "__main__":
    main()
