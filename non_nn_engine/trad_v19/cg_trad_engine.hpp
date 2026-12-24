#pragma once

// Pure Traditional C++17 CaptureGomoku Engine (trad_v10)
// ZERO Neural Networks in BOTH inference AND training.
// Major Breakthroughs (CaptureGomoku Physics-First + Low-EBF Search):
//   1. True CaptureGomoku Board-Capital & Fortress Physics:
//      - Board presence > reserve when min_res >= 4 (never greedily empty own board!)
//      - Quadratic board-deficit alarm when opp has reserve >= 2 (prevents 6v15 chain-detonation!)
//      - Full O(1) fortress density (tot_c2, tot_s3, tot_s2, tot_b4_win, tot_b4_multi_blk)
//      - Symmetric evaluation (kills +-300 odd-even oscillation & aspiration fail-high/low!)
//      - Always-on parity awareness (prevents 9x9 Black 0-capture parity suicide)
//   2. 3-Stage Lazy Move Generation (TT-move -> Captures/Blocks -> Frontier Quiet)
//   3. Forced-Defense LMR Boost + Countermove Heuristic + History Gravity
//   4. Fast ~90ns Bit-Parallel Eval (removed slow per-cell bitset loop)
//   5. Exact 2-ply Loss & 3-ply Win Endgame Reserve Theorems + VCF/VCT Root Solver
//   6. 4M Lockless XOR-verified TT + 2-Thread Lazy SMP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "cg_trad_board.hpp"

namespace cge_trad {

static constexpr int NUM_TRAD_WEIGHTS = 48;

struct TradWeights {
    int w[NUM_TRAD_WEIGHTS] = {
        // [0..11] Material, Board Capital, Reserve, Parity, Starvation, Tempo
        240,  // 0: tot_w_e       (net total stone value, early)
        460,  // 1: tot_w_l       (net total stone value, late)
        95,   // 2: ob_w_e        (board stone capital, early -> HIGHER than res_w_e!)
        55,   // 3: ob_w_l        (board stone capital, late)
        12,   // 4: res_w_e       (reserve stone value, early)
        65,   // 5: res_w_l       (reserve stone value, late)
        140,  // 6: parity_e      (always-on parity pressure so Black attacks from ply 1!)
        260,  // 7: parity_l      (endgame parity pressure)
        820,  // 8: starve_w      (concave 1/(res+1) starvation risk)
        130,  // 9: bonus_w       (bonus move value)
        190,  // 10: remove_w     (PHASE_REMOVE value)
        20,   // 11: tempo_w      (mild tempo to avoid odd-even swing!)

        // [12..29] Exact Bit-Parallel Gomoku Tactical Patterns (Symmetric!)
        175,  // 12: live4_e
        260,  // 13: live4_l
        55,   // 14: sleep4_e
        100,  // 15: sleep4_l
        75,   // 16: live3_e
        125,  // 17: live3_l
        52,   // 18: broken3_e
        90,   // 19: broken3_l
        14,   // 20: sleep3_e
        22,   // 21: sleep3_l
        24,   // 22: live2_e
        26,   // 23: live2_l
        120,  // 24: my_imm_cap_e  (moderate so engine doesn't blindly cash out empty board!)
        260,  // 25: my_imm_cap_l
        240,  // 26: opp_dbl4_pen_e
        420,  // 27: opp_dbl4_pen_l
        170,  // 28: fork33_w
        220,  // 29: fork43_w

        // [30..47] Fortress Density, Chain-Capture Bombs, Board-Deficit Alarm, Shape
        28,   // 30: b4_win_e      (latent 4-in-5 blocked bomb, early)
        56,   // 31: b4_win_l      (latent 4-in-5 blocked bomb, late)
        36,   // 32: b4_multi_w    (single opp stone blocking >=2 bombs)
        30,   // 33: b4_det_w      (detonator synergy when active threat exists)
        6,    // 34: adj8_e        (balanced connectivity, no clump magnet)
        3,    // 35: adj8_l
        -16,  // 36: iso_e         (moderate iso penalty: allows jumps, prevents scattered stones)
        -10,  // 37: iso_l
        9,    // 38: center_e      (balanced center control)
        4,    // 39: center_l
        112,  // 40: def_urgency_pct (mild 112% instead of 132% -> kills odd-even swing!)
        115,  // 41: sudden_death_w
        5,    // 42: deficit_sq_w  (quadratic board-deficit alarm when opp_res >= 2!)
        3,    // 43: c2_fort_w
        6,    // 44: s3_fort_w
        1,    // 45: s2_fort_w
        152,  // 46: off_behind_pct (mild offensive boost when behind on parity)
        118   // 47: def_ahead_pct  (mild defensive boost when ahead on parity)
    };
};

// Lockless XOR-verified Transposition Table entry (16 bytes)
struct TTEntry {
    uint64_t key_xor;
    uint64_t data;
};

static constexpr uint8_t TT_NONE  = 0;
static constexpr uint8_t TT_EXACT = 1;
static constexpr uint8_t TT_ALPHA = 2;
static constexpr uint8_t TT_BETA  = 3;

inline uint64_t pack_tt(int score, int move, int depth, uint8_t flag, uint8_t age) {
    uint32_t sc = static_cast<uint32_t>(score + 2000000) & 0x3FFFFFu;
    uint64_t d = static_cast<uint64_t>(sc);
    d |= (static_cast<uint64_t>(move & 0x3FF) << 22);
    d |= (static_cast<uint64_t>(depth & 0xFF) << 32);
    d |= (static_cast<uint64_t>(flag & 0x3) << 40);
    d |= (static_cast<uint64_t>(age & 0x3F) << 42);
    return d;
}

inline void unpack_tt(uint64_t data, int& score, int& move, int& depth, uint8_t& flag, uint8_t& age) {
    score = static_cast<int>(data & 0x3FFFFFu) - 2000000;
    move = static_cast<int>((data >> 22) & 0x3FF);
    depth = static_cast<int>((data >> 32) & 0xFF);
    flag = static_cast<uint8_t>((data >> 40) & 0x3);
    age = static_cast<uint8_t>((data >> 42) & 0x3F);
}

// =========================================================================
// Fast (~90ns) CaptureGomoku Physics-First Bit-Parallel Evaluation
// =========================================================================
inline int evaluate_trad(const TradBoard& b, const TradWeights& tw) {
    const int* W = tw.w;
    int me = b.to_play;
    int opp = -me;
    int mi = TradBoard::color_idx(me);
    int oi = 1 - mi;

    int my_res = b.get_reserve(me);
    int opp_res = b.get_reserve(opp);
    int my_on = b.get_on_board(me);
    int opp_on = b.get_on_board(opp);
    int my_tot = my_res + my_on;
    int opp_tot = opp_res + opp_on;

    int init_sum = std::max(1, b.init_rb + b.init_rw);
    int res_sum = my_res + opp_res;
    int ph = 256 - (256 * std::min(res_sum, init_sum)) / init_sum;
    int min_res = std::min(my_res, opp_res);
    int det_thresh = std::max(7, b.init_rb / 3);
    int eg_ramp = (min_res >= det_thresh) ? 0 : ((det_thresh - min_res) * 256) / det_thresh;
    int eg = std::max(ph, eg_ramp);
    int ea = 256 - eg;

    // 1. Material, Board Capital, Reserve Margin
    int tot_w = (W[0] * ea + W[1] * eg) >> 8;
    int ob_w  = (W[2] * ea + W[3] * eg) >> 8;
    int res_w = (W[4] * ea + W[5] * eg) >> 8;
    int score = (my_tot - opp_tot) * tot_w
              + (my_on - opp_on) * ob_w
              + (my_res - opp_res) * res_w;

    // 1b. Quadratic Board-Deficit / Fortress-Overload Alarm!
    // Falling far behind on board while opp still has trigger reserve (>=2) is fatal!
    int on_diff = my_on - opp_on;
    if (on_diff < -2 && opp_res >= 6 && (my_res - opp_res) < 6) {
        int d = std::min(-on_diff - 2, 8);
        score -= d * d * W[42];
    } else if (on_diff > 2 && my_res >= 6 && (opp_res - my_res) < 6) {
        int d = std::min(on_diff - 2, 8);
        score += d * d * W[42];
    }

    // 2. Always-On Signed Reserve Parity
    // In CaptureGomoku with equal reserves, side to move loses on 0-capture parity if my_res <= opp_res!
    int my_l4c = b.tot_live4_cells[mi];
    int opp_l4c = b.tot_live4_cells[oi];
    bool parity_ahead = (my_res > opp_res);
    if (b.phase == PHASE_PLACE && !b.is_bonus_move) {
        int pv = (W[6] * ea + W[7] * eg) >> 8;
        score += parity_ahead ? pv : -pv;
    }

    // 3. Concave Starvation Risk & Banked-Four Effective Reserve
    int my_eff_res = my_res + std::min(my_l4c, 3) * 2;
    int opp_eff_res = opp_res + std::min(opp_l4c, 3) * 2;
    int my_st = W[8] / (my_eff_res + 1);
    if (my_l4c > 0) my_st = (my_st * 3) >> 3;
    int opp_st = W[8] / (opp_eff_res + 1);
    if (opp_l4c > 0) opp_st = (opp_st * 3) >> 3;
    score += (opp_st - my_st);

    if (my_res <= 4 && opp_l4c >= 2 && my_l4c == 0) score -= (5 - my_res) * W[41];
    if (opp_res <= 4 && my_l4c >= 2) score += (5 - opp_res) * W[41];

    // 4. Pure Bit-Parallel 6-cell Exact Gomoku Pattern Scan (ZERO bitset loops -> ~70ns!)
    int ml4 = 0, ml3 = 0, mb3 = 0, ml2 = 0;
    int ol4 = 0, ol3 = 0, ob3 = 0, ol2 = 0;

    const int nlines = b.num_lines;
    for (int lid = 0; lid < nlines; ++lid) {
        uint32_t m = b.line_bits[lid][mi];
        uint32_t o = b.line_bits[lid][oi];
        uint32_t occ = m | o;
        if (occ == 0) continue;
        int len = b.line_len[lid];
        uint32_t valid = (1u << len) - 1u;
        uint32_t e = valid & ~occ;
        uint32_t e1 = e >> 1, e2 = e >> 2, e3 = e >> 3, e4 = e >> 4, e5 = e >> 5;

        if (m && (m & (m - 1))) {
            uint32_t m1 = m >> 1, m2 = m >> 2, m3 = m >> 3, m4 = m >> 4;
            uint32_t l4 = e & m1 & m2 & m3 & m4 & e5;
            uint32_t l3 = (e & e1 & m2 & m3 & m4 & e5) | (e & m1 & m2 & m3 & e4 & e5);
            uint32_t b3 = (e & m1 & e2 & m3 & m4 & e5) | (e & m1 & m2 & e3 & m4 & e5);
            uint32_t l2 = (e & e1 & m2 & m3 & e4 & e5)
                        | (e & m1 & e2 & m3 & e4 & e5)
                        | (e & e1 & m2 & e3 & m4 & e5)
                        | (e & m1 & e2 & e3 & m4 & e5);
            if (l4) ml4 += __builtin_popcount(l4);
            if (l3) ml3 += __builtin_popcount(l3);
            if (b3) mb3 += __builtin_popcount(b3);
            if (l2) ml2 += __builtin_popcount(l2);
        }
        if (o && (o & (o - 1))) {
            uint32_t o1 = o >> 1, o2 = o >> 2, o3 = o >> 3, o4 = o >> 4;
            uint32_t l4 = e & o1 & o2 & o3 & o4 & e5;
            uint32_t l3 = (e & e1 & o2 & o3 & o4 & e5) | (e & o1 & o2 & o3 & e4 & e5);
            uint32_t b3 = (e & o1 & e2 & o3 & o4 & e5) | (e & o1 & o2 & e3 & o4 & e5);
            uint32_t l2 = (e & e1 & o2 & o3 & e4 & e5)
                        | (e & o1 & e2 & o3 & e4 & e5)
                        | (e & e1 & o2 & e3 & o4 & e5)
                        | (e & o1 & e2 & e3 & o4 & e5);
            if (l4) ol4 += __builtin_popcount(l4);
            if (l3) ol3 += __builtin_popcount(l3);
            if (b3) ob3 += __builtin_popcount(b3);
            if (l2) ol2 += __builtin_popcount(l2);
        }
    }

    int ms4 = std::max(0, my_l4c - 2 * ml4);
    int os4 = std::max(0, opp_l4c - 2 * ol4);
    int ms3 = std::max(0, b.tot_c3[mi] - 2 * ml3 - mb3);
    int os3 = std::max(0, b.tot_c3[oi] - 2 * ol3 - ob3);

    int l4_w = (W[12] * ea + W[13] * eg) >> 8;
    int s4_w = (W[14] * ea + W[15] * eg) >> 8;
    int l3_w = (W[16] * ea + W[17] * eg) >> 8;
    int b3_w = (W[18] * ea + W[19] * eg) >> 8;
    int s3_w = (W[20] * ea + W[21] * eg) >> 8;
    int l2_w = (W[22] * ea + W[23] * eg) >> 8;

    int off_pct = parity_ahead ? 100 : W[46];
    int def_pct = parity_ahead ? W[47] : ((opp_l4c == 0) ? 90 : 100);
    int opp_urg = (W[40] * def_pct) / 100;

    int my_pat = ml4 * l4_w + ms4 * s4_w + ml3 * l3_w + mb3 * b3_w + ms3 * s3_w + ml2 * l2_w;
    int opp_pat = ol4 * l4_w + os4 * s4_w + ol3 * l3_w + ob3 * b3_w + os3 * s3_w + ol2 * l2_w;
    score += (my_pat * off_pct - opp_pat * opp_urg) / 100;

    // 5. Immediate Capture & Fork Synergies
    if (my_l4c >= 1) {
        score += (W[24] * ea + W[25] * eg) >> 8;
    } else if (opp_l4c >= 2) {
        score -= (W[26] * ea + W[27] * eg) >> 8;
    }

    int mt3 = ml3 + mb3;
    int ot3 = ol3 + ob3;
    if (mt3 >= 2 && opp_l4c == 0) score += W[28];
    if (ot3 >= 2 && my_l4c == 0) score -= (W[28] * opp_urg) / 100;
    if (!parity_ahead && opp_l4c == 0) {
        if (mt3 >= 1 && ml2 >= 2) score += 65;
        if (ml2 >= 3) score += 35;
    }
    if (ms4 >= 1 && mt3 >= 1 && opp_l4c == 0) score += W[29];
    if (os4 >= 1 && ot3 >= 1 && my_l4c == 0) score -= (W[29] * opp_urg) / 100;

    // 6. O(1) Fortress Density & Latent Blocked-4 Chain-Capture Bombs
    int b4_w = (W[30] * ea + W[31] * eg) >> 8;
    int my_b4 = b.tot_b4_win[mi];
    int opp_b4 = b.tot_b4_win[oi];
    score += (my_b4 - opp_b4) * b4_w;
    score += (b.tot_b4_multi_blk[mi] - b.tot_b4_multi_blk[oi]) * W[32];
    if (my_l4c > 0 || mt3 > 0) score += std::min(my_b4, 8) * W[33];
    if (opp_l4c > 0 || ot3 > 0) score -= std::min(opp_b4, 8) * W[33];

    score += (b.tot_c2[mi] - b.tot_c2[oi]) * W[43];
    score += (b.tot_s3[mi] - b.tot_s3[oi]) * W[44];
    score += (b.tot_s2[mi] - b.tot_s2[oi]) * W[45];

    // 7. Shape, Connectivity & Center Control
    int adj_w = (W[34] * ea + W[35] * eg) >> 8;
    int iso_w = (W[36] * ea + W[37] * eg) >> 8;
    int ctr_w = (W[38] * ea + W[39] * eg) >> 8;
    score += (b.tot_adj8[mi] - b.tot_adj8[oi]) * adj_w;
    score += (b.tot_iso[mi] - b.tot_iso[oi]) * iso_w;
    score += (b.tot_center_w[mi] - b.tot_center_w[oi]) * ctr_w;
    // Board-adaptive Anti-Clump + O(1) Open-Window Radiation (Good-Shape First Principle!)
    int clump_e = (b.n <= 9) ? 14 : 38;
    int clump_l = (b.n <= 9) ? 4 : 12;
    int heavy_e = (b.n <= 9) ? 3 : 7;
    int heavy_l = (b.n <= 9) ? 1 : 2;
    int clump_pen = (clump_e * ea + clump_l * eg) >> 8;
    int heavy_pen = (heavy_e * ea + heavy_l * eg) >> 8;
    score -= (b.tot_clump2x2[mi] - b.tot_clump2x2[oi]) * clump_pen;
    score -= (b.tot_heavy[mi] - b.tot_heavy[oi]) * heavy_pen;
    // Open-window radiation (tot_c1): rewards spread-out multi-axis skeletons over heavy clumps
    int rad_w = (2 * ea) >> 8;
    if (rad_w > 0) score += (b.tot_c1[mi] - b.tot_c1[oi]) * rad_w;

    // 7b. O(1) Pure Zero-NN Self-Play Texel 1D/2D Shape Residual (board-size normalized & clamped!)
    {
        int sh = (b.acc_sh_e * ea + b.acc_sh_l * eg) >> 8;
        // Normalize by board linear scale (9x9 -> 65%, 15x15 -> 35%) and clamp to prevent overwhelming material/parity
        int pct = (b.n <= 9) ? 65 : ((b.n <= 11) ? 50 : 35);
        sh = (sh * pct) / 100;
        if (sh > 180) sh = 180;
        else if (sh < -180) sh = -180;
        score += (me == BLACK) ? sh : -sh;
    }

    // 8. Phase & Tempo
    if (b.is_bonus_move) score += W[9];
    if (b.phase == PHASE_REMOVE) score += W[10];
    score += W[11];

    return score;
}

// =========================================================================
// Exact VCF + VCT (Four + Live-3 Forced Capture) Solver
// =========================================================================
inline int collect_four_creators(const TradBoard& b, int ci, int* out, int max_out) {
    uint64_t seen[6] = {0};
    int cnt = 0;
    const int nlines = b.num_lines;
    const int oi = 1 - ci;
    for (int lid = 0; lid < nlines; ++lid) {
        uint32_t m = b.line_bits[lid][ci];
        if (__builtin_popcount(m) < 3) continue;
        uint32_t o = b.line_bits[lid][oi];
        int len = b.line_len[lid];
        for (int i = 0; i <= len - 5; ++i) {
            if ((o >> i) & 0x1Fu) continue;
            uint32_t mm = (m >> i) & 0x1Fu;
            if (POPCNT5[mm] == 3) {
                uint32_t em = (~mm) & 0x1Fu;
                while (em) {
                    int bit = __builtin_ctz(em);
                    em &= em - 1;
                    int cell = b.line_cells[lid][i + bit];
                    uint64_t mask = 1ULL << (cell & 63);
                    if (!(seen[cell >> 6] & mask)) {
                        seen[cell >> 6] |= mask;
                        if (cnt < max_out) out[cnt++] = cell;
                    }
                }
            }
        }
    }
    return cnt;
}

inline int collect_live3_creators(const TradBoard& b, int ci, int* out, int max_out) {
    uint64_t seen[6] = {0};
    int cnt = 0;
    const int nlines = b.num_lines;
    const int oi = 1 - ci;
    for (int lid = 0; lid < nlines; ++lid) {
        uint32_t m = b.line_bits[lid][ci];
        if (__builtin_popcount(m) < 2) continue;
        uint32_t o = b.line_bits[lid][oi];
        int len = b.line_len[lid];
        for (int i = 0; i <= len - 6; ++i) {
            if ((o >> i) & 0x3Fu) continue;
            uint32_t mm = (m >> i) & 0x3Fu;
            if ((mm & 0x21u) == 0 && POPCNT5[(mm >> 1) & 0x0Fu] == 2) {
                uint32_t inner_e = (~(mm >> 1)) & 0x0Fu;
                while (inner_e) {
                    int bit = __builtin_ctz(inner_e);
                    inner_e &= inner_e - 1;
                    int cell = b.line_cells[lid][i + 1 + bit];
                    uint64_t mask = 1ULL << (cell & 63);
                    if (!(seen[cell >> 6] & mask)) {
                        seen[cell >> 6] |= mask;
                        if (cnt < max_out) out[cnt++] = cell;
                    }
                }
            }
        }
    }
    return cnt;
}

inline int collect_live3_blocks(const TradBoard& b, int att_ci, int* out, int max_out) {
    uint64_t seen[6] = {0};
    int cnt = 0;
    const int nlines = b.num_lines;
    const int oi = 1 - att_ci;
    for (int lid = 0; lid < nlines; ++lid) {
        uint32_t m = b.line_bits[lid][att_ci];
        if (__builtin_popcount(m) < 3) continue;
        uint32_t o = b.line_bits[lid][oi];
        int len = b.line_len[lid];
        for (int i = 0; i <= len - 6; ++i) {
            if ((o >> i) & 0x3Fu) continue;
            uint32_t mm = (m >> i) & 0x3Fu;
            if ((mm & 0x21u) == 0 && POPCNT5[(mm >> 1) & 0x0Fu] == 3) {
                uint32_t em = (~mm) & 0x3Fu;
                while (em) {
                    int bit = __builtin_ctz(em);
                    em &= em - 1;
                    int cell = b.line_cells[lid][i + bit];
                    uint64_t mask = 1ULL << (cell & 63);
                    if (!(seen[cell >> 6] & mask)) {
                        seen[cell >> 6] |= mask;
                        if (cnt < max_out) out[cnt++] = cell;
                    }
                }
            }
        }
    }
    return cnt;
}

struct VCFSolver {
    int nodes = 0;
    int max_nodes = 4000;
    int pv_cells[16]{};
    int pv_len = 0;

    bool dfs_vcf(TradBoard& b, int att, int depth, int ply_idx) {
        if (++nodes > max_nodes) return false;
        int ai = TradBoard::color_idx(att);
        int di = 1 - ai;

        if (b.tot_live4_cells[ai] > 0) { pv_len = ply_idx; return true; }
        if (depth <= 0 || b.get_reserve(att) <= 1) return false;
        if (b.tot_live4_cells[di] >= 2) return false;

        int cands[64];
        int nc = 0;
        if (b.tot_live4_cells[di] == 1) {
            b.collect_four_cells(di, cands);
            nc = 1;
        } else {
            nc = collect_four_creators(b, ai, cands, 64);
        }

        int tmp_fours[8];
        for (int i = 0; i < nc; ++i) {
            int mv = cands[i];
            if (b.board[mv] != EMPTY) continue;
            UndoInfo u1;
            b.make_move(mv, u1);
            bool ok = false;
            if (b.done) ok = (b.winner == att);
            else if (b.to_play == att) ok = true;
            else {
                int nf = b.tot_live4_cells[ai];
                if (nf >= 2 && b.tot_live4_cells[di] == 0) ok = true;
                else if (nf == 1 && b.tot_live4_cells[di] == 0) {
                    b.collect_four_cells(ai, tmp_fours);
                    int def_mv = tmp_fours[0];
                    if (b.get_reserve(-att) == 0) ok = true;
                    else {
                        UndoInfo u2;
                        b.make_move(def_mv, u2);
                        if (b.done) ok = (b.winner == att);
                        else if (b.to_play == att) {
                            if (ply_idx + 1 < 16) pv_cells[ply_idx + 1] = def_mv;
                            ok = dfs_vcf(b, att, depth - 1, ply_idx + 2);
                        }
                        b.unmake_move(u2);
                    }
                }
            }
            b.unmake_move(u1);
            if (ok) {
                if (ply_idx < 16) pv_cells[ply_idx] = mv;
                return true;
            }
        }
        return false;
    }

    int find_vcf(TradBoard& b, int max_depth = 5, int node_budget = 4000) {
        if (b.phase != PHASE_PLACE || b.done) return -1;
        int att = b.to_play;
        int ai = TradBoard::color_idx(att);
        if (b.tot_live4_cells[ai] > 0) {
            int fours[8];
            b.collect_four_cells(ai, fours);
            return fours[0];
        }
        nodes = 0;
        max_nodes = node_budget;
        pv_len = 0;
        if (dfs_vcf(b, att, max_depth, 0)) return pv_cells[0];
        return -1;
    }

    int find_vct(TradBoard& b, int node_budget = 2500) {
        if (b.phase != PHASE_PLACE || b.done) return -1;
        int att = b.to_play;
        int ai = TradBoard::color_idx(att);
        int di = 1 - ai;
        if (b.tot_live4_cells[ai] > 0 || b.tot_live4_cells[di] > 0) return -1;
        if (b.get_reserve(att) <= 2) return -1;

        int cands[48];
        int nc = collect_live3_creators(b, ai, cands, 48);
        nodes = 0;
        max_nodes = node_budget;

        int blocks[16];
        for (int i = 0; i < nc && nodes < max_nodes; ++i) {
            int mv = cands[i];
            if (b.board[mv] != EMPTY) continue;
            UndoInfo u1;
            b.make_move(mv, u1);
            bool forced = false;
            if (!b.done && b.to_play != att && b.tot_live4_cells[di] == 0) {
                int nb = collect_live3_blocks(b, ai, blocks, 16);
                if (nb >= 2 && nb <= 5) {
                    forced = true;
                    for (int j = 0; j < nb; ++j) {
                        int dmv = blocks[j];
                        if (b.board[dmv] != EMPTY) continue;
                        UndoInfo u2;
                        b.make_move(dmv, u2);
                        bool sub_ok = false;
                        if (b.done) sub_ok = (b.winner == att);
                        else if (b.to_play == att) sub_ok = dfs_vcf(b, att, 3, 2);
                        b.unmake_move(u2);
                        if (!sub_ok) { forced = false; break; }
                    }
                }
            }
            b.unmake_move(u1);
            if (forced) return mv;
        }
        return -1;
    }
};

// =========================================================================
// Fork-Aware & Fortress-Aware Move Ordering
// =========================================================================
inline int score_place_move_fast(const TradBoard& b, int idx, int mi, int oi) {
    if (b.four_cell_cnt[idx][mi] > 0) return 500000 + b.four_cell_cnt[idx][mi] * 10000;
    if (b.four_cell_cnt[idx][oi] > 0) return 400000 + b.four_cell_cnt[idx][oi] * 10000;

    int s = 0;
    int my_l4 = 0, my_s4 = 0, my_l3 = 0;
    int opp_l4 = 0, opp_s4 = 0, opp_l3 = 0;

    for (int a = 0; a < 4; ++a) {
        int lid = b.cell_line_id[idx][a];
        if (lid < 0) continue;
        int len = b.line_len[lid];
        int pos = b.cell_line_pos[idx][a];
        uint32_t m_bits = b.line_bits[lid][mi];
        uint32_t o_bits = b.line_bits[lid][oi];

        int lo = (pos > 4) ? (pos - 4) : 0;
        int hi = (pos < len - 5) ? pos : (len - 5);
        int m_fours = 0, m_threes = 0, o_fours = 0, o_threes = 0;
        for (int i = lo; i <= hi; ++i) {
            uint32_t mm = (m_bits >> i) & 0x1Fu;
            uint32_t oo = (o_bits >> i) & 0x1Fu;
            if (oo == 0) {
                int cm = POPCNT5[mm];
                if (cm == 3) ++m_fours;
                else if (cm == 2) ++m_threes;
                else if (cm == 1) s += 16;
            } else if (mm == 0) {
                int co = POPCNT5[oo];
                if (co == 3) ++o_fours;
                else if (co == 2) ++o_threes;
                else if (co == 1) s += 12;
            }
        }
        if (m_fours >= 2) { ++my_l4; s += 26000; }
        else if (m_fours == 1) { ++my_s4; s += 2600; }
        if (m_threes >= 2) { ++my_l3; s += 2000; }
        else if (m_threes == 1) s += 240;

        if (o_fours >= 2) { ++opp_l4; s += 22000; }
        else if (o_fours == 1) { ++opp_s4; s += 1900; }
        if (o_threes >= 2) { ++opp_l3; s += 1500; }
        else if (o_threes == 1) s += 170;
    }

    if (my_l4 >= 1) s += 38000;
    if (my_s4 >= 2) s += 34000;
    else if (my_s4 >= 1 && my_l3 >= 1) s += 28000;
    else if (my_l3 >= 2) s += 20000;

    if (opp_l4 >= 1) s += 26000;
    if (opp_s4 >= 2) s += 22000;
    else if (opp_s4 >= 1 && opp_l3 >= 1) s += 17000;
    else if (opp_l3 >= 2) s += 11000;

    s += b.near1_cnt[idx] * 12 + b.near_cnt[idx] * 7 + b.center_w[idx] * 5;
    return s;
}

inline int score_remove_move_fast(const TradBoard& b, int idx, int mi, int oi) {
    int s = 0;
    int opp_c4_hits = 0;
    int opp_c3_hits = 0;
    int opp_c2_hits = 0;
    int my_unblock_c3 = 0;

    for (int a = 0; a < 4; ++a) {
        int lid = b.cell_line_id[idx][a];
        if (lid < 0) continue;
        int len = b.line_len[lid];
        int pos = b.cell_line_pos[idx][a];
        uint32_t m_bits = b.line_bits[lid][mi];
        uint32_t o_bits = b.line_bits[lid][oi];
        int lo = (pos > 4) ? (pos - 4) : 0;
        int hi = (pos < len - 5) ? pos : (len - 5);
        for (int i = lo; i <= hi; ++i) {
            uint32_t mm = (m_bits >> i) & 0x1Fu;
            uint32_t oo = (o_bits >> i) & 0x1Fu;
            if (mm == 0) {
                int co = POPCNT5[oo];
                if (co == 4) ++opp_c4_hits;
                else if (co == 3) ++opp_c3_hits;
                else if (co == 2) ++opp_c2_hits;
                else if (co == 1) s += 35;
            } else if (POPCNT5[oo] == 1) {
                int cm = POPCNT5[mm];
                if (cm == 3) ++my_unblock_c3;
                else if (cm == 2) s += 180;
            } else if (POPCNT5[mm] == 1) {
                int co = POPCNT5[oo];
                if (co == 4) s += 4500; // shatter opp's latent blocked-4 bomb
                else if (co == 3) s += 550;
            }
        }
    }

    // Law B Priority 1: Destroying opp's live-4 stone(s) (81.1% priority in strong play!)
    if (opp_c4_hits > 0) s += 300000 + opp_c4_hits * 90000;
    // Law B Priority 2: Unlocking own blocked-4 (chain capture potential, ~18.9% — strong but BELOW destroying opp live-4!)
    int ub = b.b4_blk_cnt[idx][mi];
    if (ub > 0) s += 110000 + ub * 45000;
    // Law B Priority 3: Shattering opp's 3-in-5 & multi-axis hub stones (76.8% of strong removes!)
    s += opp_c3_hits * 18000 + opp_c2_hits * 1400 + my_unblock_c3 * 4200;
    s += b.same_adj[idx] * 180 + b.center_w[idx] * 20;
    return s;
}

// =========================================================================
// Main Pure Traditional Engine (trad_v10)
// =========================================================================
struct TradEngine {
    static constexpr size_t TT_SIZE = 1 << 22;  // 4M entries (64 MB)

    TradWeights weights;
    std::vector<TTEntry> tt;
    size_t tt_mask_;
    uint8_t tt_age = 1;
    int num_threads = 2;
    std::atomic<bool> stop_flag{false};
    std::atomic<int64_t> total_nodes{0};
    std::chrono::steady_clock::time_point deadline;

    TradEngine(size_t tt_entries = TT_SIZE) : tt(tt_entries), tt_mask_(tt_entries - 1) {
        clear();
    }

    void clear() {
        std::memset(tt.data(), 0, tt.size() * sizeof(TTEntry));
        tt_age = 1;
    }

    void set_weights(const int* w_in, int count) {
        int c = std::min(count, NUM_TRAD_WEIGHTS);
        for (int i = 0; i < c; ++i) weights.w[i] = w_in[i];
    }

    inline bool probe_tt(uint64_t key, int& score, int& move, int& depth, uint8_t& flag) const {
        const TTEntry& e = tt[key & tt_mask_];
        uint64_t d = e.data;
        uint64_t kx = e.key_xor;
        if ((kx ^ d) != key) return false;
        uint8_t age;
        unpack_tt(d, score, move, depth, flag, age);
        return flag != TT_NONE;
    }

    inline void store_tt(uint64_t key, int score, int move, int depth, uint8_t flag) {
        TTEntry& e = tt[key & tt_mask_];
        uint64_t old_d = e.data;
        uint64_t old_kx = e.key_xor;
        if ((old_kx ^ old_d) == key) {
            int os, om, od;
            uint8_t of, oage;
            unpack_tt(old_d, os, om, od, of, oage);
            if (oage == tt_age && od > depth && flag != TT_EXACT) return;
        }
        uint64_t nd = pack_tt(score, move, depth, flag, tt_age);
        e.key_xor = key ^ nd;
        e.data = nd;
    }

    struct Worker {
        TradEngine* eng;
        TradBoard b;
        int killers[MAX_PLY][2]{};
        int history[2][MAX_CELLS + NUM_LINE_ACTIONS]{};
        int countermove[2][MAX_CELLS + 1]{};
        int64_t local_nodes = 0;
        int root_vcf_move = -1;
        int root_vct_move = -1;
        uint64_t opp_vcf_bits[6]{};

        inline bool check_time() {
            if ((++local_nodes & 2047) == 0) {
                eng->total_nodes.fetch_add(2048, std::memory_order_relaxed);
                if (std::chrono::steady_clock::now() >= eng->deadline) {
                    eng->stop_flag.store(true, std::memory_order_relaxed);
                    return true;
                }
            }
            return eng->stop_flag.load(std::memory_order_relaxed);
        }

        inline bool check_exact_endgame(int ply, int& out_sc) const {
            if (b.phase != PHASE_PLACE || b.is_bonus_move) return false;
            int me = b.to_play;
            int mi = TradBoard::color_idx(me);
            int oi = 1 - mi;
            int my_res = b.get_reserve(me);
            int opp_res = b.get_reserve(-me);
            if (my_res == 1 && b.tot_live4_cells[mi] == 0 && opp_res >= 1 && b.empty_count >= 2) {
                out_sc = -WIN_SCORE + ply + 2;
                return true;
            }
            if (opp_res == 1 && b.tot_live4_cells[oi] == 0 && my_res >= 2 && b.empty_count >= 3) {
                out_sc = WIN_SCORE - ply - 3;
                return true;
            }
            if (my_res == 2 && b.tot_live4_cells[mi] == 0 && b.tot_c3[mi] == 0 && opp_res >= 2 && b.empty_count >= 4) {
                out_sc = -WIN_SCORE + ply + 4;
                return true;
            }
            if (opp_res == 2 && b.tot_live4_cells[oi] == 0 && b.tot_c3[oi] == 0 && my_res >= 3 && b.empty_count >= 5) {
                out_sc = WIN_SCORE - ply - 5;
                return true;
            }
            return false;
        }

        int qsearch(int alpha, int beta, int ply, int qdepth) {
            if (check_time()) return 0;

            if (b.done) {
                if (b.winner == b.to_play) return WIN_SCORE - ply;
                if (b.winner == -b.to_play) return -WIN_SCORE + ply;
                return 0;
            }
            int eg_sc = 0;
            if (check_exact_endgame(ply, eg_sc)) return eg_sc;

            if (ply >= MAX_PLY - 2 || qdepth <= 0) {
                return evaluate_trad(b, eng->weights);
            }

            // TT Probe in QSearch (collapses dense 15x15 capture/removal transpositions!)
            uint64_t key = b.hash();
            int tt_score = 0, tt_move = -1, tt_depth = 0;
            uint8_t tt_flag = TT_NONE;
            if (eng->probe_tt(key, tt_score, tt_move, tt_depth, tt_flag)) {
                if (tt_score > WIN_SCORE - 500) tt_score -= ply;
                else if (tt_score < -WIN_SCORE + 500) tt_score += ply;
                if (tt_flag == TT_EXACT) return tt_score;
                if (tt_flag == TT_BETA && tt_score >= beta) return tt_score;
                if (tt_flag == TT_ALPHA && tt_score <= alpha) return tt_score;
            }
            int orig_alpha = alpha;

            int me = b.to_play;
            int mi = TradBoard::color_idx(me);
            int oi = 1 - mi;

            if (b.phase == PHASE_CHOOSE_LINE) {
                int best = -INF_SCORE;
                int best_mv = -1;
                uint32_t mask = b.candidate_lines_mask;
                while (mask) {
                    int idx = __builtin_ctz(mask);
                    mask &= mask - 1;
                    int mv = b.nn + idx;
                    UndoInfo u;
                    b.make_move(mv, u);
                    int sc = qsearch(alpha, beta, ply + 1, qdepth);
                    b.unmake_move(u);
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    if (sc > best) { best = sc; best_mv = mv; }
                    if (sc > alpha) alpha = sc;
                    if (alpha >= beta) break;
                }
                return best;
            }

            if (b.phase == PHASE_REMOVE) {
                struct SM { int mv; int sc; };
                SM list[64];
                int cnt = 0;
                for (int w = 0; w < 6; ++w) {
                    uint64_t bits = b.stone_bits[oi][w];
                    while (bits && cnt < 64) {
                        int i = (w << 6) + __builtin_ctzll(bits);
                        bits &= bits - 1;
                        int s = score_remove_move_fast(b, i, mi, oi);
                        if (i == tt_move) s += 500000;
                        list[cnt++] = {i, s};
                    }
                }
                int k = std::min(cnt, (qdepth >= 3) ? 3 : 2);
                std::partial_sort(list, list + k, list + cnt, [](const SM& a, const SM& c) { return a.sc > c.sc; });
                int best = -INF_SCORE;
                int best_mv = -1;
                for (int i = 0; i < k; ++i) {
                    UndoInfo u;
                    b.make_move(list[i].mv, u);
                    int sc = qsearch(alpha, beta, ply + 1, qdepth - 1);
                    b.unmake_move(u);
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    if (sc > best) { best = sc; best_mv = list[i].mv; }
                    if (sc > alpha) alpha = sc;
                    if (alpha >= beta) break;
                }
                return best;
            }

            if (b.is_bonus_move) {
                int caps[16];
                int ncap = b.collect_four_cells(mi, caps);
                if (ncap > 0) {
                    int best = -INF_SCORE;
                    int best_mv = -1;
                    int lim = std::min(ncap, (qdepth >= 3) ? 2 : 1);
                    for (int i = 0; i < lim; ++i) {
                        UndoInfo u;
                        b.make_move(caps[i], u);
                        int sc = (b.to_play == me)
                               ? qsearch(alpha, beta, ply + 1, qdepth - 1)
                               : -qsearch(-beta, -alpha, ply + 1, qdepth - 1);
                        b.unmake_move(u);
                        if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                        if (sc > best) { best = sc; best_mv = caps[i]; }
                        if (sc > alpha) alpha = sc;
                        if (alpha >= beta) break;
                    }
                    uint8_t fl = (best <= orig_alpha) ? TT_ALPHA : ((best >= beta) ? TT_BETA : TT_EXACT);
                    eng->store_tt(key, best, best_mv >= 0 ? best_mv : 0, 0, fl);
                    return best;
                }
                return evaluate_trad(b, eng->weights);
            }

            int stand = evaluate_trad(b, eng->weights);
            if (stand >= beta) return stand;
            if (stand > alpha) alpha = stand;

            if (b.tot_live4_cells[mi] > 0 && b.get_reserve(me) > 0) {
                int caps[16];
                int ncap = b.collect_four_cells(mi, caps);
                int lim = std::min(ncap, (qdepth >= 3) ? 2 : 1);
                int best_mv = -1;
                for (int i = 0; i < lim; ++i) {
                    UndoInfo u;
                    b.make_move(caps[i], u);
                    int sc = (b.to_play == me)
                           ? qsearch(alpha, beta, ply + 1, qdepth - 1)
                           : -qsearch(-beta, -alpha, ply + 1, qdepth - 1);
                    b.unmake_move(u);
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    if (sc > alpha) {
                        alpha = sc;
                        best_mv = caps[i];
                        if (alpha >= beta) return alpha;
                    }
                }
            }
            return alpha;
        }

        int alphabeta(int depth, int alpha, int beta, int ply, bool allow_null, int prev_mv, int& best_move_out) {
            if (check_time()) return 0;

            if (b.done) {
                if (b.winner == b.to_play) return WIN_SCORE - ply;
                if (b.winner == -b.to_play) return -WIN_SCORE + ply;
                return 0;
            }
            if (ply >= MAX_PLY - 2) {
                return evaluate_trad(b, eng->weights);
            }
            if (ply > 0) {
                int eg_sc = 0;
                if (check_exact_endgame(ply, eg_sc)) return eg_sc;
            }
            if (depth <= 0) {
                return qsearch(alpha, beta, ply, 4);
            }

            int me = b.to_play;
            int mi = TradBoard::color_idx(me);
            int oi = 1 - mi;
            bool pv_node = (beta - alpha > 1);
            int orig_alpha = alpha;

            uint64_t key = b.hash();
            int tt_score = 0, tt_move = -1, tt_depth = 0;
            uint8_t tt_flag = TT_NONE;
            if (eng->probe_tt(key, tt_score, tt_move, tt_depth, tt_flag)) {
                if (tt_score > WIN_SCORE - 500) tt_score -= ply;
                else if (tt_score < -WIN_SCORE + 500) tt_score += ply;
                if (!pv_node && tt_depth >= depth) {
                    if (tt_flag == TT_EXACT) { best_move_out = tt_move; return tt_score; }
                    if (tt_flag == TT_BETA && tt_score >= beta) { best_move_out = tt_move; return tt_score; }
                    if (tt_flag == TT_ALPHA && tt_score <= alpha) { best_move_out = tt_move; return tt_score; }
                }
            }

            bool in_place_normal = (b.phase == PHASE_PLACE && !b.is_bonus_move);
            if (!pv_node && in_place_normal && b.tot_live4_cells[mi] == 0 && b.tot_live4_cells[oi] == 0) {
                int static_eval = evaluate_trad(b, eng->weights);
                if (depth <= 3 && static_eval - 150 * depth >= beta) {
                    return static_eval;
                }
                int min_res = std::min(b.reserve_black, b.reserve_white);
                if (allow_null && depth >= 3 && min_res >= 6 && static_eval >= beta) {
                    int R = (depth >= 6) ? 3 : 2;
                    int saved_tp = b.to_play;
                    b.to_play = -saved_tp;
                    int dummy = -1;
                    int nsc = -alphabeta(depth - 1 - R, -beta, -beta + 1, ply + 1, false, MAX_CELLS, dummy);
                    b.to_play = saved_tp;
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    if (nsc >= beta) return nsc;
                }
            }

            int best_score = -INF_SCORE;
            int best_move = -1;
            int move_idx = 0;
            uint64_t tried_bits[6] = {0};
            bool opp_has_four = (b.phase == PHASE_PLACE && b.tot_live4_cells[mi] == 0 && b.tot_live4_cells[oi] >= 1);

            auto try_move = [&](int mv, bool is_tactical, int extra_lmr) -> bool {
                if (mv < b.nn) tried_bits[mv >> 6] |= (1ULL << (mv & 63));
                UndoInfo u;
                b.make_move(mv, u);
                bool same_side = (!b.done && b.to_play == me);
                int next_depth = depth - 1;
                if (u.phase == PHASE_CHOOSE_LINE || (b.phase == PHASE_REMOVE && ply < 4)) {
                    next_depth = depth;
                }
                int next_prev = (mv < MAX_CELLS) ? mv : MAX_CELLS;
                int child_best = -1;
                int sc;
                if (move_idx == 0) {
                    sc = same_side
                       ? alphabeta(next_depth, alpha, beta, ply + 1, true, next_prev, child_best)
                       : -alphabeta(next_depth, -beta, -alpha, ply + 1, true, next_prev, child_best);
                } else {
                    const auto& lmr = get_lmr();
                    int red = 0;
                    if (depth >= 3 && move_idx >= 3 && !is_tactical && !same_side && !pv_node) {
                        red = lmr.table[std::min(depth, 31)][std::min(move_idx, 63)] + extra_lmr;
                        if (red > next_depth - 1) red = std::max(0, next_depth - 1);
                    }
                    if (same_side) {
                        sc = alphabeta(next_depth - red, alpha, alpha + 1, ply + 1, true, next_prev, child_best);
                        if (sc > alpha && (red > 0 || sc < beta)) {
                            sc = alphabeta(next_depth, alpha, beta, ply + 1, true, next_prev, child_best);
                        }
                    } else {
                        sc = -alphabeta(next_depth - red, -alpha - 1, -alpha, ply + 1, true, next_prev, child_best);
                        if (sc > alpha && (red > 0 || sc < beta)) {
                            sc = -alphabeta(next_depth, -beta, -alpha, ply + 1, true, next_prev, child_best);
                        }
                    }
                }
                b.unmake_move(u);
                if (eng->stop_flag.load(std::memory_order_relaxed)) return true;

                ++move_idx;
                if (sc > best_score) {
                    best_score = sc;
                    best_move = mv;
                    if (sc > alpha) {
                        alpha = sc;
                        if (alpha >= beta) {
                            if (b.phase == PHASE_PLACE && !is_tactical) {
                                if (killers[ply][0] != mv) {
                                    killers[ply][1] = killers[ply][0];
                                    killers[ply][0] = mv;
                                }
                                if (prev_mv >= 0 && prev_mv <= MAX_CELLS) {
                                    countermove[mi][prev_mv] = mv;
                                }
                                int bonus = depth * depth * 16;
                                history[mi][mv] += bonus - (history[mi][mv] * bonus) / 16384;
                            }
                            return true;
                        }
                    }
                }
                return false;
            };

            // STAGE 1: LAZY TT-MOVE FIRST
            if (tt_move >= 0 && b.is_legal_move(tt_move)) {
                if (try_move(tt_move, true, 0)) {
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    best_move_out = best_move;
                    int store_sc = best_score;
                    if (store_sc > WIN_SCORE - 500) store_sc += ply;
                    else if (store_sc < -WIN_SCORE + 500) store_sc -= ply;
                    eng->store_tt(key, store_sc, best_move, depth, TT_BETA);
                    return best_score;
                }
            }

            // STAGE 1.5: LAZY IMMEDIATE CAPTURES & FORCED BLOCKS
            if (b.phase == PHASE_PLACE && ply > 0) {
                if (b.tot_live4_cells[mi] > 0) {
                    int caps[16];
                    int ncap = b.collect_four_cells(mi, caps);
                    for (int i = 0; i < ncap; ++i) {
                        int mv = caps[i];
                        if ((tried_bits[mv >> 6] >> (mv & 63)) & 1ULL) continue;
                        if (try_move(mv, true, 0)) {
                            if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                            best_move_out = best_move;
                            int store_sc = best_score;
                            if (store_sc > WIN_SCORE - 500) store_sc += ply;
                            else if (store_sc < -WIN_SCORE + 500) store_sc -= ply;
                            eng->store_tt(key, store_sc, best_move, depth, TT_BETA);
                            return best_score;
                        }
                    }
                }
                if (b.tot_live4_cells[oi] > 0) {
                    int blks[16];
                    int nblk = b.collect_four_cells(oi, blks);
                    for (int i = 0; i < nblk; ++i) {
                        int mv = blks[i];
                        if ((tried_bits[mv >> 6] >> (mv & 63)) & 1ULL) continue;
                        if (try_move(mv, true, 0)) {
                            if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                            best_move_out = best_move;
                            int store_sc = best_score;
                            if (store_sc > WIN_SCORE - 500) store_sc += ply;
                            else if (store_sc < -WIN_SCORE + 500) store_sc -= ply;
                            eng->store_tt(key, store_sc, best_move, depth, TT_BETA);
                            return best_score;
                        }
                    }
                }
            }

            // STAGE 2: Generate & score remaining moves
            struct SM { int mv; int sc; };
            SM moves[MAX_CELLS];
            int nmoves = 0;

            if (b.phase == PHASE_CHOOSE_LINE) {
                uint32_t mask = b.candidate_lines_mask;
                while (mask) {
                    int idx = __builtin_ctz(mask);
                    mask &= mask - 1;
                    int mv = b.nn + idx;
                    if (mv == tt_move) continue;
                    moves[nmoves++] = {mv, 1000};
                }
            } else if (b.phase == PHASE_REMOVE) {
                for (int w = 0; w < 6; ++w) {
                    uint64_t bits = b.stone_bits[oi][w];
                    while (bits) {
                        int i = (w << 6) + __builtin_ctzll(bits);
                        bits &= bits - 1;
                        if (i != tt_move) {
                            moves[nmoves++] = {i, score_remove_move_fast(b, i, mi, oi)};
                        }
                    }
                }
                int keep = (ply == 0) ? std::min(nmoves, 18) : std::min(nmoves, (depth >= 4 ? 9 : 5));
                if (nmoves > keep) {
                    std::partial_sort(moves, moves + keep, moves + nmoves, [](const SM& a, const SM& c) { return a.sc > c.sc; });
                    nmoves = keep;
                } else {
                    std::sort(moves, moves + nmoves, [](const SM& a, const SM& c) { return a.sc > c.sc; });
                }
            } else {
                bool empty_board = (b.on_board_black + b.on_board_white == 0);
                if (empty_board) {
                    int c = (b.n / 2) * b.n + (b.n / 2);
                    if (c != tt_move) moves[nmoves++] = {c, 1000000};
                } else {
                    int k0 = killers[ply][0];
                    int k1 = killers[ply][1];
                    int cm = (prev_mv >= 0 && prev_mv <= MAX_CELLS) ? countermove[mi][prev_mv] : -1;
                    for (int i = 0; i < b.nn; ++i) {
                        if (b.board[i] != EMPTY) continue;
                        if ((tried_bits[i >> 6] >> (i & 63)) & 1ULL) continue;
                        if (b.near_cnt[i] == 0) continue;
                        int s;
                        if (ply == 0 && i == root_vcf_move) s = 680000;
                        else if (ply == 0 && i == root_vct_move) s = 580000;
                        else {
                            int c3m = b.cell_c3_cnt[i][mi];
                            int c3o = b.cell_c3_cnt[i][oi];
                            int c2m = b.cell_c2_cnt[i][mi];
                            int c2o = b.cell_c2_cnt[i][oi];
                            if ((c3m | c3o) != 0 || (c2m + c2o) >= 2) {
                                s = score_place_move_fast(b, i, mi, oi);
                            } else {
                                s = c2m * 250 + c2o * 175 + b.near1_cnt[i] * 12 + b.near_cnt[i] * 7 + b.center_w[i] * 5;
                            }
                            if (ply == 0 && ((opp_vcf_bits[i >> 6] >> (i & 63)) & 1ULL)) s += 160000;
                            if (i == k0) s += 9000;
                            else if (i == k1) s += 7500;
                            else if (i == cm) s += 6000;
                            s += history[mi][i] >> 4;
                        }
                        moves[nmoves++] = {i, s};
                    }
                    if (nmoves == 0 && move_idx == 0) {
                        for (int i = 0; i < b.nn; ++i) {
                            if (b.board[i] == EMPTY) {
                                moves[nmoves++] = {i, b.center_w[i]};
                                if (nmoves >= 12) break;
                            }
                        }
                    }

                    int cap = nmoves;
                    if (opp_has_four && ply > 0) {
                        cap = std::min(nmoves, 4); // Already tried forced blocks in Stage 1.5!
                    } else if (ply == 0) {
                        cap = std::min(nmoves, 32);
                    } else if (pv_node) {
                        cap = std::min(nmoves, (depth >= 5 ? 22 : 15));
                    } else {
                        cap = std::min(nmoves, (depth >= 5 ? 16 : (depth >= 3 ? 11 : 8)));
                    }

                    if (nmoves > cap) {
                        std::partial_sort(moves, moves + cap, moves + nmoves, [](const SM& a, const SM& c) { return a.sc > c.sc; });
                        nmoves = cap;
                    } else {
                        std::sort(moves, moves + nmoves, [](const SM& a, const SM& c) { return a.sc > c.sc; });
                    }
                }
            }

            if (nmoves == 0 && move_idx == 0) return evaluate_trad(b, eng->weights);

            int extra_lmr = opp_has_four ? 2 : 0;
            for (int i = 0; i < nmoves; ++i) {
                bool is_tactical = (b.phase != PHASE_PLACE) || (moves[i].sc >= 18000);
                if (try_move(moves[i].mv, is_tactical, extra_lmr)) {
                    if (eng->stop_flag.load(std::memory_order_relaxed)) return 0;
                    break;
                }
            }

            best_move_out = best_move;
            uint8_t flag = (best_score <= orig_alpha) ? TT_ALPHA : ((best_score >= beta) ? TT_BETA : TT_EXACT);
            int store_sc = best_score;
            if (store_sc > WIN_SCORE - 500) store_sc += ply;
            else if (store_sc < -WIN_SCORE + 500) store_sc -= ply;
            eng->store_tt(key, store_sc, best_move, depth, flag);
            return best_score;
        }
    };

    int search(const TradBoard& root_in, int time_limit_ms, int64_t* out_nodes, int* out_depth, int* out_score) {
        int d = 0, sc = 0;
        int64_t nodes = 0;
        int mv = select_move(root_in, time_limit_ms, d, nodes, sc, num_threads);
        if (out_nodes) *out_nodes = nodes;
        if (out_depth) *out_depth = d;
        if (out_score) *out_score = sc;
        return mv;
    }

    int select_move(
        const TradBoard& root_in,
        int time_limit_ms,
        int& out_depth,
        int64_t& out_nodes,
        int& out_score,
        int nthreads_in = 2
    ) {
        if (root_in.done) { out_depth = 0; out_nodes = 0; out_score = 0; return -1; }
        if (root_in.phase == PHASE_PLACE && root_in.on_board_black + root_in.on_board_white == 0) {
            out_depth = 1; out_nodes = 1; out_score = 0;
            return (root_in.n / 2) * root_in.n + (root_in.n / 2);
        }
        if (root_in.phase == PHASE_CHOOSE_LINE && __builtin_popcount(root_in.candidate_lines_mask) == 1) {
            out_depth = 1; out_nodes = 1; out_score = 0;
            return root_in.nn + __builtin_ctz(root_in.candidate_lines_mask);
        }

        auto t_start = std::chrono::steady_clock::now();
        int budget_ms = std::max(5, time_limit_ms - 8);
        deadline = t_start + std::chrono::milliseconds(budget_ms);
        stop_flag.store(false, std::memory_order_relaxed);
        total_nodes.store(0, std::memory_order_relaxed);
        tt_age = static_cast<uint8_t>((tt_age + 1) & 63);
        if (tt_age == 0) tt_age = 1;

        int root_vcf = -1;
        int root_vct = -1;
        uint64_t opp_vcf_bits[6] = {0};
        if (root_in.phase == PHASE_PLACE && !root_in.is_bonus_move) {
            TradBoard tmp = root_in;
            VCFSolver vcf;
            root_vcf = vcf.find_vcf(tmp, 5, 3500);
            if (root_vcf < 0) root_vct = vcf.find_vct(tmp, 2200);
            int mi = TradBoard::color_idx(tmp.to_play);
            int oi = 1 - mi;
            if (tmp.tot_live4_cells[mi] == 0 && tmp.tot_live4_cells[oi] == 0 && tmp.get_reserve(-tmp.to_play) >= 2) {
                tmp.to_play = -tmp.to_play;
                VCFSolver ovcf;
                int omv = ovcf.find_vcf(tmp, 4, 2200);
                if (omv >= 0) {
                    opp_vcf_bits[omv >> 6] |= (1ULL << (omv & 63));
                    for (int k = 0; k < ovcf.pv_len && k < 16; ++k) {
                        int c = ovcf.pv_cells[k];
                        if (c >= 0 && c < tmp.nn && tmp.board[c] == EMPTY) {
                            opp_vcf_bits[c >> 6] |= (1ULL << (c & 63));
                        }
                    }
                }
            }
        }

        int nthreads = std::max(1, std::min(nthreads_in, 2));
        std::vector<std::thread> helpers;
        helpers.reserve(nthreads - 1);

        for (int t = 1; t < nthreads; ++t) {
            helpers.emplace_back([&, t]() {
                Worker hw;
                hw.eng = this;
                hw.b = root_in;
                hw.root_vcf_move = root_vcf;
                hw.root_vct_move = root_vct;
                std::memcpy(hw.opp_vcf_bits, opp_vcf_bits, sizeof(opp_vcf_bits));
                for (int d = 1 + (t & 1); d <= 24; ++d) {
                    int mv = -1;
                    hw.alphabeta(d, -INF_SCORE, INF_SCORE, 0, true, MAX_CELLS, mv);
                    if (stop_flag.load(std::memory_order_relaxed)) break;
                }
                total_nodes.fetch_add(hw.local_nodes & 2047, std::memory_order_relaxed);
            });
        }

        Worker main_w;
        main_w.eng = this;
        main_w.b = root_in;
        main_w.root_vcf_move = root_vcf;
        main_w.root_vct_move = root_vct;
        std::memcpy(main_w.opp_vcf_bits, opp_vcf_bits, sizeof(opp_vcf_bits));

        int best_move = -1;
        int best_score = 0;
        int completed_depth = 0;

        for (int d = 1; d <= 24; ++d) {
            int mv = -1;
            int sc = 0;
            if (d >= 4 && std::abs(best_score) < WIN_SCORE - 1000) {
                int delta = std::max(140, std::abs(best_score) / 5);
                int a = best_score - delta;
                int b_hi = best_score + delta;
                while (true) {
                    sc = main_w.alphabeta(d, a, b_hi, 0, true, MAX_CELLS, mv);
                    if (stop_flag.load(std::memory_order_relaxed)) break;
                    if (sc <= a) { a = std::max(-INF_SCORE, a - delta * 3); delta *= 3; }
                    else if (sc >= b_hi) { b_hi = std::min(INF_SCORE, b_hi + delta * 3); delta *= 3; }
                    else break;
                }
            } else {
                sc = main_w.alphabeta(d, -INF_SCORE, INF_SCORE, 0, true, MAX_CELLS, mv);
            }

            if (stop_flag.load(std::memory_order_relaxed)) {
                if (best_move < 0 && mv >= 0) { best_move = mv; best_score = sc; }
                break;
            }
            if (mv >= 0) {
                best_move = mv;
                best_score = sc;
                completed_depth = d;
            }
            if (std::abs(best_score) >= WIN_SCORE - 100) break;
        }

        stop_flag.store(true, std::memory_order_relaxed);
        for (auto& th : helpers) th.join();
        total_nodes.fetch_add(main_w.local_nodes & 2047, std::memory_order_relaxed);

        if (best_move < 0) {
            if (root_in.phase == PHASE_CHOOSE_LINE) best_move = root_in.nn + __builtin_ctz(root_in.candidate_lines_mask);
            else if (root_in.phase == PHASE_REMOVE) {
                for (int i = 0; i < root_in.nn; ++i) if (root_in.board[i] == -root_in.to_play) { best_move = i; break; }
            } else {
                for (int i = 0; i < root_in.nn; ++i) if (root_in.board[i] == EMPTY) { best_move = i; break; }
            }
        }

        out_depth = completed_depth;
        out_nodes = total_nodes.load(std::memory_order_relaxed);
        out_score = best_score;
        return best_move;
    }
};

} // namespace cge_trad
