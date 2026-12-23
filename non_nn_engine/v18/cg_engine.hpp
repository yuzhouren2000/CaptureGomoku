#pragma once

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
#include "pat2d_luts.hpp"

namespace cge {

constexpr int BLACK = 1;
constexpr int WHITE = -1;
constexpr int EMPTY = 0;

constexpr int PHASE_PLACE = 0;
constexpr int PHASE_CHOOSE_LINE = 1;
constexpr int PHASE_REMOVE = 2;

constexpr int NUM_LINE_ACTIONS = 20;
constexpr int MAX_N = 19;
constexpr int MAX_CELLS = MAX_N * MAX_N;  // 361
constexpr int MAX_LINES = 100;            // <= 6*19 - 18 = 96
constexpr int MAX_PLY = 128;

constexpr int INF_SCORE = 1000000;
constexpr int WIN_SCORE = 900000;

constexpr int AXES[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

constexpr uint8_t POPCNT5[32] = {
    0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5
};
constexpr uint8_t CTZ5[32] = {
    0,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,
    4,0,1,0,2,0,1,0,3,0,1,0,2,0,1,0
};

// v10 Classical Evaluation Weights (100% non-NN: Anti-Early-Cashout + 2D Fortress LUTs + Phase-Gated Tactics)
struct EvalWeights {
    int tot_diff_early = 48;    // low early permanent-stone value so 1-cap cashouts NEVER beat board presence
    int tot_diff_late = 185;    // high late/endgame permanent-stone value to win endgame chains
    int on_board_early = 96;    // strong early board capital (1 stone on board >> 1 stone in reserve early!)
    int on_board_late = 38;     // late board capital
    int deficit_pen = 36;       // concave penalty per stone when my_on < opp_on - 2 while my_res > 8
    int starve_val = 660;       // concave starvation penalty: starve_val / (res + 1) * (l4==0 ? 1 : 0.25)

    int pat2d_scale = 288;      // 1.125x Texel-tuned 2D fortress LUTs (2x2 + Plus5 + Diag5)

    int live4_cells_e = 6;      // very low early-game live-4 weight (build 2D fortresses, don't rush thin 1D lines!)
    int live4_cells_l = 82;     // late-game live-4 cell weight
    int live4_first2_l = 45;    // late-game bonus for first 2 distinct live-4 cells
    int live4_win_l = 24;       // late-game per live-4 5-cell window
    int my_l4_step_l = 100;     // late-game step bonus when side-to-move has >=1 immediate capture
    int opp_l4_dbl_l = -130;    // late-game step penalty when opp has >=2 unblockable live-4s

    int b4_win = 16;            // blocked-4 chain bomb windows (4 my + 1 opp)
    int b4_multi_blk = 18;      // enemy stones blocking >= 2 of our blocked-4 bombs
    int b4_detonator = 15;      // synergy per blocked-4 bomb (up to 8) when we hold >= 1 live 4

    int clean3_win = 11;        // 3 my + 0 opp + 2 empty windows
    int semi3_win = 14;         // 3 my + 1 opp + 1 empty windows
    int clean2_win = 3;         // 2 my + 0 opp + 3 empty windows
    int semi2_win = 3;          // 2 my + 1 opp + 2 empty windows

    int iso_stones = -24;       // extra isolation penalty on top of 2D LUTs
    int is_bonus = 95;          // active bonus placement after capture
    int phase_remove_val = 140; // side-to-move about to remove an opponent stone
    int parity_early = 32;      // signed reserve parity: + if my_res > opp_res, - if my_res <= opp_res
    int parity_late = 135;
    int center_val = 7;         // incremental center-control bonus per stone
    int tempo_bias = 50;        // side-to-move tempo advantage
};

struct Zobrist {
    uint64_t piece[MAX_CELLS][2];
    uint64_t side_white;
    uint64_t phase[3];
    uint64_t res_b[256];
    uint64_t res_w[256];
    uint64_t last_place[MAX_CELLS + 1];
    uint64_t cand_mask_lo[1024];
    uint64_t cand_mask_hi[1024];
    uint64_t bonus_move;

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    Zobrist() {
        uint64_t s = 0x20261223CAFEBABEULL;
        for (int i = 0; i < MAX_CELLS; ++i) {
            piece[i][0] = splitmix64(s);
            piece[i][1] = splitmix64(s);
        }
        side_white = splitmix64(s);
        for (int i = 0; i < 3; ++i) phase[i] = splitmix64(s);
        for (int i = 0; i < 256; ++i) {
            res_b[i] = splitmix64(s);
            res_w[i] = splitmix64(s);
        }
        for (int i = 0; i <= MAX_CELLS; ++i) last_place[i] = splitmix64(s);
        for (int i = 0; i < 1024; ++i) {
            cand_mask_lo[i] = splitmix64(s);
            cand_mask_hi[i] = splitmix64(s);
        }
        bonus_move = splitmix64(s);
    }
};

inline const Zobrist& get_zobrist() {
    static const Zobrist z;
    return z;
}

struct LMRTable {
    int8_t table[32][64]{};
    LMRTable() {
        for (int d = 1; d < 32; ++d) {
            for (int m = 1; m < 64; ++m) {
                int r = static_cast<int>(0.75 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 2.05);
                table[d][m] = static_cast<int8_t>(std::max(0, std::min(r, d - 1)));
            }
        }
    }
};

inline const LMRTable& get_lmr() {
    static const LMRTable t;
    return t;
}

struct UndoInfo {
    int to_play;
    int phase;
    int reserve_black;
    int reserve_white;
    int on_board_black;
    int on_board_white;
    int empty_count;
    int last_place_idx;
    int last_removed_cell;
    uint32_t candidate_lines_mask;
    bool is_bonus_move;
    int chain_length;
    int total_captures;
    int ply;
    bool done;
    int winner;

    int8_t action_type;  // 0=place_only, 1=place_and_resolve, 2=choose_line, 3=remove
    int16_t placed_cell;
    int8_t placed_color;
    int16_t cleared_cells[5];
    int8_t cleared_color;
    int8_t num_cleared;
};

struct FastBoard {
    int n = 15;
    int nn = 225;
    int init_rb = 40;
    int init_rw = 40;

    int8_t board[MAX_CELLS]{};
    uint8_t near1_cnt[MAX_CELLS]{};
    uint8_t near_cnt[MAX_CELLS]{};
    int8_t center_w[MAX_CELLS]{};

    int16_t adj8[MAX_CELLS][8]{};
    uint8_t adj8_len[MAX_CELLS]{};
    int16_t near2[MAX_CELLS][24]{};
    uint8_t near2_len[MAX_CELLS]{};

    uint8_t same_adj[MAX_CELLS]{};
    int tot_adj8[2]{};
    int tot_iso[2]{};
    int tot_center_w[2]{};

    int to_play = BLACK;
    int phase = PHASE_PLACE;
    int reserve_black = 40;
    int reserve_white = 40;
    int on_board_black = 0;
    int on_board_white = 0;
    int empty_count = 225;
    int last_place_idx = -1;
    int last_removed_cell = -1;
    uint32_t candidate_lines_mask = 0;
    bool is_bonus_move = false;
    int chain_length = 0;
    int total_captures = 0;
    int ply = 0;
    bool done = false;
    int winner = EMPTY;

    int num_lines = 0;
    int8_t line_len[MAX_LINES]{};
    int16_t line_cells[MAX_LINES][MAX_N]{};
    int8_t cell_line_id[MAX_CELLS][4]{};
    int8_t cell_line_pos[MAX_CELLS][4]{};

    uint32_t line_bits[MAX_LINES][2]{};

    uint8_t four_cell_cnt[MAX_CELLS][2]{};
    uint8_t b4_blk_cnt[MAX_CELLS][2]{};
    uint64_t four_cell_bits[2][6]{};

    int tot_live4_cells[2]{};
    int tot_live4_win[2]{};
    int tot_b4_win[2]{};
    int tot_b4_multi_blk[2]{};
    int tot_c3[2]{};
    int tot_open3[2]{};
    int tot_s3[2]{};
    int tot_c2[2]{};
    int tot_s2[2]{};
    int tot_c1[2]{};

    uint64_t zobrist_board = 0;

    // v9 O(1) incremental 2D Fortress Pattern LUTs (base-3 codes)
    uint8_t pat2x2[MAX_CELLS]{};
    uint8_t pat_plus[MAX_CELLS]{};
    uint8_t pat_diag[MAX_CELLS]{};
    int32_t acc_2d_e = 0;
    int32_t acc_2d_l = 0;

    static inline int color_idx(int c) { return (c == BLACK) ? 0 : 1; }

    inline int get_reserve(int p) const { return (p == BLACK) ? reserve_black : reserve_white; }
    inline void set_reserve(int p, int v) {
        if (p == BLACK) reserve_black = v;
        else reserve_white = v;
    }
    inline int get_on_board(int p) const { return (p == BLACK) ? on_board_black : on_board_white; }
    inline void set_on_board(int p, int v) {
        if (p == BLACK) on_board_black = v;
        else on_board_white = v;
    }
    inline int total_stones(int p) const { return get_reserve(p) + get_on_board(p); }

    void init_geometry(int board_n) {
        n = board_n;
        nn = n * n;
        num_lines = 0;
        int mid = n / 2;
        for (int i = 0; i < nn; ++i) {
            for (int a = 0; a < 4; ++a) {
                cell_line_id[i][a] = -1;
                cell_line_pos[i][a] = -1;
            }
            int r = i / n, c = i % n;
            int dist = std::max(std::abs(r - mid), std::abs(c - mid));
            center_w[i] = static_cast<int8_t>(std::max(0, mid - dist));

            uint8_t a8 = 0, n2 = 0;
            int r_lo = std::max(0, r - 2), r_hi = std::min(n - 1, r + 2);
            int c_lo = std::max(0, c - 2), c_hi = std::min(n - 1, c + 2);
            for (int rr = r_lo; rr <= r_hi; ++rr) {
                for (int cc = c_lo; cc <= c_hi; ++cc) {
                    if (rr == r && cc == c) continue;
                    int idx = rr * n + cc;
                    near2[i][n2++] = static_cast<int16_t>(idx);
                    if (std::abs(rr - r) <= 1 && std::abs(cc - c) <= 1) {
                        adj8[i][a8++] = static_cast<int16_t>(idx);
                    }
                }
            }
            adj8_len[i] = a8;
            near2_len[i] = n2;
        }

        auto add_line = [&](int r0, int c0, int dr, int dc, int axis) {
            int len = 0;
            int r = r0, c = c0;
            while (r >= 0 && r < n && c >= 0 && c < n) {
                ++len;
                r += dr;
                c += dc;
            }
            if (len < 5) return;
            int lid = num_lines++;
            line_len[lid] = static_cast<int8_t>(len);
            r = r0;
            c = c0;
            for (int p = 0; p < len; ++p) {
                int idx = r * n + c;
                line_cells[lid][p] = static_cast<int16_t>(idx);
                cell_line_id[idx][axis] = static_cast<int8_t>(lid);
                cell_line_pos[idx][axis] = static_cast<int8_t>(p);
                r += dr;
                c += dc;
            }
        };

        for (int r = 0; r < n; ++r) add_line(r, 0, 0, 1, 0);
        for (int c = 0; c < n; ++c) add_line(0, c, 1, 0, 1);
        for (int c = 0; c < n; ++c) add_line(0, c, 1, 1, 2);
        for (int r = 1; r < n; ++r) add_line(r, 0, 1, 1, 2);
        for (int c = 0; c < n; ++c) add_line(0, c, 1, -1, 3);
        for (int r = 1; r < n; ++r) add_line(r, n - 1, 1, -1, 3);
    }

    template <int DELTA>
    inline void apply_window(int lid, int i, uint32_t m0, uint32_t m1) {
        int c0 = POPCNT5[m0];
        int c1 = POPCNT5[m1];
        if (c1 == 0) {
            if (c0 == 4) {
                tot_live4_win[0] += DELTA;
                int epos = i + CTZ5[(~m0) & 0x1Fu];
                int cell = line_cells[lid][epos];
                if constexpr (DELTA > 0) {
                    if (four_cell_cnt[cell][0]++ == 0) {
                        ++tot_live4_cells[0];
                        four_cell_bits[0][cell >> 6] |= (1ULL << (cell & 63));
                    }
                } else {
                    if (--four_cell_cnt[cell][0] == 0) {
                        --tot_live4_cells[0];
                        four_cell_bits[0][cell >> 6] &= ~(1ULL << (cell & 63));
                    }
                }
            } else if (c0 == 3) {
                tot_c3[0] += DELTA;
                if (m0 == 0x0Eu) tot_open3[0] += DELTA;
            } else if (c0 == 2) {
                tot_c2[0] += DELTA;
            } else if (c0 == 1) {
                tot_c1[0] += DELTA;
            }
        } else if (c1 == 1) {
            if (c0 == 4) {
                tot_b4_win[0] += DELTA;
                int bpos = i + CTZ5[m1];
                int cell = line_cells[lid][bpos];
                if constexpr (DELTA > 0) {
                    if (++b4_blk_cnt[cell][0] == 2) ++tot_b4_multi_blk[0];
                } else {
                    if (b4_blk_cnt[cell][0]-- == 2) --tot_b4_multi_blk[0];
                }
            } else if (c0 == 3) {
                tot_s3[0] += DELTA;
            } else if (c0 == 2) {
                tot_s2[0] += DELTA;
            }
        }

        if (c0 == 0) {
            if (c1 == 4) {
                tot_live4_win[1] += DELTA;
                int epos = i + CTZ5[(~m1) & 0x1Fu];
                int cell = line_cells[lid][epos];
                if constexpr (DELTA > 0) {
                    if (four_cell_cnt[cell][1]++ == 0) {
                        ++tot_live4_cells[1];
                        four_cell_bits[1][cell >> 6] |= (1ULL << (cell & 63));
                    }
                } else {
                    if (--four_cell_cnt[cell][1] == 0) {
                        --tot_live4_cells[1];
                        four_cell_bits[1][cell >> 6] &= ~(1ULL << (cell & 63));
                    }
                }
            } else if (c1 == 3) {
                tot_c3[1] += DELTA;
                if (m1 == 0x0Eu) tot_open3[1] += DELTA;
            } else if (c1 == 2) {
                tot_c2[1] += DELTA;
            } else if (c1 == 1) {
                tot_c1[1] += DELTA;
            }
        } else if (c0 == 1) {
            if (c1 == 4) {
                tot_b4_win[1] += DELTA;
                int bpos = i + CTZ5[m0];
                int cell = line_cells[lid][bpos];
                if constexpr (DELTA > 0) {
                    if (++b4_blk_cnt[cell][1] == 2) ++tot_b4_multi_blk[1];
                } else {
                    if (b4_blk_cnt[cell][1]-- == 2) --tot_b4_multi_blk[1];
                }
            } else if (c1 == 3) {
                tot_s3[1] += DELTA;
            } else if (c1 == 2) {
                tot_s2[1] += DELTA;
            }
        }
    }

    inline void flip_line_bit(int lid, int pos, int ci) {
        int len = line_len[lid];
        int lo = (pos > 4) ? (pos - 4) : 0;
        int hi = (pos < len - 5) ? pos : (len - 5);
        uint32_t b0 = line_bits[lid][0];
        uint32_t b1 = line_bits[lid][1];
        for (int i = lo; i <= hi; ++i) {
            apply_window<-1>(lid, i, (b0 >> i) & 0x1Fu, (b1 >> i) & 0x1Fu);
        }
        line_bits[lid][ci] ^= (1u << pos);
        b0 = line_bits[lid][0];
        b1 = line_bits[lid][1];
        for (int i = lo; i <= hi; ++i) {
            apply_window<+1>(lid, i, (b0 >> i) & 0x1Fu, (b1 >> i) & 0x1Fu);
        }
    }

    inline void add_near_and_adj(int idx, int color) {
        int ci = color_idx(color);
        const int16_t* n2 = near2[idx];
        int n2len = near2_len[idx];
        for (int k = 0; k < n2len; ++k) ++near_cnt[n2[k]];

        const int16_t* a8 = adj8[idx];
        int a8len = adj8_len[idx];
        uint8_t deg = 0;
        for (int k = 0; k < a8len; ++k) {
            int nb = a8[k];
            ++near1_cnt[nb];
            if (board[nb] == color) {
                if (same_adj[nb] == 0) --tot_iso[ci];
                ++same_adj[nb];
                ++deg;
            }
        }
        same_adj[idx] = deg;
        tot_adj8[ci] += 2 * deg;
        if (deg == 0) ++tot_iso[ci];
    }

    inline void sub_near_and_adj(int idx, int color) {
        int ci = color_idx(color);
        const int16_t* n2 = near2[idx];
        int n2len = near2_len[idx];
        for (int k = 0; k < n2len; ++k) --near_cnt[n2[k]];

        uint8_t deg = same_adj[idx];
        same_adj[idx] = 0;
        tot_adj8[ci] -= 2 * deg;
        if (deg == 0) --tot_iso[ci];

        const int16_t* a8 = adj8[idx];
        int a8len = adj8_len[idx];
        for (int k = 0; k < a8len; ++k) {
            int nb = a8[k];
            --near1_cnt[nb];
            if (board[nb] == color) {
                --same_adj[nb];
                if (same_adj[nb] == 0) ++tot_iso[ci];
            }
        }
    }

    inline void update_pat2d(int idx, int dv) {
        int r = idx / n;
        int c = idx % n;
        int nm1 = n - 1;
        int nm2 = n - 2;

        auto upd2 = [&](int p_idx, int delta) {
            uint8_t o = pat2x2[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            pat2x2[p_idx] = nw;
            acc_2d_e += cg_pat::LUT_2x2_E[nw] - cg_pat::LUT_2x2_E[o];
            acc_2d_l += cg_pat::LUT_2x2_L[nw] - cg_pat::LUT_2x2_L[o];
        };
        if (r < nm1 && c < nm1) upd2(idx, dv);
        if (r < nm1 && c > 0)   upd2(idx - 1, dv * 3);
        if (r > 0 && c < nm1)   upd2(idx - n, dv * 9);
        if (r > 0 && c > 0)     upd2(idx - n - 1, dv * 27);

        auto updp = [&](int p_idx, int delta) {
            uint8_t o = pat_plus[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            pat_plus[p_idx] = nw;
            acc_2d_e += cg_pat::LUT_P5_E[nw] - cg_pat::LUT_P5_E[o];
            acc_2d_l += cg_pat::LUT_P5_L[nw] - cg_pat::LUT_P5_L[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) updp(idx, dv);
        if (r < nm2 && c >= 1 && c < nm1)           updp(idx + n, dv * 3);
        if (r >= 2 && c >= 1 && c < nm1)            updp(idx - n, dv * 9);
        if (r >= 1 && r < nm1 && c >= 2)            updp(idx - 1, dv * 27);
        if (r >= 1 && r < nm1 && c < nm2)           updp(idx + 1, dv * 81);

        auto updd = [&](int p_idx, int delta) {
            uint8_t o = pat_diag[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            pat_diag[p_idx] = nw;
            acc_2d_e += cg_pat::LUT_D5_E[nw] - cg_pat::LUT_D5_E[o];
            acc_2d_l += cg_pat::LUT_D5_L[nw] - cg_pat::LUT_D5_L[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) updd(idx, dv);
        if (r < nm2 && c < nm2)                     updd(idx + n + 1, dv * 3);
        if (r < nm2 && c >= 2)                      updd(idx + n - 1, dv * 9);
        if (r >= 2 && c < nm2)                      updd(idx - n + 1, dv * 27);
        if (r >= 2 && c >= 2)                       updd(idx - n - 1, dv * 81);
    }

    // Fast O(1) read-only delta of 2D pattern score for placing `color` at `idx` (from `color`'s perspective)
    inline int peek_pat2d_delta(int idx, int color, int ph) const {
        int dv = (color == BLACK) ? 1 : 2;
        int r = idx / n;
        int c = idx % n;
        int nm1 = n - 1;
        int nm2 = n - 2;
        int de = 0, dl = 0;

        auto p2 = [&](int p_idx, int delta) {
            uint8_t o = pat2x2[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            de += cg_pat::LUT_2x2_E[nw] - cg_pat::LUT_2x2_E[o];
            dl += cg_pat::LUT_2x2_L[nw] - cg_pat::LUT_2x2_L[o];
        };
        if (r < nm1 && c < nm1) p2(idx, dv);
        if (r < nm1 && c > 0)   p2(idx - 1, dv * 3);
        if (r > 0 && c < nm1)   p2(idx - n, dv * 9);
        if (r > 0 && c > 0)     p2(idx - n - 1, dv * 27);

        auto pp = [&](int p_idx, int delta) {
            uint8_t o = pat_plus[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            de += cg_pat::LUT_P5_E[nw] - cg_pat::LUT_P5_E[o];
            dl += cg_pat::LUT_P5_L[nw] - cg_pat::LUT_P5_L[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) pp(idx, dv);
        if (r < nm2 && c >= 1 && c < nm1)           pp(idx + n, dv * 3);
        if (r >= 2 && c >= 1 && c < nm1)            pp(idx - n, dv * 9);
        if (r >= 1 && r < nm1 && c >= 2)            pp(idx - 1, dv * 27);
        if (r >= 1 && r < nm1 && c < nm2)           pp(idx + 1, dv * 81);

        auto pd = [&](int p_idx, int delta) {
            uint8_t o = pat_diag[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            de += cg_pat::LUT_D5_E[nw] - cg_pat::LUT_D5_E[o];
            dl += cg_pat::LUT_D5_L[nw] - cg_pat::LUT_D5_L[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) pd(idx, dv);
        if (r < nm2 && c < nm2)                     pd(idx + n + 1, dv * 3);
        if (r < nm2 && c >= 2)                      pd(idx + n - 1, dv * 9);
        if (r >= 2 && c < nm2)                      pd(idx - n + 1, dv * 27);
        if (r >= 2 && c >= 2)                       pd(idx - n - 1, dv * 81);

        int d = (de * (256 - ph) + dl * ph) >> 8;
        return (color == BLACK) ? d : -d;
    }

    // Ultra-fast O(1) 2x2-only pattern delta for move ordering (4 lookups instead of 14!)
    inline int peek_2x2_delta(int idx, int color, int ph) const {
        int dv = (color == BLACK) ? 1 : 2;
        int r = idx / n, c = idx % n, nm1 = n - 1;
        int de = 0, dl = 0;
        auto p2 = [&](int p_idx, int delta) {
            uint8_t o = pat2x2[p_idx];
            uint8_t nw = static_cast<uint8_t>(o + delta);
            de += cg_pat::LUT_2x2_E[nw] - cg_pat::LUT_2x2_E[o];
            dl += cg_pat::LUT_2x2_L[nw] - cg_pat::LUT_2x2_L[o];
        };
        if (r < nm1 && c < nm1) p2(idx, dv);
        if (r < nm1 && c > 0)   p2(idx - 1, dv * 3);
        if (r > 0 && c < nm1)   p2(idx - n, dv * 9);
        if (r > 0 && c > 0)     p2(idx - n - 1, dv * 27);
        int d = (de * (256 - ph) + dl * ph) >> 8;
        return (color == BLACK) ? d : -d;
    }

    inline void set_cell(int idx, int color) {
        int ci = color_idx(color);
        board[idx] = static_cast<int8_t>(color);
        zobrist_board ^= get_zobrist().piece[idx][ci];
        tot_center_w[ci] += center_w[idx];
        add_near_and_adj(idx, color);
        update_pat2d(idx, (color == BLACK) ? 1 : 2);
        for (int a = 0; a < 4; ++a) {
            int lid = cell_line_id[idx][a];
            if (lid >= 0) flip_line_bit(lid, cell_line_pos[idx][a], ci);
        }
    }

    inline void clear_cell(int idx, int color) {
        int ci = color_idx(color);
        board[idx] = EMPTY;
        zobrist_board ^= get_zobrist().piece[idx][ci];
        tot_center_w[ci] -= center_w[idx];
        sub_near_and_adj(idx, color);
        update_pat2d(idx, (color == BLACK) ? -1 : -2);
        for (int a = 0; a < 4; ++a) {
            int lid = cell_line_id[idx][a];
            if (lid >= 0) flip_line_bit(lid, cell_line_pos[idx][a], ci);
        }
    }

    inline void clear_line_cells(const int16_t* cells, int color) {
        for (int k = 0; k < 5; ++k) {
            clear_cell(cells[k], color);
        }
    }

    inline void restore_line_cells(const int16_t* cells, int color) {
        for (int k = 0; k < 5; ++k) {
            set_cell(cells[k], color);
        }
    }

    void load_state(
        int board_n,
        int irb,
        int irw,
        const int8_t* brd,
        int tp,
        int ph,
        int rb,
        int rw,
        int lpi,
        uint32_t cmask,
        bool bonus,
        int clen,
        int p_ply
    ) {
        init_geometry(board_n);
        init_rb = irb;
        init_rw = irw;
        std::memset(board, 0, sizeof(board));
        std::memset(near1_cnt, 0, sizeof(near1_cnt));
        std::memset(near_cnt, 0, sizeof(near_cnt));
        std::memset(same_adj, 0, sizeof(same_adj));
        tot_adj8[0] = tot_adj8[1] = 0;
        tot_iso[0] = tot_iso[1] = 0;
        tot_center_w[0] = tot_center_w[1] = 0;

        std::memset(line_bits, 0, sizeof(line_bits));
        std::memset(four_cell_cnt, 0, sizeof(four_cell_cnt));
        std::memset(b4_blk_cnt, 0, sizeof(b4_blk_cnt));
        std::memset(four_cell_bits, 0, sizeof(four_cell_bits));

        tot_live4_cells[0] = tot_live4_cells[1] = 0;
        tot_live4_win[0] = tot_live4_win[1] = 0;
        tot_b4_win[0] = tot_b4_win[1] = 0;
        tot_b4_multi_blk[0] = tot_b4_multi_blk[1] = 0;
        tot_c3[0] = tot_c3[1] = 0;
        tot_open3[0] = tot_open3[1] = 0;
        tot_s3[0] = tot_s3[1] = 0;
        tot_c2[0] = tot_c2[1] = 0;
        tot_s2[0] = tot_s2[1] = 0;
        tot_c1[0] = tot_c1[1] = 0;
        zobrist_board = 0;
        std::memset(pat2x2, 0, sizeof(pat2x2));
        std::memset(pat_plus, 0, sizeof(pat_plus));
        std::memset(pat_diag, 0, sizeof(pat_diag));
        acc_2d_e = 0;
        acc_2d_l = 0;

        on_board_black = 0;
        on_board_white = 0;
        empty_count = nn;

        for (int i = 0; i < nn; ++i) {
            if (brd[i] == BLACK) {
                ++on_board_black;
                --empty_count;
                board[i] = BLACK;
                zobrist_board ^= get_zobrist().piece[i][0];
                add_near_and_adj(i, BLACK);
                for (int a = 0; a < 4; ++a) {
                    int lid = cell_line_id[i][a];
                    if (lid >= 0) line_bits[lid][0] |= (1u << cell_line_pos[i][a]);
                }
            } else if (brd[i] == WHITE) {
                ++on_board_white;
                --empty_count;
                board[i] = WHITE;
                zobrist_board ^= get_zobrist().piece[i][1];
                add_near_and_adj(i, WHITE);
                for (int a = 0; a < 4; ++a) {
                    int lid = cell_line_id[i][a];
                    if (lid >= 0) line_bits[lid][1] |= (1u << cell_line_pos[i][a]);
                }
            }
        }
        for (int lid = 0; lid < num_lines; ++lid) {
            int len = line_len[lid];
            uint32_t b0 = line_bits[lid][0];
            uint32_t b1 = line_bits[lid][1];
            if ((b0 | b1) == 0) continue;
            for (int i = 0; i <= len - 5; ++i) {
                uint32_t m0 = (b0 >> i) & 0x1Fu;
                uint32_t m1 = (b1 >> i) & 0x1Fu;
                if (m0 | m1) apply_window<+1>(lid, i, m0, m1);
            }
        }

        to_play = tp;
        phase = ph;
        reserve_black = rb;
        reserve_white = rw;
        last_place_idx = lpi;
        last_removed_cell = -1;
        candidate_lines_mask = cmask;
        is_bonus_move = bonus;
        chain_length = clen;
        total_captures = 0;
        ply = p_ply;
        done = false;
        winner = EMPTY;
    }

    inline uint64_t hash() const {
        const auto& z = get_zobrist();
        uint64_t h = zobrist_board;
        if (to_play == WHITE) h ^= z.side_white;
        h ^= z.phase[phase];
        h ^= z.res_b[std::min(255, std::max(0, reserve_black))];
        h ^= z.res_w[std::min(255, std::max(0, reserve_white))];
        if (is_bonus_move) h ^= z.bonus_move;
        if (phase == PHASE_CHOOSE_LINE) {
            h ^= z.last_place[last_place_idx + 1];
            h ^= z.cand_mask_lo[candidate_lines_mask & 1023u];
            h ^= z.cand_mask_hi[(candidate_lines_mask >> 10) & 1023u];
        }
        return h;
    }

    inline bool is_legal_move(int act) const {
        if (done || act < 0) return false;
        if (phase == PHASE_PLACE) {
            return act < nn && board[act] == EMPTY && get_reserve(to_play) > 0;
        }
        if (phase == PHASE_CHOOSE_LINE) {
            int lidx = act - nn;
            return lidx >= 0 && lidx < NUM_LINE_ACTIONS && ((candidate_lines_mask >> lidx) & 1u);
        }
        if (phase == PHASE_REMOVE) {
            return act < nn && board[act] == -to_play;
        }
        return false;
    }

    inline int count_dir(int r, int c, int dr, int dc, int color) const {
        int cnt = 0;
        int rr = r + dr;
        int cc = c + dc;
        while (rr >= 0 && rr < n && cc >= 0 && cc < n && board[rr * n + cc] == color) {
            ++cnt;
            rr += dr;
            cc += dc;
        }
        return cnt;
    }

    void resolve_line_internal(int line_idx, UndoInfo& u) {
        int me = to_play;
        int opp = -me;
        int axis = line_idx / 5;
        int offset = line_idx % 5;
        int dr = AXES[axis][0];
        int dc = AXES[axis][1];
        int r0 = last_place_idx / n;
        int c0 = last_place_idx % n;

        for (int k = 0; k < 5; ++k) {
            int rr = r0 + (k - offset) * dr;
            int cc = c0 + (k - offset) * dc;
            u.cleared_cells[k] = static_cast<int16_t>(rr * n + cc);
        }
        u.cleared_color = static_cast<int8_t>(me);
        u.num_cleared = 5;

        clear_line_cells(u.cleared_cells, me);

        set_on_board(me, get_on_board(me) - 5);
        set_reserve(me, get_reserve(me) + 5);
        empty_count += 5;
        candidate_lines_mask = 0;
        ++total_captures;

        if (get_on_board(opp) > 0) {
            phase = PHASE_REMOVE;
        } else {
            int opp_res = get_reserve(opp);
            if (opp_res > 0) set_reserve(opp, opp_res - 1);
            if (get_on_board(opp) + get_reserve(opp) == 0) {
                done = true;
                winner = me;
            } else {
                phase = PHASE_PLACE;
                is_bonus_move = true;
                ++chain_length;
            }
        }
    }

    void make_move(int action, UndoInfo& u) {
        u.to_play = to_play;
        u.phase = phase;
        u.reserve_black = reserve_black;
        u.reserve_white = reserve_white;
        u.on_board_black = on_board_black;
        u.on_board_white = on_board_white;
        u.empty_count = empty_count;
        u.last_place_idx = last_place_idx;
        u.last_removed_cell = last_removed_cell;
        u.candidate_lines_mask = candidate_lines_mask;
        u.is_bonus_move = is_bonus_move;
        u.chain_length = chain_length;
        u.total_captures = total_captures;
        u.ply = ply;
        u.done = done;
        u.winner = winner;
        u.num_cleared = 0;
        u.placed_cell = -1;

        int me = to_play;
        int opp = -me;
        ++ply;

        if (phase == PHASE_PLACE) {
            u.action_type = 0;
            u.placed_cell = static_cast<int16_t>(action);
            u.placed_color = static_cast<int8_t>(me);
            set_cell(action, me);
            set_reserve(me, get_reserve(me) - 1);
            set_on_board(me, get_on_board(me) + 1);
            --empty_count;
            last_place_idx = action;

            int r = action / n;
            int c = action % n;
            uint32_t cmask = 0;
            int line_count = 0;
            int single_idx = -1;

            for (int axis = 0; axis < 4; ++axis) {
                int dr = AXES[axis][0];
                int dc = AXES[axis][1];
                int neg = count_dir(r, c, -dr, -dc, me);
                int pos = count_dir(r, c, dr, dc, me);
                if (neg + 1 + pos >= 5) {
                    int lo = std::max(0, 4 - pos);
                    int hi = std::min(4, neg);
                    for (int offset = lo; offset <= hi; ++offset) {
                        int idx = axis * 5 + offset;
                        cmask |= (1u << idx);
                        ++line_count;
                        single_idx = idx;
                    }
                }
            }

            if (cmask == 0) {
                candidate_lines_mask = 0;
                to_play = opp;
                phase = PHASE_PLACE;
                is_bonus_move = false;
                last_removed_cell = -1;
                chain_length = 0;
                if (get_reserve(opp) + get_on_board(opp) == 0) {
                    done = true;
                    winner = me;
                } else if (empty_count == 0) {
                    done = true;
                    if (reserve_black > reserve_white) winner = BLACK;
                    else if (reserve_white > reserve_black) winner = WHITE;
                    else winner = EMPTY;
                } else if (get_reserve(opp) == 0) {
                    done = true;
                    winner = me;
                }
            } else {
                candidate_lines_mask = cmask;
                if (line_count == 1) {
                    u.action_type = 1;
                    resolve_line_internal(single_idx, u);
                } else {
                    phase = PHASE_CHOOSE_LINE;
                }
            }
            return;
        }

        if (phase == PHASE_CHOOSE_LINE) {
            u.action_type = 2;
            resolve_line_internal(action - nn, u);
            return;
        }

        u.action_type = 3;
        u.cleared_cells[0] = static_cast<int16_t>(action);
        u.cleared_color = static_cast<int8_t>(opp);
        u.num_cleared = 1;
        clear_cell(action, opp);
        set_on_board(opp, get_on_board(opp) - 1);
        ++empty_count;
        if (get_on_board(opp) + get_reserve(opp) == 0) {
            done = true;
            winner = me;
        } else {
            phase = PHASE_PLACE;
            is_bonus_move = true;
            last_removed_cell = action;
            ++chain_length;
        }
    }

    void unmake_move(const UndoInfo& u) {
        if (u.action_type == 0) {
            clear_cell(u.placed_cell, u.placed_color);
        } else if (u.action_type == 1) {
            restore_line_cells(u.cleared_cells, u.cleared_color);
            clear_cell(u.placed_cell, u.placed_color);
        } else if (u.action_type == 2) {
            restore_line_cells(u.cleared_cells, u.cleared_color);
        } else if (u.action_type == 3) {
            set_cell(u.cleared_cells[0], u.cleared_color);
        }

        to_play = u.to_play;
        phase = u.phase;
        reserve_black = u.reserve_black;
        reserve_white = u.reserve_white;
        on_board_black = u.on_board_black;
        on_board_white = u.on_board_white;
        empty_count = u.empty_count;
        last_place_idx = u.last_place_idx;
        last_removed_cell = u.last_removed_cell;
        candidate_lines_mask = u.candidate_lines_mask;
        is_bonus_move = u.is_bonus_move;
        chain_length = u.chain_length;
        total_captures = u.total_captures;
        ply = u.ply;
        done = u.done;
        winner = u.winner;
    }

    inline int collect_four_cells(int ci, int* out) const {
        int cnt = 0;
        const uint64_t* bits = four_cell_bits[ci];
        for (int w = 0; w < 6; ++w) {
            uint64_t m = bits[w];
            while (m) {
                out[cnt++] = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
            }
        }
        return cnt;
    }

    inline int evaluate(const EvalWeights& /*w*/) const {
        int me = to_play;
        int opp = -me;
        int mi = color_idx(me);
        int oi = 1 - mi;

        int my_res = get_reserve(me);
        int opp_res = get_reserve(opp);
        int my_on = get_on_board(me);
        int opp_on = get_on_board(opp);
        int my_tot = my_res + my_on;
        int opp_tot = opp_res + opp_on;
        int init_sum = std::max(1, init_rb + init_rw);

        // Phase ph in [0, 256]: 0 = opening, 256 = endgame
        int res_sum = my_res + opp_res;
        int ph = 256 - (256 * std::min(res_sum, init_sum)) / init_sum;
        int w_e = 256 - ph;
        int w_l = ph;

        // Trigger endgame detonation when either side gets close to reserve exhaustion!
        int min_res = std::min(my_res, opp_res);
        int det_thresh = std::max(7, init_rb / 4);  // 10 on 15x15 (40v40), 7 on 9x9 (20v20)
        int eg_ramp = (min_res >= det_thresh) ? 0 : ((det_thresh - min_res) * 256) / det_thresh;
        // Blend ph and eg_ramp so detonation is SHARP once min_res < det_thresh
        int eff_eg = std::max(ph, eg_ramp);
        int eff_ea = 256 - eff_eg;

        // 1. FORTRESS-HOARD MATERIAL vs BOARD CAPITAL:
        //    Early/Midgame: 1 board stone (+145) >> 1 total stone (+32), so early 1-capture (-2 board, +1 tot = -258) is REFUSED!
        //    Endgame (min_res < det_thresh): tot_diff (+240) >> on_board (+24), unleashing massive capture chains!
        int tot_w = (32 * eff_ea + 240 * eff_eg) >> 8;
        int ob_w  = (145 * eff_ea + 24 * eff_eg) >> 8;
        int score = (my_tot - opp_tot) * tot_w + (my_on - opp_on) * ob_w;

        // Extra quadratic board-deficit penalty in early/midgame (never empty your own board!)
        if (my_res > det_thresh && opp_on > my_on + 1) {
            int def = opp_on - my_on - 1;
            score -= (def * 42 * eff_ea) >> 8;
        }
        if (opp_res > det_thresh && my_on > opp_on + 1) {
            int def = my_on - opp_on - 1;
            score += (def * 42 * eff_ea) >> 8;
        }

        // 2. O(1) Texel-tuned 2D Fortress Pattern LUTs (2x2 + Plus5 + Diag5)
        int pat2d = (acc_2d_e * w_e + acc_2d_l * w_l) >> 8;
        if (me == WHITE) pat2d = -pat2d;
        score += (pat2d * 270) >> 8;

        // 3. Center control (keeps 2D fortress anchored in center!)
        score += ((tot_center_w[mi] - tot_center_w[oi]) * 8 * w_e) >> 8;

        // 4. Concave starvation risk & sudden-death shootout
        int my_l4 = tot_live4_cells[mi];
        int opp_l4 = tot_live4_cells[oi];
        int my_st = 760 / (my_res + 1);
        if (my_l4 > 0) my_st >>= 2;
        int opp_st = 760 / (opp_res + 1);
        if (opp_l4 > 0) opp_st >>= 2;
        score += (opp_st - my_st);

        if (my_res <= 4 && opp_l4 >= 2) score -= (5 - my_res) * 95;
        if (opp_res <= 4 && my_l4 >= 2) score += (5 - opp_res) * 95;

        // 5. Signed Global Reserve Parity (if no captures occur: my_res > opp_res WINS, my_res <= opp_res LOSES!)
        if (phase == PHASE_PLACE && !is_bonus_move) {
            int pv = (35 * eff_ea + 160 * eff_eg) >> 8;
            if (my_res > opp_res) score += pv;
            else score -= pv;
        }

        // Parity-driven tactical posture (v14):
        //   - Ahead on parity (my_res > opp_res): quiet game WINS -> amplify DEFENSE (1.45x opp threats)!
        //   - Behind on parity (my_res <= opp_res): quiet game LOSES -> amplify OFFENSE (1.35x my threats)!
        bool parity_ahead = (my_res > opp_res);
        int off_mul = parity_ahead ? 240 : 345;  // / 256
        int def_mul = parity_ahead ? 370 : 256;  // / 256

        // 6. ASYMMETRIC Live-4s (parity-posture modulated)
        int my_l4_w  = (((14 * eff_ea + 115 * eff_eg) >> 8) * off_mul) >> 8;
        int opp_l4_w = (((68 * eff_ea + 120 * eff_eg) >> 8) * def_mul) >> 8;
        score += my_l4 * my_l4_w - opp_l4 * opp_l4_w;
        if (opp_l4 >= 2) {
            score -= ((((150 * eff_ea + 250 * eff_eg) >> 8) * def_mul) >> 8);
        }
        if (my_l4 >= 1 && eff_eg >= 80) {
            score += (((120 * eff_eg) >> 8) * off_mul) >> 8;
        }
        score += ((tot_live4_win[mi] * off_mul - tot_live4_win[oi] * def_mul) * ((6 * eff_ea + 26 * eff_eg) >> 8)) >> 8;

        // 7. Latent Blocked-4 Chain Bombs + multi-blockers + detonator synergy
        int my_b4 = tot_b4_win[mi];
        int opp_b4 = tot_b4_win[oi];
        int b4_w = (14 * eff_ea + 28 * eff_eg) >> 8;
        score += ((my_b4 * off_mul - opp_b4 * def_mul) * b4_w) >> 8;
        score += ((tot_b4_multi_blk[mi] * off_mul - tot_b4_multi_blk[oi] * def_mul) * 20) >> 8;
        int my_det = (my_l4 > 0) ? std::min(my_b4, 8) : 0;
        int opp_det = (opp_l4 > 0) ? std::min(opp_b4, 8) : 0;
        score += (((my_det * off_mul - opp_det * def_mul) * 18) * eff_eg) >> 16;

        // 8. Clean & Semi 3s/2s (parity-posture modulated) + isolation
        // True Open-3 (.XXX.): 1 move from unstoppable Open-4 (.XXXX.)!
        int o3_w = (36 * eff_ea + 72 * eff_eg) >> 8;
        score += ((tot_open3[mi] * off_mul - tot_open3[oi] * def_mul) * o3_w) >> 8;
        score += ((tot_c3[mi] * off_mul - tot_c3[oi] * def_mul) * 10) >> 8;
        score += ((tot_s3[mi] * off_mul - tot_s3[oi] * def_mul) * 15) >> 8;
        score += (tot_c2[mi] - tot_c2[oi]) * 3;
        score += (tot_s2[mi] - tot_s2[oi]) * 3;
        score += (tot_iso[mi] - tot_iso[oi]) * (-26);

        // 9. Phase-gated remove/bonus/tempo (ZERO phantom bonus for early cashouts!)
        if (phase == PHASE_REMOVE) {
            score += (160 * eff_eg) >> 8;
        } else if (is_bonus_move) {
            score += (20 * eff_ea + 110 * eff_eg) >> 8;
        } else if (phase == PHASE_PLACE) {
            score += 45;
        }
        return score;
    }
};

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    uint64_t key_xor;
    uint64_t data;

    static inline uint64_t pack(int32_t score, int16_t best_move, int8_t depth, uint8_t flag) {
        uint64_t d = static_cast<uint32_t>(score);
        d |= (static_cast<uint64_t>(static_cast<uint16_t>(best_move)) << 32);
        d |= (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48);
        d |= (static_cast<uint64_t>(flag) << 56);
        return d;
    }

    inline bool probe(uint64_t key, int32_t& score, int16_t& best_move, int8_t& depth, uint8_t& flag) const {
        uint64_t d = data;
        uint64_t kx = key_xor;
        if ((kx ^ d) != key) return false;
        score = static_cast<int32_t>(static_cast<uint32_t>(d));
        best_move = static_cast<int16_t>(static_cast<uint16_t>(d >> 32));
        depth = static_cast<int8_t>(static_cast<uint8_t>(d >> 48));
        flag = static_cast<uint8_t>(d >> 56);
        return true;
    }

    inline void store(uint64_t key, int32_t score, int16_t best_move, int8_t depth, uint8_t flag) {
        uint64_t d = pack(score, best_move, depth, flag);
        key_xor = key ^ d;
        data = d;
    }
};

struct ScoredMove {
    int16_t move;
    int32_t score;
};

struct SearchWorker {
    int worker_id = 0;
    const EvalWeights* weights = nullptr;
    TTEntry* tt = nullptr;
    size_t tt_mask = 0;
    std::atomic<bool>* stop_flag = nullptr;
    std::chrono::steady_clock::time_point start_time;
    int time_limit_ms = 460;

    int32_t history[2][MAX_CELLS + NUM_LINE_ACTIONS]{};
    int16_t killers[MAX_PLY][2]{};
    int16_t countermove[MAX_CELLS + NUM_LINE_ACTIONS]{};
    uint8_t stamp_buf[MAX_CELLS]{};
    uint8_t cur_stamp = 0;

    int64_t nodes = 0;
    int best_move = -1;
    int best_score = 0;
    int completed_depth = 0;

    void clear_heuristics() {
        std::memset(history, 0, sizeof(history));
        std::memset(killers, -1, sizeof(killers));
        std::memset(countermove, -1, sizeof(countermove));
    }

    void age_heuristics() {
        std::memset(killers, -1, sizeof(killers));
        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < MAX_CELLS + NUM_LINE_ACTIONS; ++i) {
                history[c][i] >>= 2;
            }
        }
    }

    inline uint8_t next_stamp() {
        if (++cur_stamp == 0) {
            std::memset(stamp_buf, 0, sizeof(stamp_buf));
            cur_stamp = 1;
        }
        return cur_stamp;
    }

    inline bool check_time() {
        if ((nodes & 2047) == 0) {
            if (stop_flag->load(std::memory_order_relaxed)) return true;
            if (worker_id == 0) {
                auto now = std::chrono::steady_clock::now();
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
                if (ms >= time_limit_ms) {
                    stop_flag->store(true, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        return stop_flag->load(std::memory_order_relaxed);
    }

    // Fast O(1) 2D-fortress + tactical move scorer (~4x faster than v8 20-window loop!)
    inline int score_place_move(const FastBoard& b, int cell, int me) const {
        int mi = FastBoard::color_idx(me);
        int oi = 1 - mi;
        int my_res = b.get_reserve(me);
        int opp_res = b.get_reserve(-me);
        int init_sum = std::max(1, b.init_rb + b.init_rw);
        int ph = 256 - (256 * std::min(my_res + opp_res, init_sum)) / init_sum;

        int score = 0;

        // 0. Bonus-move re-occupation of the just-removed opponent fortress anchor!
        if (b.is_bonus_move && cell == b.last_removed_cell) {
            score += 2800;
        }

        // 1. Immediate 5-in-a-row / blocking opp live-4 (O(1) via incremental four_cell_cnt!)
        if (b.four_cell_cnt[cell][mi] > 0) {
            score += (my_res <= 6 || opp_res <= 5 || b.is_bonus_move || ph >= 140) ? 45000 : 200;
        }
        if (b.four_cell_cnt[cell][oi] > 0) {
            score += (opp_res <= 6 || b.four_cell_cnt[cell][oi] >= 2) ? 28000 : 12000;
        }

        // 2. Exact O(1) 2D Fortress Pattern delta (2x2 + Plus5 + Diag5)!
        score += b.peek_2x2_delta(cell, me, ph) * 6;

        // 3. Fast 4-axis bit-shift run check (no 5-window loop!)
        int r = cell / b.n, c = cell % b.n;
        for (int a = 0; a < 4; ++a) {
            int lid = b.cell_line_id[cell][a];
            if (lid < 0) continue;
            int pos = b.cell_line_pos[cell][a];
            uint32_t mb = b.line_bits[lid][mi];
            uint32_t ob = b.line_bits[lid][oi];
            // Check 3-in-a-row / 2-in-a-row in immediate +-2 neighborhood
            int sh = (pos >= 2) ? (pos - 2) : 0;
            uint32_t m5 = (mb >> sh) & 0x1Fu;
            uint32_t o5 = (ob >> sh) & 0x1Fu;
            int mc = POPCNT5[m5];
            int oc = POPCNT5[o5];
            if (oc == 0) {
                if (mc == 3) score += (ph >= 96) ? 380 : 110;
                else if (mc == 2) score += 85;
            } else if (oc == 1 && mc == 3) {
                score += 180;  // creates blocked-4 bomb
            }
            if (mc == 0 && oc == 3) score += (o5 == 0x0Eu || o5 == 0x1Cu || o5 == 0x07u) ? 950 : 140;
            else if (mc == 1 && oc == 3) score += 110;
        }

        return score + b.center_w[cell] * 5 + b.near1_cnt[cell] * 6;
    }

    // Exact 5-window remove scorer: prioritizes chain detonation + destroying opp's gapped/contiguous live-4s!
    inline int score_remove_move(const FastBoard& b, int cell, int me) const {
        int mi = FastBoard::color_idx(me);
        int oi = 1 - mi;
        int opp_res = b.get_reserve(-me);
        int score = 0;

        // 1. INSTANT CHAIN DETONATOR: enemy stone blocking our blocked-4 bombs!
        int blk_cnt = b.b4_blk_cnt[cell][mi];
        if (blk_cnt >= 2) score += 50000 + blk_cnt * 14000;
        else if (blk_cnt == 1) score += 26000;

        // 2. Exact 5-window destruction of opponent's live-4s, blocked-4 bombs, and semi-3s!
        int opp_l4_kill_w = (opp_res <= 4) ? 18000 : 7500;
        for (int a = 0; a < 4; ++a) {
            int lid = b.cell_line_id[cell][a];
            if (lid < 0) continue;
            int pos = b.cell_line_pos[cell][a];
            int len = b.line_len[lid];
            int lo = (pos > 4) ? (pos - 4) : 0;
            int hi = (pos < len - 5) ? pos : (len - 5);
            uint32_t mb = b.line_bits[lid][mi];
            uint32_t ob = b.line_bits[lid][oi];

            for (int i = lo; i <= hi; ++i) {
                int oc = POPCNT5[(ob >> i) & 0x1Fu];
                int mc = POPCNT5[(mb >> i) & 0x1Fu];
                if (mc == 0) {
                    if (oc == 4) score += opp_l4_kill_w;  // destroys opp LIVE-4 (contiguous OR gapped!)
                    else if (oc == 3) score += 900;
                    else if (oc == 2) score += 120;
                } else if (mc == 1) {
                    if (oc == 4) score += 3200;  // destroys opp Blocked-4 Chain Bomb!
                    else if (oc == 3) score += 650;
                }
                // Also reward unblocking our own clean-3 -> live-3 / semi-3 -> clean-3!
                if (oc == 1 && mc == 3) score += 1200;
            }
        }
        return score + b.center_w[cell] * 4;
    }

    int generate_moves(
        const FastBoard& b,
        int ply,
        int depth,
        bool is_root,
        int tt_move,
        int prev_move,
        int max_moves,
        ScoredMove* out
    ) {
        int cnt = 0;
        int me = b.to_play;
        int opp = -me;
        int mi = FastBoard::color_idx(me);
        int oi = 1 - mi;

        if (b.phase == PHASE_CHOOSE_LINE) {
            uint32_t mask = b.candidate_lines_mask;
            while (mask) {
                int lidx = __builtin_ctz(mask);
                mask &= mask - 1;
                int act = b.nn + lidx;
                if (act == tt_move) continue;
                out[cnt++] = {static_cast<int16_t>(act), 100};
            }
            return cnt;
        }

        if (b.phase == PHASE_REMOVE) {
            for (int i = 0; i < b.nn; ++i) {
                if (b.board[i] == opp && i != tt_move) {
                    out[cnt++] = {static_cast<int16_t>(i), score_remove_move(b, i, me)};
                }
            }
            if (cnt > max_moves) {
                std::nth_element(out, out + max_moves, out + cnt, [](const ScoredMove& a, const ScoredMove& c) {
                    return a.score > c.score;
                });
                cnt = max_moves;
            }
            std::sort(out, out + cnt, [](const ScoredMove& a, const ScoredMove& c) {
                return a.score > c.score;
            });
            return cnt;
        }

        int my_res = b.get_reserve(me);
        int opp_res = b.get_reserve(opp);
        if (my_res <= 0) return 0;

        if (b.on_board_black == 0 && b.on_board_white == 0) {
            int mid = (b.n / 2) * b.n + (b.n / 2);
            if (mid != tt_move) {
                out[0] = {static_cast<int16_t>(mid), 1000000};
                return 1;
            }
            return 0;
        }

        if (!is_root && my_res == 1 && b.tot_live4_cells[mi] > 0) {
            int tmp[MAX_CELLS];
            int nf = b.collect_four_cells(mi, tmp);
            for (int i = 0; i < nf; ++i) {
                int cell = tmp[i];
                if (cell == tt_move) continue;
                out[cnt++] = {static_cast<int16_t>(cell), 5000000 + score_place_move(b, cell, me)};
            }
            if (cnt > 1) {
                std::sort(out, out + cnt, [](const ScoredMove& a, const ScoredMove& c) {
                    return a.score > c.score;
                });
            }
            return cnt;
        }

        int tmp_mf[MAX_CELLS], tmp_of[MAX_CELLS];
        int nmf = b.collect_four_cells(mi, tmp_mf);
        int nof = b.collect_four_cells(oi, tmp_of);

        uint8_t st = next_stamp();
        if (tt_move >= 0 && tt_move < b.nn) stamp_buf[tt_move] = st;

        int cm = (prev_move >= 0 && prev_move < MAX_CELLS + NUM_LINE_ACTIONS) ? countermove[prev_move] : -1;
        int forced_cnt = 0;

        auto push_move = [&](int cell, int bonus, bool keep_always) {
            if (cell < 0 || cell >= b.nn || b.board[cell] != EMPTY) return;
            if (stamp_buf[cell] == st) return;
            stamp_buf[cell] = st;
            int sc = bonus + score_place_move(b, cell, me);
            if (ply < MAX_PLY && (cell == killers[ply][0] || cell == killers[ply][1])) sc += 3000;
            if (cell == cm) sc += 2000;
            sc += std::min(3000, history[mi][cell] >> 4);
            out[cnt++] = {static_cast<int16_t>(cell), sc};
            if (keep_always) ++forced_cnt;
        };

        bool cap_urgent = (my_res <= 5 || opp_res <= 4 || b.is_bonus_move);
        bool blk_urgent = (opp_res <= 5 && nof <= 2);
        int cap_bonus = cap_urgent ? 400000 : 1200;
        int blk_bonus = blk_urgent ? 300000 : 1200;
        for (int i = 0; i < nmf; ++i) push_move(tmp_mf[i], cap_bonus, cap_urgent && i < 3);
        for (int i = 0; i < nof; ++i) push_move(tmp_of[i], blk_bonus, blk_urgent && i < 2);

        const uint8_t* near_arr = (depth <= 2 && !is_root) ? b.near1_cnt : b.near_cnt;
        for (int i = 0; i < b.nn; ++i) {
            if (b.board[i] == EMPTY && near_arr[i] > 0 && stamp_buf[i] != st) {
                push_move(i, 0, false);
            }
        }

        if (cnt == 0 && tt_move < 0) {
            for (int i = 0; i < b.nn; ++i) {
                if (b.board[i] == EMPTY) {
                    out[cnt++] = {static_cast<int16_t>(i), b.center_w[i]};
                    if (cnt >= max_moves) break;
                }
            }
        }

        int keep = std::min(cnt, std::max(max_moves, std::min(forced_cnt, max_moves + 2)));
        if (cnt > keep) {
            std::nth_element(out, out + keep, out + cnt, [](const ScoredMove& a, const ScoredMove& c) {
                return a.score > c.score;
            });
            cnt = keep;
        }
        std::sort(out, out + cnt, [](const ScoredMove& a, const ScoredMove& c) {
            return a.score > c.score;
        });
        return cnt;
    }

    int qsearch(FastBoard& b, int alpha, int beta, int ply, int qs_depth) {
        ++nodes;
        if (check_time()) return 0;

        if (b.done) {
            if (b.winner == EMPTY) return 0;
            return (b.winner == b.to_play) ? (WIN_SCORE - ply) : (-WIN_SCORE + ply);
        }
        if (ply >= MAX_PLY - 2) {
            return b.evaluate(*weights);
        }

        int cur_tp = b.to_play;

        if (b.phase == PHASE_CHOOSE_LINE) {
            ScoredMove moves[NUM_LINE_ACTIONS];
            int n_moves = generate_moves(b, ply, 0, false, -1, -1, 2, moves);
            int best = -INF_SCORE;
            UndoInfo u;
            for (int i = 0; i < n_moves; ++i) {
                b.make_move(moves[i].move, u);
                int sc = (b.to_play == cur_tp)
                    ? qsearch(b, alpha, beta, ply + 1, qs_depth)
                    : -qsearch(b, -beta, -alpha, ply + 1, qs_depth);
                b.unmake_move(u);
                if (stop_flag->load(std::memory_order_relaxed)) return 0;
                if (sc > best) best = sc;
                if (sc > alpha) alpha = sc;
                if (alpha >= beta) break;
            }
            return best;
        }

        if (b.phase == PHASE_REMOVE) {
            int rem_limit = (qs_depth >= 2) ? 2 : 1;
            ScoredMove moves[MAX_CELLS];
            int n_moves = generate_moves(b, ply, 0, false, -1, -1, rem_limit, moves);
            int best = -INF_SCORE;
            UndoInfo u;
            for (int i = 0; i < n_moves; ++i) {
                b.make_move(moves[i].move, u);
                int sc = (b.to_play == cur_tp)
                    ? qsearch(b, alpha, beta, ply + 1, qs_depth)
                    : -qsearch(b, -beta, -alpha, ply + 1, qs_depth);
                b.unmake_move(u);
                if (stop_flag->load(std::memory_order_relaxed)) return 0;
                if (sc > best) best = sc;
                if (sc > alpha) alpha = sc;
                if (alpha >= beta) break;
            }
            return best;
        }

        int stand_pat = b.evaluate(*weights);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;

        if (qs_depth <= 0 || b.get_reserve(cur_tp) <= 0) {
            return stand_pat;
        }

        int mi = FastBoard::color_idx(cur_tp);
        if (b.tot_live4_cells[mi] == 0) {
            return stand_pat;
        }

        int my_res = b.get_reserve(cur_tp);
        int opp_res = b.get_reserve(-cur_tp);
        if (!b.is_bonus_move && my_res > 6 && opp_res > 5 && b.tot_live4_cells[mi] < 2) {
            return stand_pat;
        }

        int cap_cells[MAX_CELLS];
        int n_cap = b.collect_four_cells(mi, cap_cells);
        if (n_cap > 2) n_cap = 2;
        int best = stand_pat;
        UndoInfo u;
        for (int i = 0; i < n_cap; ++i) {
            b.make_move(cap_cells[i], u);
            int sc = (b.to_play == cur_tp)
                ? qsearch(b, alpha, beta, ply + 1, qs_depth - 1)
                : -qsearch(b, -beta, -alpha, ply + 1, qs_depth - 1);
            b.unmake_move(u);
            if (stop_flag->load(std::memory_order_relaxed)) return 0;
            if (sc > best) best = sc;
            if (sc > alpha) alpha = sc;
            if (alpha >= beta) break;
        }
        return best;
    }

    int negamax(
        FastBoard& b,
        int depth,
        int alpha,
        int beta,
        int ply,
        bool is_root,
        bool allow_null,
        int prev_move
    ) {
        ++nodes;
        if (!is_root && check_time()) return 0;

        if (b.done) {
            if (b.winner == EMPTY) return 0;
            return (b.winner == b.to_play) ? (WIN_SCORE - ply) : (-WIN_SCORE + ply);
        }
        if (ply >= MAX_PLY - 2) {
            return b.evaluate(*weights);
        }
        if (depth <= 0) {
            int qd = (b.get_reserve(b.to_play) <= 5 || b.get_reserve(-b.to_play) <= 5) ? 4 : 2;
            return qsearch(b, alpha, beta, ply, qd);
        }

        bool is_pv = (beta - alpha > 1);
        uint64_t key = b.hash();
        TTEntry& tte = tt[key & tt_mask];
        int tt_move = -1;
        {
            int32_t ts;
            int16_t tm;
            int8_t td;
            uint8_t tf;
            if (tte.probe(key, ts, tm, td, tf)) {
                tt_move = tm;
                if (!is_root && !is_pv && td >= depth) {
                    int tt_sc = ts;
                    if (tt_sc > WIN_SCORE - 1000) tt_sc -= ply;
                    else if (tt_sc < -WIN_SCORE + 1000) tt_sc += ply;
                    if (tf == TT_EXACT) return tt_sc;
                    if (tf == TT_LOWER && tt_sc >= beta) return tt_sc;
                    if (tf == TT_UPPER && tt_sc <= alpha) return tt_sc;
                }
            }
        }

        int cur_tp = b.to_play;
        int mi = FastBoard::color_idx(cur_tp);
        int my_res = b.get_reserve(cur_tp);
        int opp_res = b.get_reserve(-cur_tp);
        int oi = 1 - mi;
        bool quiet_pos = (b.phase == PHASE_PLACE && !b.is_bonus_move &&
                          my_res >= 5 && opp_res >= 5 &&
                          b.tot_live4_cells[mi] == 0 && b.tot_live4_cells[oi] == 0);

        int static_eval = 0;
        bool has_static = false;

        // Sound Reverse Futility Pruning (only when neither side has a live-4!)
        if (!is_root && !is_pv && quiet_pos && depth <= 3) {
            static_eval = b.evaluate(*weights);
            has_static = true;
            if (static_eval - 220 * depth >= beta) {
                return static_eval;
            }
        }
        // Note: Null Move Pruning is DISABLED in CaptureGomoku because passing without spending
        // a reserve illegally flips reserve parity and causes parity hallucinations!

        int orig_alpha = alpha;
        int best_m = -1;
        int best_sc = -INF_SCORE;
        int moves_searched = 0;
        UndoInfo u;
        const auto& lmr_tbl = get_lmr().table;

        auto search_action = [&](int act, int move_idx, int move_score) -> bool {
            if (!is_root && !is_pv && quiet_pos && depth <= 2 && move_score < 200000) {
                int lmp_limit = (depth == 1) ? 9 : 13;
                if (move_idx >= lmp_limit) return false;
            }

            b.make_move(act, u);

            int next_depth;
            if (u.phase == PHASE_CHOOSE_LINE) {
                next_depth = depth;
            } else if (u.phase == PHASE_REMOVE) {
                next_depth = (u.chain_length == 0 || (u.chain_length <= 3 && (my_res <= 8 || opp_res <= 8))) ? depth : (depth - 1);
            } else if (b.to_play == cur_tp) {
                next_depth = (b.phase != PHASE_PLACE && u.chain_length == 0) ? depth : (depth - 1);
            } else {
                next_depth = depth - 1;
            }

            if (!is_root && !is_pv && quiet_pos && depth == 1 && move_idx >= 3 &&
                move_score < 200000 && b.to_play != cur_tp) {
                if (!has_static) {
                    static_eval = b.evaluate(*weights);
                    has_static = true;
                }
                if (static_eval + 280 <= alpha) {
                    b.unmake_move(u);
                    return false;
                }
            }

            int lmr = 0;
            if (!is_root && u.phase == PHASE_PLACE && b.to_play != cur_tp &&
                depth >= 3 && move_idx >= 3 && move_score < 200000) {
                lmr = lmr_tbl[std::min(31, depth)][std::min(63, move_idx)];
            }

            int sc;
            bool same_side = (b.to_play == cur_tp);

            if (moves_searched == 0) {
                sc = same_side
                    ? negamax(b, next_depth, alpha, beta, ply + 1, false, true, act)
                    : -negamax(b, next_depth, -beta, -alpha, ply + 1, false, true, act);
            } else {
                int search_d = std::max(0, next_depth - lmr);
                if (same_side) {
                    sc = negamax(b, search_d, alpha, alpha + 1, ply + 1, false, true, act);
                    if (!stop_flag->load(std::memory_order_relaxed) && sc > alpha && (lmr > 0 || sc < beta)) {
                        sc = negamax(b, next_depth, alpha, beta, ply + 1, false, true, act);
                    }
                } else {
                    sc = -negamax(b, search_d, -alpha - 1, -alpha, ply + 1, false, true, act);
                    if (!stop_flag->load(std::memory_order_relaxed) && sc > alpha && (lmr > 0 || sc < beta)) {
                        sc = -negamax(b, next_depth, -beta, -alpha, ply + 1, false, true, act);
                    }
                }
            }

            b.unmake_move(u);
            ++moves_searched;
            if (stop_flag->load(std::memory_order_relaxed)) return true;

            if (sc > best_sc) {
                best_sc = sc;
                best_m = act;
            }
            if (sc > alpha) {
                alpha = sc;
                if (alpha >= beta) {
                    if (u.phase == PHASE_PLACE && ply < MAX_PLY) {
                        if (killers[ply][0] != act) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = static_cast<int16_t>(act);
                        }
                        if (prev_move >= 0 && prev_move < MAX_CELLS + NUM_LINE_ACTIONS) {
                            countermove[prev_move] = static_cast<int16_t>(act);
                        }
                        history[mi][act] += depth * depth;
                        if (history[mi][act] > 100000) history[mi][act] >>= 1;
                    }
                    return true;
                }
            }
            return false;
        };

        int used_tt_move = -1;
        if (tt_move >= 0 && b.is_legal_move(tt_move)) {
            used_tt_move = tt_move;
            bool cutoff = search_action(tt_move, 0, 20000000);
            if (stop_flag->load(std::memory_order_relaxed)) return 0;
            if (cutoff) goto store_tt;
        }

        {
            int max_moves;
            if (b.phase == PHASE_CHOOSE_LINE) {
                max_moves = NUM_LINE_ACTIONS;
            } else if (b.phase == PHASE_REMOVE) {
                max_moves = is_root ? 24 : (depth >= 4 ? 7 : (depth >= 2 ? 5 : 3));
            } else if (b.is_bonus_move && !is_root) {
                max_moves = (depth >= 3) ? 8 : 5;
            } else {
                if (is_root) max_moves = 32;
                else if (depth >= 5) max_moves = 16;
                else if (depth >= 3) max_moves = 13;
                else if (depth == 2) max_moves = 10;
                else max_moves = 8;
            }

            ScoredMove moves[MAX_CELLS];
            int n_moves = generate_moves(b, ply, depth, is_root, used_tt_move, prev_move, max_moves, moves);
            if (n_moves == 0 && moves_searched == 0) {
                return -WIN_SCORE + ply;
            }

            for (int i = 0; i < n_moves; ++i) {
                int idx = moves_searched;
                bool cutoff = search_action(moves[i].move, idx, moves[i].score);
                if (stop_flag->load(std::memory_order_relaxed)) return 0;
                if (cutoff) break;
            }
        }

    store_tt:
        if (!stop_flag->load(std::memory_order_relaxed) && best_m >= 0) {
            int store_sc = best_sc;
            if (store_sc > WIN_SCORE - 1000) store_sc += ply;
            else if (store_sc < -WIN_SCORE + 1000) store_sc -= ply;
            uint8_t flag = TT_EXACT;
            if (best_sc <= orig_alpha) flag = TT_UPPER;
            else if (best_sc >= beta) flag = TT_LOWER;

            int32_t old_s;
            int16_t old_m;
            int8_t old_d;
            uint8_t old_f;
            bool hit = tte.probe(key, old_s, old_m, old_d, old_f);
            if (!hit || depth >= old_d || flag == TT_EXACT) {
                tte.store(key, store_sc, static_cast<int16_t>(best_m), static_cast<int8_t>(depth), flag);
            }
        }
        return best_sc;
    }

    void run_id(FastBoard b, int initial_best) {
        nodes = 0;
        best_move = initial_best;
        best_score = 0;
        completed_depth = 0;
        age_heuristics();

        int start_d = (worker_id == 0) ? 1 : 2;
        for (int depth = start_d; depth <= 32; ++depth) {
            int sc;
            if (depth <= 2) {
                sc = negamax(b, depth, -INF_SCORE, INF_SCORE, 0, true, false, -1);
            } else {
                int delta = (worker_id == 0) ? 85 : 130;
                int a = std::max(-INF_SCORE, best_score - delta);
                int be = std::min(INF_SCORE, best_score + delta);
                sc = negamax(b, depth, a, be, 0, true, false, -1);
                if (!stop_flag->load(std::memory_order_relaxed) && (sc <= a || sc >= be)) {
                    sc = negamax(b, depth, -INF_SCORE, INF_SCORE, 0, true, false, -1);
                }
            }

            if (stop_flag->load(std::memory_order_relaxed)) break;

            uint64_t key = b.hash();
            int32_t ts;
            int16_t tm;
            int8_t td;
            uint8_t tf;
            if (tt[key & tt_mask].probe(key, ts, tm, td, tf) && tm >= 0 && b.is_legal_move(tm)) {
                best_move = tm;
            }
            best_score = sc;
            completed_depth = depth;

            if (worker_id == 0) {
                if (std::abs(best_score) > WIN_SCORE - 500) {
                    stop_flag->store(true, std::memory_order_relaxed);
                    break;
                }
                auto now = std::chrono::steady_clock::now();
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
                if (elapsed * 100 >= time_limit_ms * 70) {
                    stop_flag->store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }
};

class SearchEngine {
public:
    static constexpr size_t TT_SIZE = 1u << 21;  // 2M entries = 32 MB
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    static constexpr int NUM_THREADS = 2;

    EvalWeights weights;
    std::vector<TTEntry> tt;
    SearchWorker workers[NUM_THREADS];
    std::atomic<bool> stop_flag{false};

    SearchEngine() : tt(TT_SIZE) {
        for (int t = 0; t < NUM_THREADS; ++t) {
            workers[t].worker_id = t;
            workers[t].weights = &weights;
            workers[t].tt = tt.data();
            workers[t].tt_mask = TT_MASK;
            workers[t].stop_flag = &stop_flag;
        }
        clear();
    }

    void clear() {
        std::memset(tt.data(), 0, tt.size() * sizeof(TTEntry));
        for (int t = 0; t < NUM_THREADS; ++t) {
            workers[t].clear_heuristics();
        }
    }

    int search(
        FastBoard& b,
        int limit_ms,
        int64_t& out_nodes,
        int& out_depth,
        int& out_score
    ) {
        auto t0 = std::chrono::steady_clock::now();
        int eff_limit = std::max(1, limit_ms);

        if (b.phase == PHASE_PLACE && b.on_board_black == 0 && b.on_board_white == 0) {
            out_nodes = 1;
            out_depth = 1;
            out_score = 0;
            return (b.n / 2) * b.n + (b.n / 2);
        }

        ScoredMove root_moves[MAX_CELLS];
        int n_root = workers[0].generate_moves(b, 0, 1, true, -1, -1, 32, root_moves);
        if (n_root <= 0) {
            out_nodes = 1;
            out_depth = 0;
            out_score = -WIN_SCORE;
            return 0;
        }
        if (n_root == 1) {
            out_nodes = 1;
            out_depth = 1;
            out_score = 0;
            return root_moves[0].move;
        }

        stop_flag.store(false, std::memory_order_relaxed);
        for (int t = 0; t < NUM_THREADS; ++t) {
            workers[t].start_time = t0;
            workers[t].time_limit_ms = eff_limit;
        }

        int init_best = root_moves[0].move;
        std::thread helper(&SearchWorker::run_id, &workers[1], b, init_best);
        workers[0].run_id(b, init_best);
        stop_flag.store(true, std::memory_order_relaxed);
        helper.join();

        out_nodes = workers[0].nodes + workers[1].nodes;
        if (workers[1].completed_depth > workers[0].completed_depth && b.is_legal_move(workers[1].best_move)) {
            out_depth = workers[1].completed_depth;
            out_score = workers[1].best_score;
            return workers[1].best_move;
        }
        out_depth = workers[0].completed_depth;
        out_score = workers[0].best_score;
        return workers[0].best_move;
    }
};

}  // namespace cge
