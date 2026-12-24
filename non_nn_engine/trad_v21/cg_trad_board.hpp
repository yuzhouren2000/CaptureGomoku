#pragma once

// Standalone Pure C++17 Zero-NN Bitboard for CaptureGomoku (TradBoard)
// 100% rule-exact, supports O(1) incremental 2D self-play pattern tables (zero NN!).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "cg_trad_shape_tables.hpp"
#include "trad_texel_weights.hpp"


namespace cge_trad {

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
        uint64_t s = 0x20261224DEADBEEFULL;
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

inline const ShapeLUT& get_texel_lut() {
    static const ShapeLUT lut = []() {
        ShapeLUT t;
        t.load_from_canon(TEXEL_SHAPE_W_E, TEXEL_SHAPE_W_L);
        return t;
    }();
    return lut;
}

inline const Zobrist& get_zobrist() {
    static const Zobrist z;
    return z;
}

struct LMRTable {
    int8_t table[32][64]{};
    LMRTable() {
        for (int d = 1; d < 32; ++d) {
            for (int m = 1; m < 64; ++m) {
                int r = static_cast<int>(0.85 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 1.85);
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

struct TradBoard {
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
    int tot_heavy[2]{};
    int tot_clump2x2[2]{};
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
    uint8_t cell_c3_cnt[MAX_CELLS][2]{};
    uint8_t cell_c2_cnt[MAX_CELLS][2]{};
    uint8_t b4_blk_cnt[MAX_CELLS][2]{};
    uint64_t four_cell_bits[2][6]{};
    uint64_t stone_bits[2][6]{};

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
    uint8_t s_2x2[MAX_CELLS]{};
    uint8_t s_p5[MAX_CELLS]{};
    uint8_t s_d5[MAX_CELLS]{};
    uint16_t s_p6[MAX_LINES][MAX_N]{};
    int32_t acc_sh_e = 0;
    int32_t acc_sh_l = 0;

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
                uint32_t em = (~m0) & 0x1Fu;
                int e1 = CTZ5[em];
                int e2 = CTZ5[em & (em - 1)];
                cell_c3_cnt[line_cells[lid][i + e1]][0] += DELTA;
                cell_c3_cnt[line_cells[lid][i + e2]][0] += DELTA;
            } else if (c0 == 2) {
                tot_c2[0] += DELTA;
                uint32_t em = (~m0) & 0x1Fu;
                int e1 = CTZ5[em]; em &= em - 1;
                int e2 = CTZ5[em]; em &= em - 1;
                int e3 = CTZ5[em];
                cell_c2_cnt[line_cells[lid][i + e1]][0] += DELTA;
                cell_c2_cnt[line_cells[lid][i + e2]][0] += DELTA;
                cell_c2_cnt[line_cells[lid][i + e3]][0] += DELTA;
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
                uint32_t em = (~m1) & 0x1Fu;
                int e1 = CTZ5[em];
                int e2 = CTZ5[em & (em - 1)];
                cell_c3_cnt[line_cells[lid][i + e1]][1] += DELTA;
                cell_c3_cnt[line_cells[lid][i + e2]][1] += DELTA;
            } else if (c1 == 2) {
                tot_c2[1] += DELTA;
                uint32_t em = (~m1) & 0x1Fu;
                int e1 = CTZ5[em]; em &= em - 1;
                int e2 = CTZ5[em]; em &= em - 1;
                int e3 = CTZ5[em];
                cell_c2_cnt[line_cells[lid][i + e1]][1] += DELTA;
                cell_c2_cnt[line_cells[lid][i + e2]][1] += DELTA;
                cell_c2_cnt[line_cells[lid][i + e3]][1] += DELTA;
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
                if (same_adj[nb] >= 2) ++tot_heavy[ci];
                ++same_adj[nb];
                ++deg;
            }
        }
        same_adj[idx] = deg;
        tot_adj8[ci] += 2 * deg;
        if (deg == 0) ++tot_iso[ci];
        if (deg > 2) tot_heavy[ci] += (deg - 2);

        // O(1) 2x2 solid clump check (at most 4 windows containing idx)
        int r = idx / n, c = idx % n;
        if (r > 0 && c > 0 && board[idx - n] == color && board[idx - 1] == color && board[idx - n - 1] == color) ++tot_clump2x2[ci];
        if (r > 0 && c + 1 < n && board[idx - n] == color && board[idx + 1] == color && board[idx - n + 1] == color) ++tot_clump2x2[ci];
        if (r + 1 < n && c > 0 && board[idx + n] == color && board[idx - 1] == color && board[idx + n - 1] == color) ++tot_clump2x2[ci];
        if (r + 1 < n && c + 1 < n && board[idx + n] == color && board[idx + 1] == color && board[idx + n + 1] == color) ++tot_clump2x2[ci];
    }

    inline void sub_near_and_adj(int idx, int color) {
        int ci = color_idx(color);
        const int16_t* n2 = near2[idx];
        int n2len = near2_len[idx];
        for (int k = 0; k < n2len; ++k) --near_cnt[n2[k]];

        // O(1) 2x2 solid clump removal (board[idx] is already EMPTY, check neighbors)
        int r = idx / n, c = idx % n;
        if (r > 0 && c > 0 && board[idx - n] == color && board[idx - 1] == color && board[idx - n - 1] == color) --tot_clump2x2[ci];
        if (r > 0 && c + 1 < n && board[idx - n] == color && board[idx + 1] == color && board[idx - n + 1] == color) --tot_clump2x2[ci];
        if (r + 1 < n && c > 0 && board[idx + n] == color && board[idx - 1] == color && board[idx + n - 1] == color) --tot_clump2x2[ci];
        if (r + 1 < n && c + 1 < n && board[idx + n] == color && board[idx + 1] == color && board[idx + n + 1] == color) --tot_clump2x2[ci];

        uint8_t deg = same_adj[idx];
        same_adj[idx] = 0;
        tot_adj8[ci] -= 2 * deg;
        if (deg == 0) --tot_iso[ci];
        if (deg > 2) tot_heavy[ci] -= (deg - 2);

        const int16_t* a8 = adj8[idx];
        int a8len = adj8_len[idx];
        for (int k = 0; k < a8len; ++k) {
            int nb = a8[k];
            --near1_cnt[nb];
            if (board[nb] == color) {
                --same_adj[nb];
                if (same_adj[nb] >= 2) --tot_heavy[ci];
                if (same_adj[nb] == 0) ++tot_iso[ci];
            }
        }
    }

    inline void update_shapes(int idx, int dv) {
        const ShapeLUT& t = get_texel_lut();
        int r = idx / n;
        int c = idx % n;
        int nm1 = n - 1;
        int nm2 = n - 2;

        // 2x2: (r,c)*1 + (r,c+1)*3 + (r+1,c)*9 + (r+1,c+1)*27
        auto u2 = [&](int p, int d) {
            uint8_t o = s_2x2[p];
            uint8_t nw = static_cast<uint8_t>(o + d);
            s_2x2[p] = nw;
            acc_sh_e += t.lut_2x2_e[nw] - t.lut_2x2_e[o];
            acc_sh_l += t.lut_2x2_l[nw] - t.lut_2x2_l[o];
        };
        if (r < nm1 && c < nm1) u2(idx, dv);
        if (r < nm1 && c > 0)   u2(idx - 1, dv * 3);
        if (r > 0 && c < nm1)   u2(idx - n, dv * 9);
        if (r > 0 && c > 0)     u2(idx - n - 1, dv * 27);

        // PLUS: center*1 + N(r-1,c)*3 + E(r,c+1)*9 + S(r+1,c)*27 + W(r,c-1)*81
        auto up = [&](int p, int d) {
            uint8_t o = s_p5[p];
            uint8_t nw = static_cast<uint8_t>(o + d);
            s_p5[p] = nw;
            acc_sh_e += t.lut_p5_e[nw] - t.lut_p5_e[o];
            acc_sh_l += t.lut_p5_l[nw] - t.lut_p5_l[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) up(idx, dv);
        if (r < nm2 && c >= 1 && c < nm1)           up(idx + n, dv * 3);
        if (r >= 1 && r < nm1 && c >= 2)            up(idx - 1, dv * 9);
        if (r >= 2 && c >= 1 && c < nm1)            up(idx - n, dv * 27);
        if (r >= 1 && r < nm1 && c < nm2)           up(idx + 1, dv * 81);

        // DIAG: center*1 + NW(r-1,c-1)*3 + NE(r-1,c+1)*9 + SE(r+1,c+1)*27 + SW(r+1,c-1)*81
        auto ud = [&](int p, int d) {
            uint8_t o = s_d5[p];
            uint8_t nw = static_cast<uint8_t>(o + d);
            s_d5[p] = nw;
            acc_sh_e += t.lut_d5_e[nw] - t.lut_d5_e[o];
            acc_sh_l += t.lut_d5_l[nw] - t.lut_d5_l[o];
        };
        if (r >= 1 && r < nm1 && c >= 1 && c < nm1) ud(idx, dv);
        if (r < nm2 && c < nm2)                     ud(idx + n + 1, dv * 3);
        if (r < nm2 && c >= 2)                      ud(idx + n - 1, dv * 9);
        if (r >= 2 && c >= 2)                       ud(idx - n - 1, dv * 27);
        if (r >= 2 && c < nm2)                      ud(idx - n + 1, dv * 81);

        // 1D 6-cell windows along all 4 axes
        for (int a = 0; a < 4; ++a) {
            int lid = cell_line_id[idx][a];
            if (lid < 0) continue;
            int len = line_len[lid];
            if (len < 6) continue;
            int pos = cell_line_pos[idx][a];
            int s0 = (pos >= 5) ? (pos - 5) : 0;
            int s1 = (pos <= len - 6) ? pos : (len - 6);
            uint16_t* codes = s_p6[lid];
            for (int s = s0; s <= s1; ++s) {
                int o = codes[s];
                int nw = o + dv * POW3_S[pos - s];
                codes[s] = static_cast<uint16_t>(nw);
                acc_sh_e += t.lut_p6_e[nw] - t.lut_p6_e[o];
                acc_sh_l += t.lut_p6_l[nw] - t.lut_p6_l[o];
            }
        }
    }

    inline void set_cell(int idx, int color) {
        int ci = color_idx(color);
        board[idx] = static_cast<int8_t>(color);
        stone_bits[ci][idx >> 6] |= (1ULL << (idx & 63));
        zobrist_board ^= get_zobrist().piece[idx][ci];
        tot_center_w[ci] += center_w[idx];
        add_near_and_adj(idx, color);
        update_shapes(idx, (color == BLACK) ? 1 : 2);
        for (int a = 0; a < 4; ++a) {
            int lid = cell_line_id[idx][a];
            if (lid >= 0) flip_line_bit(lid, cell_line_pos[idx][a], ci);
        }
    }

    inline void clear_cell(int idx, int color) {
        int ci = color_idx(color);
        board[idx] = EMPTY;
        stone_bits[ci][idx >> 6] &= ~(1ULL << (idx & 63));
        zobrist_board ^= get_zobrist().piece[idx][ci];
        tot_center_w[ci] -= center_w[idx];
        sub_near_and_adj(idx, color);
        update_shapes(idx, (color == BLACK) ? -1 : -2);
        for (int a = 0; a < 4; ++a) {
            int lid = cell_line_id[idx][a];
            if (lid >= 0) flip_line_bit(lid, cell_line_pos[idx][a], ci);
        }
    }

    inline void clear_line_cells(const int16_t* cells, int color) {
        for (int k = 0; k < 5; ++k) clear_cell(cells[k], color);
    }

    inline void restore_line_cells(const int16_t* cells, int color) {
        for (int k = 0; k < 5; ++k) set_cell(cells[k], color);
    }

    void reset_new_game(int board_n, int irb, int irw) {
        int8_t empty_brd[MAX_CELLS]{};
        load_state(board_n, irb, irw, empty_brd, BLACK, PHASE_PLACE, irb, irw, -1, 0, false, 0, 0);
    }

    void load_state(
        int board_n, int irb, int irw, const int8_t* brd,
        int tp, int ph, int rb, int rw, int lpi, uint32_t cmask,
        bool bonus, int clen, int p_ply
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
        tot_heavy[0] = tot_heavy[1] = 0;
        tot_clump2x2[0] = tot_clump2x2[1] = 0;
        tot_center_w[0] = tot_center_w[1] = 0;

        std::memset(line_bits, 0, sizeof(line_bits));
        std::memset(four_cell_cnt, 0, sizeof(four_cell_cnt));
        std::memset(cell_c3_cnt, 0, sizeof(cell_c3_cnt));
        std::memset(cell_c2_cnt, 0, sizeof(cell_c2_cnt));
        std::memset(b4_blk_cnt, 0, sizeof(b4_blk_cnt));
        std::memset(four_cell_bits, 0, sizeof(four_cell_bits));
        std::memset(stone_bits, 0, sizeof(stone_bits));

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
        std::memset(s_2x2, 0, sizeof(s_2x2));
        std::memset(s_p5, 0, sizeof(s_p5));
        std::memset(s_d5, 0, sizeof(s_d5));
        std::memset(s_p6, 0, sizeof(s_p6));
        acc_sh_e = 0;
        acc_sh_l = 0;

        on_board_black = 0;
        on_board_white = 0;
        empty_count = nn;

        for (int i = 0; i < nn; ++i) {
            if (brd[i] == BLACK) {
                ++on_board_black;
                --empty_count;
                board[i] = BLACK;
                stone_bits[0][i >> 6] |= (1ULL << (i & 63));
                zobrist_board ^= get_zobrist().piece[i][0];
                tot_center_w[0] += center_w[i];
                add_near_and_adj(i, BLACK);
                update_shapes(i, 1);
                for (int a = 0; a < 4; ++a) {
                    int lid = cell_line_id[i][a];
                    if (lid >= 0) line_bits[lid][0] |= (1u << cell_line_pos[i][a]);
                }
            } else if (brd[i] == WHITE) {
                ++on_board_white;
                --empty_count;
                board[i] = WHITE;
                stone_bits[1][i >> 6] |= (1ULL << (i & 63));
                zobrist_board ^= get_zobrist().piece[i][1];
                tot_center_w[1] += center_w[i];
                add_near_and_adj(i, WHITE);
                update_shapes(i, 2);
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
        if (phase == PHASE_PLACE) return act < nn && board[act] == EMPTY && get_reserve(to_play) > 0;
        if (phase == PHASE_CHOOSE_LINE) {
            int lidx = act - nn;
            return lidx >= 0 && lidx < NUM_LINE_ACTIONS && ((candidate_lines_mask >> lidx) & 1u);
        }
        if (phase == PHASE_REMOVE) return act < nn && board[act] == -to_play;
        return false;
    }

    inline int count_dir(int r, int c, int dr, int dc, int color) const {
        int cnt = 0;
        int rr = r + dr, cc = c + dc;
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
};

}  // namespace cge_trad
