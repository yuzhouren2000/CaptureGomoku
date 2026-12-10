#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cg {

constexpr int BLACK = 1;
constexpr int WHITE = -1;
constexpr int EMPTY = 0;

constexpr int PHASE_PLACE = 0;
constexpr int PHASE_CHOOSE_LINE = 1;
constexpr int PHASE_REMOVE = 2;

constexpr int TERM_NONE = 0;
constexpr int TERM_WIPED_OUT = 1;
constexpr int TERM_RESERVE_EXHAUSTED = 2;
constexpr int TERM_BOARD_FULL = 3;
constexpr int TERM_MAX_PLIES = 4;

constexpr int NUM_SPATIAL_CHANNELS = 14;
constexpr int NUM_GLOBAL_FEATURES = 24;
constexpr int NUM_LINE_ACTIONS = 20;

constexpr std::array<std::array<int, 2>, 4> AXES = {{
    {{0, 1}},
    {{1, 0}},
    {{1, 1}},
    {{1, -1}},
}};

constexpr std::array<int, 8> D4_INV = {0, 3, 2, 1, 4, 5, 6, 7};

inline std::array<std::array<int, NUM_LINE_ACTIONS>, 8> build_line_d4_perm() {
    std::array<std::array<int, NUM_LINE_ACTIONS>, 8> perms{};
    for (int t = 0; t < 8; ++t) {
        bool flip = (t >= 4);
        int rot = t % 4;
        for (int idx = 0; idx < NUM_LINE_ACTIONS; ++idx) {
            int axis = idx / 5;
            int offset = idx % 5;
            int dr = AXES[axis][0];
            int dc = AXES[axis][1];
            if (flip) dc = -dc;
            for (int r = 0; r < rot; ++r) {
                int ndr = -dc;
                int ndc = dr;
                dr = ndr;
                dc = ndc;
            }
            int new_axis = -1;
            int new_offset = offset;
            for (int a = 0; a < 4; ++a) {
                if (dr == AXES[a][0] && dc == AXES[a][1]) {
                    new_axis = a;
                    new_offset = offset;
                    break;
                }
                if (dr == -AXES[a][0] && dc == -AXES[a][1]) {
                    new_axis = a;
                    new_offset = 4 - offset;
                    break;
                }
            }
            perms[t][idx] = new_axis * 5 + new_offset;
        }
    }
    return perms;
}

inline const std::array<std::array<int, NUM_LINE_ACTIONS>, 8>& get_line_d4_perm() {
    static const auto perms = build_line_d4_perm();
    return perms;
}

inline int d4_transform_idx(int idx, int n, int t) {
    if (t == 0 || idx < 0) return idx;
    int r = idx / n;
    int c = idx % n;
    if (t >= 4) c = n - 1 - c;
    int rot = t % 4;
    for (int i = 0; i < rot; ++i) {
        int nr = n - 1 - c;
        int nc = r;
        r = nr;
        c = nc;
    }
    return r * n + c;
}

struct GameState {
    int n = 15;
    int init_reserve_black = 30;
    int init_reserve_white = 30;
    std::vector<int8_t> board;
    int to_play = BLACK;
    int phase = PHASE_PLACE;
    int reserve_black = 30;
    int reserve_white = 30;
    int on_board_black = 0;
    int on_board_white = 0;
    int empty_count = 225;
    int last_place_idx = -1;
    uint32_t candidate_lines_mask = 0;
    bool is_bonus_move = false;
    int chain_length = 0;
    int total_captures = 0;
    int max_chain = 0;
    int ply = 0;
    bool done = false;
    int winner = EMPTY;
    int term_reason = TERM_NONE;

    GameState() = default;

    GameState(int board_n, int init_rb, int init_rw) {
        reset(board_n, init_rb, init_rw);
    }

    void reset(int board_n, int init_rb, int init_rw) {
        if (board_n < 5 || board_n > 19) {
            throw std::invalid_argument("Board size n must be in [5, 19]");
        }
        if (init_rb < 1 || init_rw < 1) {
            throw std::invalid_argument("Initial reserves must be >= 1");
        }
        n = board_n;
        init_reserve_black = init_rb;
        init_reserve_white = init_rw;
        board.assign(n * n, EMPTY);
        to_play = BLACK;
        phase = PHASE_PLACE;
        reserve_black = init_rb;
        reserve_white = init_rw;
        on_board_black = 0;
        on_board_white = 0;
        empty_count = n * n;
        last_place_idx = -1;
        candidate_lines_mask = 0;
        is_bonus_move = false;
        chain_length = 0;
        total_captures = 0;
        max_chain = 0;
        ply = 0;
        done = false;
        winner = EMPTY;
        term_reason = TERM_NONE;
    }

    inline int action_size() const { return n * n + NUM_LINE_ACTIONS; }

    inline int get_reserve(int player) const {
        return player == BLACK ? reserve_black : reserve_white;
    }

    inline void set_reserve(int player, int val) {
        if (player == BLACK) reserve_black = val;
        else reserve_white = val;
    }

    inline int get_on_board(int player) const {
        return player == BLACK ? on_board_black : on_board_white;
    }

    inline void set_on_board(int player, int val) {
        if (player == BLACK) on_board_black = val;
        else on_board_white = val;
    }

    inline int total_stones(int player) const {
        return get_reserve(player) + get_on_board(player);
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

    void resolve_line(int line_idx) {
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
            int pos = rr * n + cc;
            if (board[pos] != me) {
                throw std::runtime_error("Invalid line stone during resolve_line");
            }
            board[pos] = EMPTY;
        }

        set_on_board(me, get_on_board(me) - 5);
        set_reserve(me, get_reserve(me) + 5);
        empty_count += 5;
        candidate_lines_mask = 0;
        ++total_captures;

        if (get_on_board(opp) > 0) {
            phase = PHASE_REMOVE;
        } else {
            int opp_res = get_reserve(opp);
            if (opp_res > 0) {
                set_reserve(opp, opp_res - 1);
            }
            if (get_on_board(opp) + get_reserve(opp) == 0) {
                done = true;
                winner = me;
                term_reason = TERM_WIPED_OUT;
            } else {
                phase = PHASE_PLACE;
                is_bonus_move = true;
                ++chain_length;
                if (chain_length > max_chain) max_chain = chain_length;
            }
        }
    }

    void legal_actions(std::vector<int>& out) const {
        out.clear();
        if (done) return;
        int nn = n * n;
        if (phase == PHASE_PLACE) {
            if (get_reserve(to_play) <= 0) return;
            for (int i = 0; i < nn; ++i) {
                if (board[i] == EMPTY) out.push_back(i);
            }
        } else if (phase == PHASE_CHOOSE_LINE) {
            for (int idx = 0; idx < NUM_LINE_ACTIONS; ++idx) {
                if ((candidate_lines_mask >> idx) & 1U) out.push_back(nn + idx);
            }
        } else if (phase == PHASE_REMOVE) {
            int opp = -to_play;
            for (int i = 0; i < nn; ++i) {
                if (board[i] == opp) out.push_back(i);
            }
        }
    }

    void step(int action) {
        if (done) {
            throw std::runtime_error("Cannot step finished game");
        }
        int nn = n * n;
        int me = to_play;
        int opp = -me;
        ++ply;

        if (phase == PHASE_PLACE) {
            if (action < 0 || action >= nn || board[action] != EMPTY || get_reserve(me) <= 0) {
                throw std::invalid_argument("Invalid PLACE action");
            }
            board[action] = static_cast<int8_t>(me);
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
                        cmask |= (1U << idx);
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
                chain_length = 0;
                if (get_reserve(opp) + get_on_board(opp) == 0) {
                    done = true;
                    winner = me;
                    term_reason = TERM_WIPED_OUT;
                } else if (empty_count == 0) {
                    done = true;
                    term_reason = TERM_BOARD_FULL;
                    if (reserve_black > reserve_white) winner = BLACK;
                    else if (reserve_white > reserve_black) winner = WHITE;
                    else winner = EMPTY;
                } else if (get_reserve(opp) == 0) {
                    done = true;
                    winner = me;
                    term_reason = TERM_RESERVE_EXHAUSTED;
                }
            } else {
                candidate_lines_mask = cmask;
                if (line_count == 1) {
                    resolve_line(single_idx);
                } else {
                    phase = PHASE_CHOOSE_LINE;
                }
            }
            return;
        }

        if (phase == PHASE_CHOOSE_LINE) {
            int line_idx = action - nn;
            if (line_idx < 0 || line_idx >= NUM_LINE_ACTIONS || !((candidate_lines_mask >> line_idx) & 1U)) {
                throw std::invalid_argument("Invalid CHOOSE_LINE action");
            }
            resolve_line(line_idx);
            return;
        }

        if (phase == PHASE_REMOVE) {
            if (action < 0 || action >= nn || board[action] != opp) {
                throw std::invalid_argument("Invalid REMOVE action");
            }
            board[action] = EMPTY;
            set_on_board(opp, get_on_board(opp) - 1);
            ++empty_count;
            if (get_on_board(opp) + get_reserve(opp) == 0) {
                done = true;
                winner = me;
                term_reason = TERM_WIPED_OUT;
            } else {
                phase = PHASE_PLACE;
                is_bonus_move = true;
                ++chain_length;
                if (chain_length > max_chain) max_chain = chain_length;
            }
            return;
        }

        throw std::runtime_error("Unknown phase");
    }

    // O(N^2) fast linear-sweep feature encoder, bit-for-bit identical to game_py.py
    void encode_features(float* spatial_out, float* global_out) const {
        int nn = n * n;
        int me = to_play;
        int opp = -me;

        std::fill(spatial_out, spatial_out + NUM_SPATIAL_CHANNELS * nn, 0.0f);

        uint8_t my_max_add[361] = {};
        uint8_t opp_max_add[361] = {};
        uint8_t my_forks[361] = {};
        uint8_t opp_forks[361] = {};
        uint8_t stone_max_run[361] = {};

        uint8_t neg_b[361];
        uint8_t neg_w[361];
        uint8_t pos_b[361];
        uint8_t pos_w[361];

        for (int axis = 0; axis < 4; ++axis) {
            int dr = AXES[axis][0];
            int dc = AXES[axis][1];

            for (int r = 0; r < n; ++r) {
                int pr = r - dr;
                for (int c = 0; c < n; ++c) {
                    int pc = c - dc;
                    int idx = r * n + c;
                    if (pr >= 0 && pr < n && pc >= 0 && pc < n) {
                        int p_idx = pr * n + pc;
                        int pv = board[p_idx];
                        neg_b[idx] = (pv == BLACK) ? static_cast<uint8_t>(neg_b[p_idx] + 1) : 0;
                        neg_w[idx] = (pv == WHITE) ? static_cast<uint8_t>(neg_w[p_idx] + 1) : 0;
                    } else {
                        neg_b[idx] = 0;
                        neg_w[idx] = 0;
                    }
                }
            }

            for (int r = n - 1; r >= 0; --r) {
                int nr = r + dr;
                for (int c = n - 1; c >= 0; --c) {
                    int nc = c + dc;
                    int idx = r * n + c;
                    if (nr >= 0 && nr < n && nc >= 0 && nc < n) {
                        int n_idx = nr * n + nc;
                        int nv = board[n_idx];
                        pos_b[idx] = (nv == BLACK) ? static_cast<uint8_t>(pos_b[n_idx] + 1) : 0;
                        pos_w[idx] = (nv == WHITE) ? static_cast<uint8_t>(pos_w[n_idx] + 1) : 0;
                    } else {
                        pos_b[idx] = 0;
                        pos_w[idx] = 0;
                    }

                    int v = board[idx];
                    if (v == EMPTY) {
                        int b_add = neg_b[idx] + pos_b[idx];
                        int w_add = neg_w[idx] + pos_w[idx];
                        int m_add = (me == BLACK) ? b_add : w_add;
                        int o_add = (me == BLACK) ? w_add : b_add;
                        if (m_add > my_max_add[idx]) my_max_add[idx] = static_cast<uint8_t>(m_add);
                        if (o_add > opp_max_add[idx]) opp_max_add[idx] = static_cast<uint8_t>(o_add);
                        if (m_add >= 3) ++my_forks[idx];
                        if (o_add >= 3) ++opp_forks[idx];
                    } else {
                        int run = 1 + ((v == BLACK) ? (neg_b[idx] + pos_b[idx]) : (neg_w[idx] + pos_w[idx]));
                        if (run > stone_max_run[idx]) stone_max_run[idx] = static_cast<uint8_t>(run);
                    }
                }
            }
        }

        for (int idx = 0; idx < nn; ++idx) {
            int v = board[idx];
            spatial_out[13 * nn + idx] = 1.0f;
            if (v == me) {
                spatial_out[0 * nn + idx] = 1.0f;
                spatial_out[7 * nn + idx] = std::min<int>(5, stone_max_run[idx]) / 5.0f;
            } else if (v == opp) {
                spatial_out[1 * nn + idx] = 1.0f;
                spatial_out[8 * nn + idx] = std::min<int>(5, stone_max_run[idx]) / 5.0f;
            } else {
                spatial_out[2 * nn + idx] = 1.0f;
                int m_add = my_max_add[idx];
                int o_add = opp_max_add[idx];
                if (m_add >= 4) spatial_out[5 * nn + idx] = 1.0f;
                if (o_add >= 4) spatial_out[6 * nn + idx] = 1.0f;
                spatial_out[9 * nn + idx] = std::min(4, m_add) / 4.0f;
                spatial_out[10 * nn + idx] = std::min(4, o_add) / 4.0f;
                spatial_out[11 * nn + idx] = my_forks[idx] / 4.0f;
                spatial_out[12 * nn + idx] = opp_forks[idx] / 4.0f;
            }
        }

        if (last_place_idx >= 0) {
            spatial_out[3 * nn + last_place_idx] = 1.0f;
        }

        if (!done) {
            if (phase == PHASE_PLACE) {
                if (get_reserve(me) > 0) {
                    std::copy(spatial_out + 2 * nn, spatial_out + 3 * nn, spatial_out + 4 * nn);
                }
            } else if (phase == PHASE_REMOVE) {
                std::copy(spatial_out + 1 * nn, spatial_out + 2 * nn, spatial_out + 4 * nn);
            } else if (phase == PHASE_CHOOSE_LINE && last_place_idx >= 0) {
                int r0 = last_place_idx / n;
                int c0 = last_place_idx % n;
                for (int line_idx = 0; line_idx < NUM_LINE_ACTIONS; ++line_idx) {
                    if ((candidate_lines_mask >> line_idx) & 1U) {
                        int axis = line_idx / 5;
                        int offset = line_idx % 5;
                        int dr = AXES[axis][0];
                        int dc = AXES[axis][1];
                        for (int k = 0; k < 5; ++k) {
                            int rr = r0 + (k - offset) * dr;
                            int cc = c0 + (k - offset) * dc;
                            spatial_out[4 * nn + rr * n + cc] = 1.0f;
                        }
                    }
                }
            }
        }

        float my_res = static_cast<float>(get_reserve(me));
        float opp_res = static_cast<float>(get_reserve(opp));
        float my_on = static_cast<float>(get_on_board(me));
        float opp_on = static_cast<float>(get_on_board(opp));
        float my_tot = my_res + my_on;
        float opp_tot = opp_res + opp_on;

        global_out[0] = my_res / 60.0f;
        global_out[1] = opp_res / 60.0f;
        global_out[2] = my_on / 60.0f;
        global_out[3] = opp_on / 60.0f;
        global_out[4] = my_tot / 60.0f;
        global_out[5] = opp_tot / 60.0f;
        global_out[6] = (my_tot - opp_tot) / 60.0f;
        global_out[7] = (my_res - opp_res) / 60.0f;
        global_out[8] = empty_count / static_cast<float>(nn);
        global_out[9] = n / 19.0f;
        global_out[10] = (phase == PHASE_PLACE) ? 1.0f : 0.0f;
        global_out[11] = (phase == PHASE_CHOOSE_LINE) ? 1.0f : 0.0f;
        global_out[12] = (phase == PHASE_REMOVE) ? 1.0f : 0.0f;
        global_out[13] = is_bonus_move ? 1.0f : 0.0f;
        global_out[14] = std::min(10, chain_length) / 10.0f;
        global_out[15] = (me == BLACK) ? 1.0f : 0.0f;
        global_out[16] = (my_res <= 1.0f) ? 1.0f : 0.0f;
        global_out[17] = (my_res <= 5.0f) ? 1.0f : 0.0f;
        global_out[18] = (opp_res <= 1.0f) ? 1.0f : 0.0f;
        global_out[19] = (opp_res <= 5.0f) ? 1.0f : 0.0f;
        global_out[20] = (opp_on == 0.0f) ? 1.0f : 0.0f;
        global_out[21] = (init_reserve_black + init_reserve_white) / 120.0f;
        global_out[22] = std::max(-2.0f, std::min(2.0f, (my_res - opp_res) / 5.0f));
        global_out[23] = std::max(-2.0f, std::min(2.0f, (my_tot - opp_tot) / 5.0f));
    }

    int encode_features_d4(int sym, float* spatial_out, float* global_out) const {
        if (sym == 0) {
            encode_features(spatial_out, global_out);
            return last_place_idx;
        }
        int nn = n * n;
        float tmp_sp[NUM_SPATIAL_CHANNELS * 361];
        encode_features(tmp_sp, global_out);
        for (int i = 0; i < nn; ++i) {
            int dst = d4_transform_idx(i, n, sym);
            for (int c = 0; c < NUM_SPATIAL_CHANNELS; ++c) {
                spatial_out[c * nn + dst] = tmp_sp[c * nn + i];
            }
        }
        return d4_transform_idx(last_place_idx, n, sym);
    }
};

inline void unpermute_logits_d4(int sym, int n, const float* logits_in, float* logits_out) {
    int nn = n * n;
    if (sym == 0) {
        std::copy(logits_in, logits_in + nn + NUM_LINE_ACTIONS, logits_out);
        return;
    }
    for (int i = 0; i < nn; ++i) {
        int dst = d4_transform_idx(i, n, sym);
        logits_out[i] = logits_in[dst];
    }
    const auto& perm = get_line_d4_perm()[sym];
    for (int k = 0; k < NUM_LINE_ACTIONS; ++k) {
        logits_out[nn + k] = logits_in[nn + perm[k]];
    }
}

}  // namespace cg
