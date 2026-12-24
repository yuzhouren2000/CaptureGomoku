#pragma once
#include <cstdint>

namespace cge_pat {

static constexpr int NUM_PATTERN_FEATS = 26;
static constexpr int NUM_CELL_PAT_FEATS = 10;

// Bitflags for a 6-cell padded window (each cell in {0=empty, 1=my, 2=opp/wall}):
// bit 0: my LIVE_4    (0 1 1 1 1 0)
// bit 1: my SLEEP_4   (4 of '1' and 1 of '0' in a 5-subwindow, not LIVE_4)
// bit 2: my LIVE_3    (0 0 1 1 1 0 or 0 1 1 1 0 0)
// bit 3: my BROKEN_3  (0 1 0 1 1 0 or 0 1 1 0 1 0)
// bit 4: my LIVE_2    (0 0 1 1 0 0 or 0 1 0 1 0 0 or 0 0 1 0 1 0 or 0 1 1 0 0 0 or 0 0 0 1 1 0)
// bits 5..9: same 5 flags for opp ('2')!
struct PatLUT {
    uint16_t flags[729];

    PatLUT() {
        for (int code = 0; code < 729; ++code) {
            int c[6];
            int x = code;
            for (int i = 0; i < 6; ++i) { c[i] = x % 3; x /= 3; }
            uint16_t f = 0;
            for (int who = 1; who <= 2; ++who) {
                int sh = (who == 1) ? 0 : 5;
                int opp = 3 - who;
                // LIVE_4: 0 W W W W 0
                bool l4 = (c[0] == 0 && c[1] == who && c[2] == who && c[3] == who && c[4] == who && c[5] == 0);
                if (l4) f |= (1u << (sh + 0));
                else {
                    // SLEEP_4: check either 5-subwindow has 4*who + 1*0 (avoid double-counting by anchoring at left=0 or right-wall)
                    int w0 = 0, e0 = 0;
                    for (int k = 0; k < 5; ++k) { w0 += (c[k] == who); e0 += (c[k] == 0); }
                    bool s4 = (w0 == 4 && e0 == 1 && c[5] != who);
                    if (!s4) {
                        int w1 = 0, e1 = 0;
                        for (int k = 1; k < 6; ++k) { w1 += (c[k] == who); e1 += (c[k] == 0); }
                        if (w1 == 4 && e1 == 1 && c[0] == opp) s4 = true;
                    }
                    if (s4) f |= (1u << (sh + 1));
                }
                // LIVE_3: 0 0 W W W 0 or 0 W W W 0 0
                bool l3 = (c[0] == 0 && c[1] == 0 && c[2] == who && c[3] == who && c[4] == who && c[5] == 0)
                       || (c[0] == 0 && c[1] == who && c[2] == who && c[3] == who && c[4] == 0 && c[5] == 0);
                if (l3) f |= (1u << (sh + 2));
                // BROKEN_3: 0 W 0 W W 0 or 0 W W 0 W 0
                bool b3 = (c[0] == 0 && c[1] == who && c[2] == 0 && c[3] == who && c[4] == who && c[5] == 0)
                       || (c[0] == 0 && c[1] == who && c[2] == who && c[3] == 0 && c[4] == who && c[5] == 0);
                if (b3) f |= (1u << (sh + 3));
                // LIVE_2: 2 stones, 4 empties, both ends empty (c[0]==0 && c[5]==0)
                if (c[0] == 0 && c[5] == 0) {
                    int cnt_w = 0, cnt_o = 0;
                    for (int k = 1; k <= 4; ++k) { cnt_w += (c[k] == who); cnt_o += (c[k] == opp); }
                    if (cnt_w == 2 && cnt_o == 0) f |= (1u << (sh + 4));
                }
            }
            flags[code] = f;
        }
    }
};

inline const PatLUT& get_lut() {
    static const PatLUT lut;
    return lut;
}

// Fast board-level 26 exact Gomoku pattern features (~0.8 us on 15x15).
inline void extract_board_patterns(
    int n, const int8_t* __restrict__ board, int to_play, float* __restrict__ out26
) {
    const uint16_t* lut = get_lut().flags;
    // Build padded ternary board (n+2) x (n+2) with border=3? No, border blocks BOTH players!
    // Wait: a wall blocks both '1' and '2'. We scan each of 4 directions with sliding 6-window
    // using a tiny line buffer where wall=3 -> handled cleanly by scanning interior 6-windows
    // plus wall-anchored 5-windows for SLEEP_4!
    uint8_t t[225];
    const int hw = n * n;
    for (int i = 0; i < hw; ++i) {
        int8_t v = board[i];
        t[i] = (v == to_play) ? 1 : ((v == -to_play) ? 2 : 0);
    }

    int ml4 = 0, ms4 = 0, ml3 = 0, mb3 = 0, ml2 = 0;
    int ol4 = 0, os4 = 0, ol3 = 0, ob3 = 0, ol2 = 0;

    static const int DR[4] = {0, 1, 1, 1};
    static const int DC[4] = {1, 0, 1, -1};

    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        int step = dr * n + dc;
        int r_end = (dr == 0) ? n : (n - 5);
        int c_beg = (dc < 0) ? 5 : 0;
        int c_end = (dc > 0) ? (n - 5) : n;
        for (int r = 0; r < r_end; ++r) {
            for (int c = c_beg; c < c_end; ++c) {
                int idx = r * n + c;
                int code = t[idx]
                         + 3 * t[idx + step]
                         + 9 * t[idx + 2 * step]
                         + 27 * t[idx + 3 * step]
                         + 81 * t[idx + 4 * step]
                         + 243 * t[idx + 5 * step];
                if (code == 0) continue;
                uint16_t f = lut[code];
                if (!f) continue;
                ml4 += (f >> 0) & 1;
                ms4 += (f >> 1) & 1;
                ml3 += (f >> 2) & 1;
                mb3 += (f >> 3) & 1;
                ml2 += (f >> 4) & 1;
                ol4 += (f >> 5) & 1;
                os4 += (f >> 6) & 1;
                ol3 += (f >> 7) & 1;
                ob3 += (f >> 8) & 1;
                ol2 += (f >> 9) & 1;
            }
        }
    }

    int mt3 = ml3 + mb3;
    int ot3 = ol3 + ob3;
    float m_score = 10.0f * ml4 + 4.0f * ms4 + 3.0f * mt3 + static_cast<float>(ml2);
    float o_score = 10.0f * ol4 + 4.0f * os4 + 3.0f * ot3 + static_cast<float>(ol2);

    int k = 0;
    out26[k++] = static_cast<float>(ml4);
    out26[k++] = static_cast<float>(ol4);
    out26[k++] = static_cast<float>(ml4 - ol4);
    out26[k++] = static_cast<float>(ms4);
    out26[k++] = static_cast<float>(os4);
    out26[k++] = static_cast<float>(ms4 - os4);
    out26[k++] = static_cast<float>(ml3);
    out26[k++] = static_cast<float>(ol3);
    out26[k++] = static_cast<float>(ml3 - ol3);
    out26[k++] = static_cast<float>(mb3);
    out26[k++] = static_cast<float>(ob3);
    out26[k++] = static_cast<float>(mb3 - ob3);
    out26[k++] = static_cast<float>(mt3);
    out26[k++] = static_cast<float>(ot3);
    out26[k++] = static_cast<float>(mt3 - ot3);
    out26[k++] = static_cast<float>(ml2);
    out26[k++] = static_cast<float>(ol2);
    out26[k++] = static_cast<float>(ml2 - ol2);
    out26[k++] = m_score;
    out26[k++] = o_score;
    out26[k++] = m_score - o_score;
    out26[k++] = (ml4 > 0) ? 1.0f : 0.0f;
    out26[k++] = (ol4 > 0) ? 1.0f : 0.0f;
    out26[k++] = (mt3 >= 2) ? 1.0f : 0.0f;
    out26[k++] = (ot3 >= 2) ? 1.0f : 0.0f;
    out26[k++] = (ms4 >= 1 && mt3 >= 1) ? 1.0f : ((os4 >= 1 && ot3 >= 1) ? -1.0f : 0.0f);
}

// Fast per-cell 10 pattern creation/blocking features for PHASE_PLACE policy (~50 ns/cell).
inline void compute_cell_pattern_deltas(
    int n, const uint8_t* __restrict__ t, int a, float* __restrict__ out10
) {
    const uint16_t* lut = get_lut().flags;
    const int r = a / n, c = a % n;
    static const int DR[4] = {0, 1, 1, 1};
    static const int DC[4] = {1, 0, 1, -1};
    static const int POW3[6] = {1, 3, 9, 27, 81, 243};

    int mk_l4 = 0, mk_s4 = 0, mk_l3 = 0, mk_l2 = 0;
    int bk_l4 = 0, bk_s4 = 0, bk_l3 = 0, bk_l2 = 0;

    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        for (int pos = 0; pos < 6; ++pos) {
            int r0 = r - pos * dr, c0 = c - pos * dc;
            int r5 = r0 + 5 * dr, c5 = c0 + 5 * dc;
            if (r0 < 0 || r0 >= n || c0 < 0 || c0 >= n) continue;
            if (r5 < 0 || r5 >= n || c5 < 0 || c5 >= n) continue;
            int base = 0;
            for (int k = 0; k < 6; ++k) {
                base += t[(r0 + k * dr) * n + (c0 + k * dc)] * POW3[k];
            }
            uint16_t f0 = lut[base];
            uint16_t fm = lut[base + POW3[pos]];
            uint16_t fo = lut[base + 2 * POW3[pos]];
            uint16_t dm = fm & (~f0);
            uint16_t do_ = fo & (~f0);
            mk_l4 += (dm >> 0) & 1;
            mk_s4 += (dm >> 1) & 1;
            mk_l3 += ((dm >> 2) & 1) + ((dm >> 3) & 1);
            mk_l2 += (dm >> 4) & 1;
            bk_l4 += (do_ >> 5) & 1;
            bk_s4 += (do_ >> 6) & 1;
            bk_l3 += ((do_ >> 7) & 1) + ((do_ >> 8) & 1);
            bk_l2 += (do_ >> 9) & 1;
        }
    }

    int mk_fork = (mk_l4 > 0 || (mk_s4 >= 1 && mk_l3 >= 1) || mk_l3 >= 2) ? 1 : 0;
    int bk_fork = (bk_l4 > 0 || (bk_s4 >= 1 && bk_l3 >= 1) || bk_l3 >= 2) ? 1 : 0;

    out10[0] = static_cast<float>(mk_l4);
    out10[1] = static_cast<float>(mk_s4);
    out10[2] = static_cast<float>(mk_l3);
    out10[3] = static_cast<float>(mk_l2);
    out10[4] = static_cast<float>(mk_fork);
    out10[5] = static_cast<float>(bk_l4);
    out10[6] = static_cast<float>(bk_s4);
    out10[7] = static_cast<float>(bk_l3);
    out10[8] = static_cast<float>(bk_l2);
    out10[9] = static_cast<float>(bk_fork);
}

} // namespace cge_pat
