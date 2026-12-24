#pragma once

// Compact Pure Zero-NN D4 & Color-Swap Symmetric Shape Tables for CaptureGomoku
// 4 canonical local pattern families (total ~250 canonical classes x 2 phases = ~500 weights):
//   1. PAT2X2  (3^4 = 81 states)  : captures 2x2 clumps, L-shapes, diagonal pairs, clashes
//   2. PAT_PLUS (3^5 = 243 states): captures orthogonal cross, liberties, tiger mouths, hubs
//   3. PAT_DIAG (3^5 = 243 states): captures X-diagonal cross, knight/jump hubs, forks
//   4. PAT6    (3^6 = 729 states) : captures exact 1D 6-cell Gomoku shapes (L4, L3, B3, L2, J2, S3)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cge_trad {

static constexpr int POW3_S[7] = {1, 3, 9, 27, 81, 243, 729};
static constexpr int S_2X2 = 81;
static constexpr int S_P5  = 243;
static constexpr int S_D5  = 243;
static constexpr int S_P6  = 729;

struct ShapeSymmetry {
    int n_2x2 = 0;
    int n_p5  = 0;
    int n_d5  = 0;
    int n_p6  = 0;
    int total_canon = 0;

    int16_t cid_2x2[S_2X2]{};
    int8_t  sgn_2x2[S_2X2]{};

    int16_t cid_p5[S_P5]{};
    int8_t  sgn_p5[S_P5]{};

    int16_t cid_d5[S_D5]{};
    int8_t  sgn_d5[S_D5]{};

    int16_t cid_p6[S_P6]{};
    int8_t  sgn_p6[S_P6]{};

    ShapeSymmetry() {
        init_2x2();
        init_cross(cid_p5, sgn_p5, n_p5);
        init_cross(cid_d5, sgn_d5, n_d5);
        init_p6();
        total_canon = n_2x2 + n_p5 + n_d5 + n_p6;
    }

    static inline int swap_c(int v) { return (v == 0) ? 0 : (3 - v); }

    void init_2x2() {
        // Cells: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
        static constexpr int P[8][4] = {
            {0,1,2,3}, {1,3,0,2}, {3,2,1,0}, {2,0,3,1},
            {1,0,3,2}, {0,2,1,3}, {2,3,0,1}, {3,1,2,0}
        };
        std::vector<int> mp(S_2X2, -1);
        n_2x2 = 0;
        for (int s = 0; s < S_2X2; ++s) {
            int d[4]; int t = s;
            for (int i = 0; i < 4; ++i) { d[i] = t % 3; t /= 3; }
            int min_p = 1e9, min_n = 1e9;
            for (int k = 0; k < 8; ++k) {
                int vp = 0, vn = 0;
                for (int i = 0; i < 4; ++i) {
                    vp += d[P[k][i]] * POW3_S[i];
                    vn += swap_c(d[P[k][i]]) * POW3_S[i];
                }
                if (vp < min_p) min_p = vp;
                if (vn < min_n) min_n = vn;
            }
            if (min_p == min_n) { cid_2x2[s] = -1; sgn_2x2[s] = 0; }
            else {
                int rep = std::min(min_p, min_n);
                if (mp[rep] < 0) mp[rep] = n_2x2++;
                cid_2x2[s] = static_cast<int16_t>(mp[rep]);
                sgn_2x2[s] = (min_p < min_n) ? 1 : -1;
            }
        }
    }

    // Center=0, 4 arms={1,2,3,4} in cyclic order (D4 symmetry on arms)
    void init_cross(int16_t* cid, int8_t* sgn, int& n_out) {
        // Arms: 1=N/NW, 2=E/NE, 3=S/SE, 4=W/SW -> rotations & reflections of (1,2,3,4)
        static constexpr int P[8][5] = {
            {0,1,2,3,4}, {0,2,3,4,1}, {0,3,4,1,2}, {0,4,1,2,3},
            {0,1,4,3,2}, {0,4,3,2,1}, {0,3,2,1,4}, {0,2,1,4,3}
        };
        std::vector<int> mp(S_P5, -1);
        n_out = 0;
        for (int s = 0; s < S_P5; ++s) {
            int d[5]; int t = s;
            for (int i = 0; i < 5; ++i) { d[i] = t % 3; t /= 3; }
            int min_p = 1e9, min_n = 1e9;
            for (int k = 0; k < 8; ++k) {
                int vp = 0, vn = 0;
                for (int i = 0; i < 5; ++i) {
                    vp += d[P[k][i]] * POW3_S[i];
                    vn += swap_c(d[P[k][i]]) * POW3_S[i];
                }
                if (vp < min_p) min_p = vp;
                if (vn < min_n) min_n = vn;
            }
            if (min_p == min_n) { cid[s] = -1; sgn[s] = 0; }
            else {
                int rep = std::min(min_p, min_n);
                if (mp[rep] < 0) mp[rep] = n_out++;
                cid[s] = static_cast<int16_t>(mp[rep]);
                sgn[s] = (min_p < min_n) ? 1 : -1;
            }
        }
    }

    void init_p6() {
        std::vector<int> mp(S_P6, -1);
        n_p6 = 0;
        for (int s = 0; s < S_P6; ++s) {
            int d[6]; int t = s;
            for (int i = 0; i < 6; ++i) { d[i] = t % 3; t /= 3; }
            int p0 = s, p1 = 0, n0 = 0, n1 = 0;
            for (int i = 0; i < 6; ++i) {
                p1 += d[5 - i] * POW3_S[i];
                n0 += swap_c(d[i]) * POW3_S[i];
                n1 += swap_c(d[5 - i]) * POW3_S[i];
            }
            int min_p = std::min(p0, p1);
            int min_n = std::min(n0, n1);
            if (min_p == min_n) { cid_p6[s] = -1; sgn_p6[s] = 0; }
            else {
                int rep = std::min(min_p, min_n);
                if (mp[rep] < 0) mp[rep] = n_p6++;
                cid_p6[s] = static_cast<int16_t>(mp[rep]);
                sgn_p6[s] = (min_p < min_n) ? 1 : -1;
            }
        }
    }
};

inline const ShapeSymmetry& get_shape_sym() {
    static const ShapeSymmetry sym;
    return sym;
}

struct ShapeLUT {
    int16_t lut_2x2_e[S_2X2]{}, lut_2x2_l[S_2X2]{};
    int16_t lut_p5_e[S_P5]{},   lut_p5_l[S_P5]{};
    int16_t lut_d5_e[S_D5]{},   lut_d5_l[S_D5]{};
    int16_t lut_p6_e[S_P6]{},   lut_p6_l[S_P6]{};
    bool enabled = false;

    void load_from_canon(const int16_t* w_e, const int16_t* w_l) {
        const auto& sym = get_shape_sym();
        int off = 0;
        for (int s = 0; s < S_2X2; ++s) {
            int c = sym.cid_2x2[s];
            lut_2x2_e[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_2x2[s] * w_e[off + c]) : 0;
            lut_2x2_l[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_2x2[s] * w_l[off + c]) : 0;
        }
        off += sym.n_2x2;
        for (int s = 0; s < S_P5; ++s) {
            int c = sym.cid_p5[s];
            lut_p5_e[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_p5[s] * w_e[off + c]) : 0;
            lut_p5_l[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_p5[s] * w_l[off + c]) : 0;
        }
        off += sym.n_p5;
        for (int s = 0; s < S_D5; ++s) {
            int c = sym.cid_d5[s];
            lut_d5_e[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_d5[s] * w_e[off + c]) : 0;
            lut_d5_l[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_d5[s] * w_l[off + c]) : 0;
        }
        off += sym.n_d5;
        for (int s = 0; s < S_P6; ++s) {
            int c = sym.cid_p6[s];
            lut_p6_e[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_p6[s] * w_e[off + c]) : 0;
            lut_p6_l[s] = (c >= 0) ? static_cast<int16_t>(sym.sgn_p6[s] * w_l[off + c]) : 0;
        }
        enabled = true;
    }
};

}  // namespace cge_trad
