#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cge_feat {

static constexpr int MAX_N = 19;
static constexpr int MAX_CELLS = MAX_N * MAX_N;
static constexpr int NUM_VALUE_FEATS = 98;
static constexpr int NUM_POLICY_FEATS = 34;

struct CellMaps {
    uint8_t my_l4[MAX_CELLS];
    uint8_t opp_l4[MAX_CELLS];
    uint8_t my_w3[MAX_CELLS];
    uint8_t opp_w3[MAX_CELLS];
    uint8_t my_w2[MAX_CELLS];
    uint8_t opp_w2[MAX_CELLS];
    uint8_t my_w1[MAX_CELLS];
    uint8_t opp_w1[MAX_CELLS];
    uint8_t my_b4_cell[MAX_CELLS];
    uint8_t opp_b4_cell[MAX_CELLS];
    uint8_t my_w3_ax[MAX_CELLS];
    uint8_t opp_w3_ax[MAX_CELLS];
    uint8_t my_w2_ax[MAX_CELLS];
    uint8_t opp_w2_ax[MAX_CELLS];
    uint8_t my_o3[MAX_CELLS];
    uint8_t opp_o3[MAX_CELLS];
    // For PHASE_REMOVE target scoring on opp stones:
    uint8_t opp_stone_l4[MAX_CELLS];
    uint8_t opp_stone_b4[MAX_CELLS];
    uint8_t opp_stone_w3[MAX_CELLS];
    int tot_my_l4;
    int tot_opp_l4;
};

// Compute exact 98 value features (bit-aligned with engine/rich_features.py)
// and optionally fill CellMaps for policy scoring.
// board[r*n + c] is +1 (black), -1 (white), 0 (empty).
inline void extract_all(
    int n,
    const int8_t* __restrict__ board,
    int to_play,     // +1 or -1
    int phase,       // 0=PLACE, 1=CHOOSE_LINE, 2=REMOVE
    int rb,
    int rw,
    int is_bonus,
    float* __restrict__ out_val_feats,
    CellMaps* __restrict__ out_maps = nullptr
) {
    const int hw = n * n;
    int8_t b[MAX_CELLS];
    int my_on = 0, opp_on = 0, emp_cnt = 0;
    for (int i = 0; i < hw; ++i) {
        int8_t v = static_cast<int8_t>(board[i] * to_play);
        b[i] = v;
        if (v == 1) ++my_on;
        else if (v == -1) ++opp_on;
        else ++emp_cnt;
    }

    // Per-cell counters (stack-allocated, zeroed)
    uint8_t my_l4[MAX_CELLS];     std::memset(my_l4, 0, hw);
    uint8_t opp_l4[MAX_CELLS];    std::memset(opp_l4, 0, hw);
    uint8_t my_w3[MAX_CELLS];     std::memset(my_w3, 0, hw);
    uint8_t opp_w3[MAX_CELLS];    std::memset(opp_w3, 0, hw);
    uint8_t my_w2[MAX_CELLS];     std::memset(my_w2, 0, hw);
    uint8_t opp_w2[MAX_CELLS];    std::memset(opp_w2, 0, hw);
    uint8_t my_w1[MAX_CELLS];     std::memset(my_w1, 0, hw);
    uint8_t opp_w1[MAX_CELLS];    std::memset(opp_w1, 0, hw);
    uint8_t my_b4c[MAX_CELLS];    std::memset(my_b4c, 0, hw);
    uint8_t opp_b4c[MAX_CELLS];   std::memset(opp_b4c, 0, hw);
    uint8_t my_w3_ax[MAX_CELLS];  std::memset(my_w3_ax, 0, hw);
    uint8_t opp_w3_ax[MAX_CELLS]; std::memset(opp_w3_ax, 0, hw);
    uint8_t my_w2_ax[MAX_CELLS];  std::memset(my_w2_ax, 0, hw);
    uint8_t opp_w2_ax[MAX_CELLS]; std::memset(opp_w2_ax, 0, hw);
    uint8_t my_o3c[MAX_CELLS];    std::memset(my_o3c, 0, hw);
    uint8_t opp_o3c[MAX_CELLS];   std::memset(opp_o3c, 0, hw);
    uint8_t my_swin[MAX_CELLS];   std::memset(my_swin, 0, hw);
    uint8_t opp_swin[MAX_CELLS];  std::memset(opp_swin, 0, hw);
    uint8_t os_l4[MAX_CELLS];     std::memset(os_l4, 0, hw);
    uint8_t os_b4[MAX_CELLS];     std::memset(os_b4, 0, hw);
    uint8_t os_w3[MAX_CELLS];     std::memset(os_w3, 0, hw);

    int my_w_cnt[5] = {0, 0, 0, 0, 0};
    int opp_w_cnt[5] = {0, 0, 0, 0, 0};
    int my_b4_tot = 0, opp_b4_tot = 0;
    int my_b3_tot = 0, opp_b3_tot = 0;
    int my_o4_tot = 0, opp_o4_tot = 0;
    int my_o3_tot = 0, opp_o3_tot = 0;

    static constexpr int DR[4] = {0, 1, 1, 1};
    static constexpr int DC[4] = {1, 0, 1, -1};

    uint8_t ax_m3[MAX_CELLS], ax_o3[MAX_CELLS], ax_m2[MAX_CELLS], ax_o2[MAX_CELLS];

    for (int d = 0; d < 4; ++d) {
        const int dr = DR[d], dc = DC[d];
        const int step = dr * n + dc;
        const int r0 = 0, r1 = n - 4 * dr;
        const int c0 = (dc >= 0) ? 0 : 4;
        const int c1 = (dc >= 0) ? (n - 4 * dc) : n;

        std::memset(ax_m3, 0, hw);
        std::memset(ax_o3, 0, hw);
        if (out_maps) {
            std::memset(ax_m2, 0, hw);
            std::memset(ax_o2, 0, hw);
        }

        // 5-windows
        for (int r = r0; r < r1; ++r) {
            for (int c = c0; c < c1; ++c) {
                int idx = r * n + c;
                int sm = 0, so = 0;
                for (int k = 0; k < 5; ++k) {
                    int8_t v = b[idx + k * step];
                    sm += (v == 1);
                    so += (v == -1);
                }
                if (so == 0 && sm > 0 && sm <= 4) {
                    ++my_w_cnt[sm];
                    for (int k = 0; k < 5; ++k) {
                        int ci = idx + k * step;
                        ++my_swin[ci];
                        if (sm == 4) ++my_l4[ci];
                        else if (sm == 3) { ++my_w3[ci]; ax_m3[ci] = 1; }
                        else if (sm == 2) { ++my_w2[ci]; if (out_maps) ax_m2[ci] = 1; }
                        else if (sm == 1 && out_maps) ++my_w1[ci];
                    }
                } else if (sm == 0 && so > 0 && so <= 4) {
                    ++opp_w_cnt[so];
                    for (int k = 0; k < 5; ++k) {
                        int ci = idx + k * step;
                        ++opp_swin[ci];
                        if (so == 4) { ++opp_l4[ci]; ++os_l4[ci]; }
                        else if (so == 3) { ++opp_w3[ci]; ++os_w3[ci]; ax_o3[ci] = 1; }
                        else if (so == 2) { ++opp_w2[ci]; if (out_maps) ax_o2[ci] = 1; }
                        else if (so == 1 && out_maps) ++opp_w1[ci];
                    }
                } else if (sm == 4 && so == 1) {
                    ++my_b4_tot;
                    for (int k = 0; k < 5; ++k) ++os_b4[idx + k * step];
                } else if (so == 4 && sm == 1) {
                    ++opp_b4_tot;
                } else if (sm == 3 && so == 1) {
                    ++my_b3_tot;
                    if (out_maps) for (int k = 0; k < 5; ++k) ++my_b4c[idx + k * step];
                } else if (so == 3 && sm == 1) {
                    ++opp_b3_tot;
                    if (out_maps) for (int k = 0; k < 5; ++k) ++opp_b4c[idx + k * step];
                }
            }
        }
        for (int i = 0; i < hw; ++i) {
            my_w3_ax[i] += ax_m3[i];
            opp_w3_ax[i] += ax_o3[i];
            if (out_maps) {
                my_w2_ax[i] += ax_m2[i];
                opp_w2_ax[i] += ax_o2[i];
            }
        }

        // 6-windows
        const int r1_6 = n - 5 * dr;
        const int c0_6 = (dc >= 0) ? 0 : 5;
        const int c1_6 = (dc >= 0) ? (n - 5 * dc) : n;
        for (int r = r0; r < r1_6; ++r) {
            for (int c = c0_6; c < c1_6; ++c) {
                int idx = r * n + c;
                if (b[idx] != 0 || b[idx + 5 * step] != 0) continue;
                int sm = 0, so = 0;
                for (int k = 1; k < 5; ++k) {
                    int8_t v = b[idx + k * step];
                    sm += (v == 1);
                    so += (v == -1);
                }
                if (so == 0) {
                    if (sm == 4) ++my_o4_tot;
                    else if (sm == 3) {
                        ++my_o3_tot;
                        if (out_maps) for (int k = 0; k < 6; ++k) ++my_o3c[idx + k * step];
                    }
                } else if (sm == 0) {
                    if (so == 4) ++opp_o4_tot;
                    else if (so == 3) {
                        ++opp_o3_tot;
                        if (out_maps) for (int k = 0; k < 6; ++k) ++opp_o3c[idx + k * step];
                    }
                }
            }
        }
    }

    // Aggregate per-cell stats + geometry
    int my_l4_cells = 0, opp_l4_cells = 0;
    int my_w3_cells = 0, opp_w3_cells = 0;
    int my_fork3 = 0, opp_fork3 = 0;
    int my_fork2 = 0, opp_fork2 = 0;
    int my_ax_fork3 = 0, opp_ax_fork3 = 0;
    int my_43 = 0, opp_43 = 0;
    int sh_l4_l4 = 0, sh_l4_w3 = 0;
    int my_dead = 0, opp_dead = 0;
    int my_vital = 0, opp_vital = 0;
    int max_rem_ol4 = 0, max_rem_mb4 = 0, max_rem_ow3 = 0;
    int my_libs = 0, opp_libs = 0;
    float my_center = 0.0f, opp_center = 0.0f;
    const float mid = (n - 1) * 0.5f;
    const float inv_n = 1.0f / static_cast<float>(n);

    for (int r = 0; r < n; ++r) {
        const float dr_c = std::fabs(static_cast<float>(r) - mid);
        for (int c = 0; c < n; ++c) {
            const int i = r * n + c;
            const int8_t v = b[i];
            if (v == 0) {
                if (my_l4[i] > 0) ++my_l4_cells;
                if (opp_l4[i] > 0) ++opp_l4_cells;
                if (my_w3[i] > 0) ++my_w3_cells;
                if (opp_w3[i] > 0) ++opp_w3_cells;
                if (my_w3[i] >= 2) ++my_fork3;
                if (opp_w3[i] >= 2) ++opp_fork3;
                if (my_w2[i] >= 3) ++my_fork2;
                if (opp_w2[i] >= 3) ++opp_fork2;
                if (my_w3_ax[i] >= 2) ++my_ax_fork3;
                if (opp_w3_ax[i] >= 2) ++opp_ax_fork3;
                if ((my_l4[i] >= 1 && my_w3[i] >= 1) || my_l4[i] >= 2) ++my_43;
                if ((opp_l4[i] >= 1 && opp_w3[i] >= 1) || opp_l4[i] >= 2) ++opp_43;
                if (my_l4[i] > 0 && opp_l4[i] > 0) ++sh_l4_l4;
                if (my_l4[i] > 0 && opp_w3[i] > 0) ++sh_l4_w3;

                bool adj_m = false, adj_o = false;
                const int rlo = (r > 0) ? r - 1 : 0;
                const int rhi = (r + 1 < n) ? r + 1 : n - 1;
                const int clo = (c > 0) ? c - 1 : 0;
                const int chi = (c + 1 < n) ? c + 1 : n - 1;
                for (int rr = rlo; rr <= rhi; ++rr) {
                    for (int cc = clo; cc <= chi; ++cc) {
                        int8_t nv = b[rr * n + cc];
                        if (nv == 1) adj_m = true;
                        else if (nv == -1) adj_o = true;
                    }
                }
                if (adj_m) ++my_libs;
                if (adj_o) ++opp_libs;
            } else if (v == 1) {
                if (my_swin[i] == 0) ++my_dead;
                my_vital += my_swin[i];
                float cw = 1.0f - (dr_c + std::fabs(static_cast<float>(c) - mid)) * inv_n;
                if (cw > 0.0f) my_center += cw;
            } else {
                if (opp_swin[i] == 0) ++opp_dead;
                opp_vital += opp_swin[i];
                float cw = 1.0f - (dr_c + std::fabs(static_cast<float>(c) - mid)) * inv_n;
                if (cw > 0.0f) opp_center += cw;
                if (os_l4[i] > max_rem_ol4) max_rem_ol4 = os_l4[i];
                if (os_b4[i] > max_rem_mb4) max_rem_mb4 = os_b4[i];
                if (os_w3[i] > max_rem_ow3) max_rem_ow3 = os_w3[i];
            }
        }
    }

    // 2x2, diag_adj, ortho_adj
    int my_2x2 = 0, opp_2x2 = 0;
    int my_diag = 0, opp_diag = 0;
    int my_ortho = 0, opp_ortho = 0;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int8_t v = b[r * n + c];
            if (v == 0) continue;
            if (c + 1 < n && b[r * n + c + 1] == v) {
                if (v == 1) ++my_ortho; else ++opp_ortho;
            }
            if (r + 1 < n && b[(r + 1) * n + c] == v) {
                if (v == 1) ++my_ortho; else ++opp_ortho;
            }
            if (r + 1 < n && c + 1 < n) {
                if (b[(r + 1) * n + c + 1] == v) {
                    if (v == 1) ++my_diag; else ++opp_diag;
                }
                if (b[r * n + c + 1] == v && b[(r + 1) * n + c] == v && b[(r + 1) * n + c + 1] == v) {
                    if (v == 1) ++my_2x2; else ++opp_2x2;
                }
            }
            if (r + 1 < n && c > 0 && b[(r + 1) * n + c - 1] == v) {
                if (v == 1) ++my_diag; else ++opp_diag;
            }
        }
    }

    const float my_res = static_cast<float>(to_play == 1 ? rb : rw);
    const float opp_res = static_cast<float>(to_play == 1 ? rw : rb);
    const float my_on_f = static_cast<float>(my_on);
    const float opp_on_f = static_cast<float>(opp_on);
    const float my_tot = my_res + my_on_f;
    const float opp_tot = opp_res + opp_on_f;
    const float is_blk = (to_play == 1) ? 1.0f : 0.0f;
    const float par_off = (to_play == 1) ? -0.5f : 0.5f;
    const float my_alive = my_on_f - static_cast<float>(my_dead);
    const float opp_alive = opp_on_f - static_cast<float>(opp_dead);
    const float my_l4_f = static_cast<float>(my_l4_cells);
    const float opp_l4_f = static_cast<float>(opp_l4_cells);
    const float my_eff = my_res + 3.0f * (my_l4_f < 2.0f ? my_l4_f : 2.0f);
    const float opp_eff = opp_res + 3.0f * (opp_l4_cells >= 2 ? 1.0f : 0.0f);

    int k = 0;
    out_val_feats[k++] = my_res;
    out_val_feats[k++] = opp_res;
    out_val_feats[k++] = my_res - opp_res;
    out_val_feats[k++] = my_on_f;
    out_val_feats[k++] = opp_on_f;
    out_val_feats[k++] = my_on_f - opp_on_f;
    out_val_feats[k++] = my_tot;
    out_val_feats[k++] = opp_tot;
    out_val_feats[k++] = my_tot - opp_tot;
    out_val_feats[k++] = is_blk;
    out_val_feats[k++] = static_cast<float>(is_bonus);
    out_val_feats[k++] = static_cast<float>(phase);
    out_val_feats[k++] = static_cast<float>(n);
    out_val_feats[k++] = static_cast<float>(emp_cnt) / static_cast<float>(hw);
    out_val_feats[k++] = (my_res < opp_res) ? my_res : opp_res;
    out_val_feats[k++] = (my_res > opp_res) ? my_res : opp_res;
    out_val_feats[k++] = (my_tot - opp_tot) + par_off;
    out_val_feats[k++] = (my_res - opp_res) + par_off;
    out_val_feats[k++] = (my_res == 0.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_res == 0.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (my_res <= 1.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (my_res <= 3.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (my_res <= 5.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_res <= 1.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_res <= 3.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_res <= 5.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = static_cast<float>(my_w_cnt[1]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[2]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[3]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[4]);
    out_val_feats[k++] = static_cast<float>(opp_w_cnt[1]);
    out_val_feats[k++] = static_cast<float>(opp_w_cnt[2]);
    out_val_feats[k++] = static_cast<float>(opp_w_cnt[3]);
    out_val_feats[k++] = static_cast<float>(opp_w_cnt[4]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[2] - opp_w_cnt[2]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[3] - opp_w_cnt[3]);
    out_val_feats[k++] = static_cast<float>(my_w_cnt[4] - opp_w_cnt[4]);
    out_val_feats[k++] = static_cast<float>(my_b4_tot);
    out_val_feats[k++] = static_cast<float>(opp_b4_tot);
    out_val_feats[k++] = static_cast<float>(my_b4_tot - opp_b4_tot);
    out_val_feats[k++] = static_cast<float>(my_b3_tot);
    out_val_feats[k++] = static_cast<float>(opp_b3_tot);
    out_val_feats[k++] = my_l4_f;
    out_val_feats[k++] = opp_l4_f;
    out_val_feats[k++] = my_l4_f - opp_l4_f;
    out_val_feats[k++] = (my_l4_cells >= 2) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_l4_cells >= 2) ? 1.0f : 0.0f;
    out_val_feats[k++] = static_cast<float>(my_w3_cells);
    out_val_feats[k++] = static_cast<float>(opp_w3_cells);
    out_val_feats[k++] = static_cast<float>(my_fork3);
    out_val_feats[k++] = static_cast<float>(opp_fork3);
    out_val_feats[k++] = static_cast<float>(my_fork3 - opp_fork3);
    out_val_feats[k++] = static_cast<float>(my_fork2);
    out_val_feats[k++] = static_cast<float>(opp_fork2);
    out_val_feats[k++] = static_cast<float>(my_ax_fork3);
    out_val_feats[k++] = static_cast<float>(opp_ax_fork3);
    out_val_feats[k++] = static_cast<float>(my_43);
    out_val_feats[k++] = static_cast<float>(opp_43);
    out_val_feats[k++] = static_cast<float>(sh_l4_l4);
    out_val_feats[k++] = static_cast<float>(sh_l4_w3);
    out_val_feats[k++] = static_cast<float>(my_o4_tot);
    out_val_feats[k++] = static_cast<float>(opp_o4_tot);
    out_val_feats[k++] = static_cast<float>(my_o3_tot);
    out_val_feats[k++] = static_cast<float>(opp_o3_tot);
    out_val_feats[k++] = static_cast<float>(my_o3_tot - opp_o3_tot);
    out_val_feats[k++] = static_cast<float>(my_dead);
    out_val_feats[k++] = static_cast<float>(opp_dead);
    out_val_feats[k++] = static_cast<float>(my_dead - opp_dead);
    out_val_feats[k++] = my_alive;
    out_val_feats[k++] = opp_alive;
    out_val_feats[k++] = my_alive - opp_alive;
    out_val_feats[k++] = my_alive / (my_on_f + 1.0f);
    out_val_feats[k++] = opp_alive / (opp_on_f + 1.0f);
    out_val_feats[k++] = static_cast<float>(my_vital);
    out_val_feats[k++] = static_cast<float>(opp_vital);
    out_val_feats[k++] = static_cast<float>(my_vital - opp_vital);
    out_val_feats[k++] = static_cast<float>(my_2x2);
    out_val_feats[k++] = static_cast<float>(opp_2x2);
    out_val_feats[k++] = static_cast<float>(my_diag);
    out_val_feats[k++] = static_cast<float>(opp_diag);
    out_val_feats[k++] = static_cast<float>(my_ortho);
    out_val_feats[k++] = static_cast<float>(opp_ortho);
    out_val_feats[k++] = my_center;
    out_val_feats[k++] = opp_center;
    out_val_feats[k++] = my_center - opp_center;
    out_val_feats[k++] = static_cast<float>(my_libs);
    out_val_feats[k++] = static_cast<float>(opp_libs);
    out_val_feats[k++] = (phase == 0 && opp_res == 0.0f && my_res >= 1.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (phase == 0 && my_l4_cells >= 1 && my_res >= 1.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = (opp_l4_cells >= 2 && opp_res >= 1.0f) ? 1.0f : 0.0f;
    out_val_feats[k++] = my_eff;
    out_val_feats[k++] = opp_eff;
    out_val_feats[k++] = my_eff - opp_eff;
    out_val_feats[k++] = (my_l4_cells >= 1) ? static_cast<float>(my_b4_tot) : 0.0f;
    out_val_feats[k++] = (opp_l4_cells >= 1) ? static_cast<float>(opp_b4_tot) : 0.0f;
    out_val_feats[k++] = static_cast<float>(max_rem_ol4);
    out_val_feats[k++] = static_cast<float>(max_rem_mb4);
    out_val_feats[k++] = static_cast<float>(max_rem_ow3);

    if (out_maps) {
        std::memcpy(out_maps->my_l4, my_l4, hw);
        std::memcpy(out_maps->opp_l4, opp_l4, hw);
        std::memcpy(out_maps->my_w3, my_w3, hw);
        std::memcpy(out_maps->opp_w3, opp_w3, hw);
        std::memcpy(out_maps->my_w2, my_w2, hw);
        std::memcpy(out_maps->opp_w2, opp_w2, hw);
        std::memcpy(out_maps->my_w1, my_w1, hw);
        std::memcpy(out_maps->opp_w1, opp_w1, hw);
        std::memcpy(out_maps->my_b4_cell, my_b4c, hw);
        std::memcpy(out_maps->opp_b4_cell, opp_b4c, hw);
        std::memcpy(out_maps->my_w3_ax, my_w3_ax, hw);
        std::memcpy(out_maps->opp_w3_ax, opp_w3_ax, hw);
        std::memcpy(out_maps->my_w2_ax, my_w2_ax, hw);
        std::memcpy(out_maps->opp_w2_ax, opp_w2_ax, hw);
        std::memcpy(out_maps->my_o3, my_o3c, hw);
        std::memcpy(out_maps->opp_o3, opp_o3c, hw);
        std::memcpy(out_maps->opp_stone_l4, os_l4, hw);
        std::memcpy(out_maps->opp_stone_b4, os_b4, hw);
        std::memcpy(out_maps->opp_stone_w3, os_w3, hw);
        out_maps->tot_my_l4 = my_l4_cells;
        out_maps->tot_opp_l4 = opp_l4_cells;
    }
}

// Fill the 34 policy features for a single candidate empty cell a = r*n + c.
inline void extract_cell_policy_feats(
    int n,
    const int8_t* __restrict__ board,
    int to_play,
    int rb,
    int rw,
    int is_bonus,
    int last_place_idx,
    const CellMaps& m,
    int a,
    float* __restrict__ out_f
) {
    const int r = a / n, c = a % n;
    int mao = 0, oao = 0, mad = 0, oad = 0, ma2 = 0, oa2 = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        int rr = r + dr;
        if (rr < 0 || rr >= n) continue;
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc;
            if (cc < 0 || cc >= n) continue;
            int v = board[rr * n + cc] * to_play;
            if (v == 1) {
                if (dr == 0 || dc == 0) ++mao; else ++mad;
            } else if (v == -1) {
                if (dr == 0 || dc == 0) ++oao; else ++oad;
            }
        }
    }
    for (int dr = -2; dr <= 2; ++dr) {
        int rr = r + dr;
        if (rr < 0 || rr >= n) continue;
        for (int dc = -2; dc <= 2; ++dc) {
            if (std::max(std::abs(dr), std::abs(dc)) != 2) continue;
            int cc = c + dc;
            if (cc < 0 || cc >= n) continue;
            int v = board[rr * n + cc] * to_play;
            if (v == 1) ++ma2;
            else if (v == -1) ++oa2;
        }
    }
    int m2x2 = 0;
    for (int dr = -1; dr <= 0; ++dr) {
        int r1 = r + dr;
        if (r1 < 0 || r1 + 1 >= n) continue;
        for (int dc = -1; dc <= 0; ++dc) {
            int c1 = c + dc;
            if (c1 < 0 || c1 + 1 >= n) continue;
            int cnt = (board[r1 * n + c1] * to_play == 1)
                    + (board[r1 * n + c1 + 1] * to_play == 1)
                    + (board[(r1 + 1) * n + c1] * to_play == 1)
                    + (board[(r1 + 1) * n + c1 + 1] * to_play == 1);
            if (cnt == 3) m2x2 = 1;
        }
    }
    const float mid = (n - 1) * 0.5f;
    const float dcen = (std::fabs(static_cast<float>(r) - mid) + std::fabs(static_cast<float>(c) - mid)) / static_cast<float>(n);
    float dlast = 10.0f;
    if (last_place_idx >= 0 && last_place_idx < n * n) {
        int lr = last_place_idx / n, lc = last_place_idx % n;
        int d = std::max(std::abs(r - lr), std::abs(c - lc));
        dlast = static_cast<float>(d < 10 ? d : 10);
    }
    const float my_res = static_cast<float>(to_play == 1 ? rb : rw);
    const float opp_res = static_cast<float>(to_play == 1 ? rw : rb);

    int k = 0;
    out_f[k++] = static_cast<float>(m.my_l4[a]);
    out_f[k++] = static_cast<float>(m.opp_l4[a]);
    out_f[k++] = static_cast<float>(m.my_w3[a]);
    out_f[k++] = static_cast<float>(m.opp_w3[a]);
    out_f[k++] = static_cast<float>(m.my_w2[a]);
    out_f[k++] = static_cast<float>(m.opp_w2[a]);
    out_f[k++] = static_cast<float>(m.my_w1[a]);
    out_f[k++] = static_cast<float>(m.opp_w1[a]);
    out_f[k++] = static_cast<float>(m.my_b4_cell[a]);
    out_f[k++] = static_cast<float>(m.opp_b4_cell[a]);
    out_f[k++] = static_cast<float>(m.my_w3_ax[a]);
    out_f[k++] = static_cast<float>(m.opp_w3_ax[a]);
    out_f[k++] = static_cast<float>(m.my_w2_ax[a]);
    out_f[k++] = static_cast<float>(m.opp_w2_ax[a]);
    out_f[k++] = static_cast<float>(m.my_o3[a]);
    out_f[k++] = static_cast<float>(m.opp_o3[a]);
    out_f[k++] = static_cast<float>(mao);
    out_f[k++] = static_cast<float>(oao);
    out_f[k++] = static_cast<float>(mad);
    out_f[k++] = static_cast<float>(oad);
    out_f[k++] = static_cast<float>(ma2);
    out_f[k++] = static_cast<float>(oa2);
    out_f[k++] = static_cast<float>(m2x2);
    out_f[k++] = dcen;
    out_f[k++] = dlast;
    out_f[k++] = (r == 0 || r == n - 1 || c == 0 || c == n - 1) ? 1.0f : 0.0f;
    out_f[k++] = (r <= 1 || r >= n - 2 || c <= 1 || c >= n - 2) ? 1.0f : 0.0f;
    out_f[k++] = my_res;
    out_f[k++] = opp_res;
    out_f[k++] = (to_play == 1) ? 1.0f : 0.0f;
    out_f[k++] = static_cast<float>(is_bonus);
    out_f[k++] = static_cast<float>(m.tot_my_l4);
    out_f[k++] = static_cast<float>(m.tot_opp_l4);
    out_f[k++] = static_cast<float>(n);
}


static constexpr int NUM_REMOVE_FEATS = 24;

// Fill 24 policy features for removing a single enemy stone at a = r*n + c.
inline void extract_remove_policy_feats(
    int n,
    const int8_t* __restrict__ board,
    int to_play,
    int rb,
    int rw,
    int is_bonus,
    int last_place_idx,
    const CellMaps& m,
    int a,
    float* __restrict__ out_f
) {
    const int r = a / n, c = a % n;
    int mao = 0, oao = 0, mad = 0, oad = 0, emp8 = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        int rr = r + dr;
        if (rr < 0 || rr >= n) continue;
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc;
            if (cc < 0 || cc >= n) continue;
            int v = board[rr * n + cc] * to_play;
            if (v == 1) { if (dr == 0 || dc == 0) ++mao; else ++mad; }
            else if (v == -1) { if (dr == 0 || dc == 0) ++oao; else ++oad; }
            else ++emp8;
        }
    }

    // Scan all 5-windows passing through `a` across 4 directions:
    // Count how many enemy windows this stone participates in (opp_w2, opp_vital)
    // AND how many of MY windows removing this enemy stone UNBLOCKS (unblock_my_w4/w3/w2)!
    int unblock_my_w4 = 0, unblock_my_w3 = 0, unblock_my_w2 = 0;
    int opp_w2 = 0, opp_vital = 0, opp_axes_w3 = 0;
    static const int DR[4] = {0, 1, 1, 1};
    static const int DC[4] = {1, 0, 1, -1};
    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        int axis_o3 = 0;
        for (int off = -4; off <= 0; ++off) {
            int r0 = r + off * dr, c0 = c + off * dc;
            int r4 = r0 + 4 * dr, c4 = c0 + 4 * dc;
            if (r0 < 0 || r0 >= n || c0 < 0 || c0 >= n) continue;
            if (r4 < 0 || r4 >= n || c4 < 0 || c4 >= n) continue;
            int sm = 0, so = 0;
            for (int k = 0; k < 5; ++k) {
                int v = board[(r0 + k * dr) * n + (c0 + k * dc)] * to_play;
                if (v == 1) ++sm;
                else if (v == -1) ++so;
            }
            // Enemy-only window (sm == 0, so >= 1 since `a` is enemy)
            if (sm == 0) {
                ++opp_vital;
                if (so == 2) ++opp_w2;
                if (so >= 3) axis_o3 = 1;
            }
            // Purely blocked by THIS single enemy stone (so == 1, sm >= 2)
            if (so == 1) {
                if (sm == 4) ++unblock_my_w4;
                else if (sm == 3) ++unblock_my_w3;
                else if (sm == 2) ++unblock_my_w2;
            }
        }
        opp_axes_w3 += axis_o3;
    }

    const float mid = (n - 1) * 0.5f;
    const float dcen = (std::fabs(static_cast<float>(r) - mid) + std::fabs(static_cast<float>(c) - mid)) / static_cast<float>(n);
    float dlast = 10.0f;
    if (last_place_idx >= 0 && last_place_idx < n * n) {
        int lr = last_place_idx / n, lc = last_place_idx % n;
        int dist = std::max(std::abs(r - lr), std::abs(c - lc));
        dlast = static_cast<float>(dist < 10 ? dist : 10);
    }
    const float my_res = static_cast<float>(to_play == 1 ? rb : rw);
    const float opp_res = static_cast<float>(to_play == 1 ? rw : rb);

    int k = 0;
    out_f[k++] = static_cast<float>(m.opp_stone_b4[a]);
    out_f[k++] = static_cast<float>(m.opp_stone_l4[a]);
    out_f[k++] = static_cast<float>(m.opp_stone_w3[a]);
    out_f[k++] = static_cast<float>(opp_w2);
    out_f[k++] = static_cast<float>(opp_vital);
    out_f[k++] = static_cast<float>(opp_axes_w3);
    out_f[k++] = static_cast<float>(unblock_my_w4);
    out_f[k++] = static_cast<float>(unblock_my_w3);
    out_f[k++] = static_cast<float>(unblock_my_w2);
    out_f[k++] = static_cast<float>(mao);
    out_f[k++] = static_cast<float>(mad);
    out_f[k++] = static_cast<float>(oao);
    out_f[k++] = static_cast<float>(oad);
    out_f[k++] = static_cast<float>(emp8);
    out_f[k++] = dcen;
    out_f[k++] = dlast;
    out_f[k++] = my_res;
    out_f[k++] = opp_res;
    out_f[k++] = my_res - opp_res;
    out_f[k++] = (to_play == 1) ? 1.0f : 0.0f;
    out_f[k++] = static_cast<float>(is_bonus);
    out_f[k++] = static_cast<float>(n);
    out_f[k++] = static_cast<float>(m.tot_my_l4);
    out_f[k++] = static_cast<float>(m.tot_opp_l4);
}


static constexpr int NUM_EXTRA_FEATS = 22;

// Extract 22 additional tactical & spatial features (choked/free stones, spread, border,
// safe_l4, unblock_w4, quadrant threat max/min) in ~1.5 us.
inline void extract_extra_22(
    int n,
    const int8_t* __restrict__ board,
    int to_play,
    const CellMaps& m,
    float* __restrict__ out22
) {
    const int hw = n * n;
    const float inv_n = 1.0f / static_cast<float>(n);
    const int half = n / 2;

    int my_choked = 0, opp_choked = 0;
    int my_free = 0, opp_free = 0;
    int my_border = 0, opp_border = 0;
    int my_cnt = 0, opp_cnt = 0;
    float mr_sum = 0.0f, mc_sum = 0.0f, mr_sq = 0.0f, mc_sq = 0.0f;
    float or_sum = 0.0f, oc_sum = 0.0f, or_sq = 0.0f, oc_sq = 0.0f;
    int my_safe_l4 = 0, opp_safe_l4 = 0;
    float my_q[4] = {0, 0, 0, 0};
    float opp_q[4] = {0, 0, 0, 0};

    for (int r = 0; r < n; ++r) {
        int qr = (r >= half) ? 2 : 0;
        for (int c = 0; c < n; ++c) {
            int i = r * n + c;
            int v = board[i] * to_play;
            int q = qr + ((c >= half) ? 1 : 0);
            if (v == 0) {
                if (m.my_l4[i] > 0 && m.opp_l4[i] == 0) ++my_safe_l4;
                if (m.opp_l4[i] > 0 && m.my_l4[i] == 0) ++opp_safe_l4;
                my_q[q] += 2.0f * m.my_l4[i] + 1.0f * m.my_w3[i] + 0.25f * m.my_w2[i];
                opp_q[q] += 2.0f * m.opp_l4[i] + 1.0f * m.opp_w3[i] + 0.25f * m.opp_w2[i];
            } else {
                int emp8 = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr; if (rr < 0 || rr >= n) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int cc = c + dc; if (cc < 0 || cc >= n) continue;
                        if (board[rr * n + cc] == 0) ++emp8;
                    }
                }
                int is_b = (r == 0 || r == n - 1 || c == 0 || c == n - 1) ? 1 : 0;
                if (v == 1) {
                    ++my_cnt;
                    if (emp8 <= 1) ++my_choked;
                    if (emp8 >= 4) ++my_free;
                    my_border += is_b;
                    float fr = static_cast<float>(r), fc = static_cast<float>(c);
                    mr_sum += fr; mc_sum += fc; mr_sq += fr * fr; mc_sq += fc * fc;
                } else {
                    ++opp_cnt;
                    if (emp8 <= 1) ++opp_choked;
                    if (emp8 >= 4) ++opp_free;
                    opp_border += is_b;
                    float fr = static_cast<float>(r), fc = static_cast<float>(c);
                    or_sum += fr; oc_sum += fc; or_sq += fr * fr; oc_sq += fc * fc;
                }
            }
        }
    }

    // Count 5-windows with (4 my + 1 opp) or (4 opp + 1 my) — chain-unblock bombs!
    int my_ub4 = 0, opp_ub4 = 0;
    static const int DR[4] = {0, 1, 1, 1};
    static const int DC[4] = {1, 0, 1, -1};
    for (int d = 0; d < 4; ++d) {
        int dr = DR[d], dc = DC[d];
        int step = dr * n + dc;
        int r_end = (dr == 0) ? n : (n - 4);
        int c_beg = (dc < 0) ? 4 : 0;
        int c_end = (dc > 0) ? (n - 4) : n;
        for (int r = 0; r < r_end; ++r) {
            for (int c = c_beg; c < c_end; ++c) {
                int idx = r * n + c;
                int sm = 0, so = 0;
                for (int k = 0; k < 5; ++k) {
                    int v = board[idx + k * step] * to_play;
                    sm += (v == 1);
                    so += (v == -1);
                }
                if (sm == 4 && so == 1) ++my_ub4;
                else if (so == 4 && sm == 1) ++opp_ub4;
            }
        }
    }

    auto std_norm = [&](int cnt, float s, float sq) -> float {
        if (cnt <= 1) return 0.0f;
        float mu = s / static_cast<float>(cnt);
        float var = sq / static_cast<float>(cnt) - mu * mu;
        return (var > 0.0f ? std::sqrt(var) : 0.0f) * inv_n;
    };
    float msr = std_norm(my_cnt, mr_sum, mr_sq);
    float msc = std_norm(my_cnt, mc_sum, mc_sq);
    float osr = std_norm(opp_cnt, or_sum, or_sq);
    float osc = std_norm(opp_cnt, oc_sum, oc_sq);

    float mq_max = std::max(std::max(my_q[0], my_q[1]), std::max(my_q[2], my_q[3]));
    float mq_min = std::min(std::min(my_q[0], my_q[1]), std::min(my_q[2], my_q[3]));
    float oq_max = std::max(std::max(opp_q[0], opp_q[1]), std::max(opp_q[2], opp_q[3]));
    float oq_min = std::min(std::min(opp_q[0], opp_q[1]), std::min(opp_q[2], opp_q[3]));

    int k = 0;
    out22[k++] = static_cast<float>(my_choked);
    out22[k++] = static_cast<float>(opp_choked);
    out22[k++] = static_cast<float>(my_choked - opp_choked);
    out22[k++] = static_cast<float>(my_free);
    out22[k++] = static_cast<float>(opp_free);
    out22[k++] = static_cast<float>(my_free - opp_free);
    out22[k++] = msr;
    out22[k++] = msc;
    out22[k++] = osr;
    out22[k++] = osc;
    out22[k++] = (msr + msc) - (osr + osc);
    out22[k++] = static_cast<float>(my_border);
    out22[k++] = static_cast<float>(opp_border);
    out22[k++] = static_cast<float>(my_border - opp_border);
    out22[k++] = static_cast<float>(my_safe_l4);
    out22[k++] = static_cast<float>(opp_safe_l4);
    out22[k++] = static_cast<float>(my_ub4);
    out22[k++] = static_cast<float>(opp_ub4);
    out22[k++] = mq_max;
    out22[k++] = mq_min;
    out22[k++] = oq_max;
    out22[k++] = oq_min;
}


static constexpr int NUM_TACTICAL_FEATS = 20;

// 20 high-signal tactical fork, peak-threat & endgame-parity features (~0.4 us).
inline void extract_tactical_20(
    int n,
    const int8_t* __restrict__ board,
    int to_play,
    int rb,
    int rw,
    const CellMaps& m,
    float* __restrict__ out20
) {
    const int hw = n * n;
    int my_dl4 = 0, opp_dl4 = 0;
    int my_f43 = 0, opp_f43 = 0;
    int my_dw3 = 0, opp_dw3 = 0;
    int my_f32 = 0, opp_f32 = 0;
    int my_l4_cells = 0, opp_l4_cells = 0;
    int stones = 0;

    float max1_m = 0.0f, max2_m = 0.0f;
    float max1_o = 0.0f, max2_o = 0.0f;
    float max_dual = 0.0f;

    for (int i = 0; i < hw; ++i) {
        if (board[i] != 0) {
            ++stones;
            continue;
        }
        int ml4 = m.my_l4[i], ol4 = m.opp_l4[i];
        int mw3 = m.my_w3[i], ow3 = m.opp_w3[i];
        int mw2 = m.my_w2[i], ow2 = m.opp_w2[i];

        if (ml4 > 0) {
            ++my_l4_cells;
            if (ml4 >= 2) ++my_dl4;
            if (mw3 >= 1) ++my_f43;
        }
        if (ol4 > 0) {
            ++opp_l4_cells;
            if (ol4 >= 2) ++opp_dl4;
            if (ow3 >= 1) ++opp_f43;
        }
        if (mw3 >= 2) ++my_dw3;
        if (ow3 >= 2) ++opp_dw3;
        if (mw3 >= 1 && mw2 >= 2) ++my_f32;
        if (ow3 >= 1 && ow2 >= 2) ++opp_f32;

        float tm = 16.0f * ml4 + 4.0f * mw3 + static_cast<float>(mw2);
        float to = 16.0f * ol4 + 4.0f * ow3 + static_cast<float>(ow2);
        if (tm > max1_m) { max2_m = max1_m; max1_m = tm; }
        else if (tm > max2_m) { max2_m = tm; }
        if (to > max1_o) { max2_o = max1_o; max1_o = to; }
        else if (to > max2_o) { max2_o = to; }
        float td = tm + to;
        if (td > max_dual) max_dual = td;
    }

    int my_res = (to_play == 1) ? rb : rw;
    int opp_res = (to_play == 1) ? rw : rb;
    float is_white = (to_play == -1) ? 1.0f : 0.0f;
    float eff_res_parity = static_cast<float>(my_res - opp_res) + (to_play == -1 ? 0.5f : -0.5f);
    float res_ratio = static_cast<float>(my_res + 1) / static_cast<float>(opp_res + 1);
    float tempo_cap = (my_l4_cells >= 1) ? 1.0f : ((opp_l4_cells >= 2) ? -1.0f : ((opp_l4_cells == 1) ? -0.5f : 0.0f));
    float fill_ratio = static_cast<float>(stones) / static_cast<float>(hw);

    int k = 0;
    out20[k++] = static_cast<float>(my_dl4);
    out20[k++] = static_cast<float>(opp_dl4);
    out20[k++] = static_cast<float>(my_f43);
    out20[k++] = static_cast<float>(opp_f43);
    out20[k++] = static_cast<float>(my_dw3);
    out20[k++] = static_cast<float>(opp_dw3);
    out20[k++] = static_cast<float>(my_f32);
    out20[k++] = static_cast<float>(opp_f32);
    out20[k++] = (my_l4_cells >= 2) ? 1.0f : 0.0f;
    out20[k++] = (opp_l4_cells >= 2) ? 1.0f : 0.0f;
    out20[k++] = max1_m;
    out20[k++] = max2_m;
    out20[k++] = max1_o;
    out20[k++] = max2_o;
    out20[k++] = max_dual;
    out20[k++] = is_white;
    out20[k++] = eff_res_parity;
    out20[k++] = res_ratio;
    out20[k++] = tempo_cap;
    out20[k++] = fill_ratio;
}

} // namespace cge_feat
