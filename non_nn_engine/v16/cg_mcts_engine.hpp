#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cg_engine.hpp"
#include "fast_features.hpp"
#include "gbdt_eval.hpp"
#include "gbdt_policy.hpp"

namespace cge_mcts {

struct MEdge {
    int16_t action;
    float prior;
    int32_t child;      // -1 if unexpanded
    int32_t visits;
    double value_sum;   // accumulated value from PARENT's perspective
};

struct MNode {
    int32_t edge_start;
    int16_t edge_count;
    int8_t to_play;     // +1 or -1
    int8_t is_terminal;
    int32_t visits;
    float terminal_val; // from this node's to_play perspective
    float init_val;     // leaf eval from this node's to_play perspective
};

class MCTSEngine {
public:
    static constexpr int MAX_NODES = 220000;
    static constexpr int MAX_EDGES = 3600000;

    std::vector<MNode> nodes;
    std::vector<MEdge> edges;

    float c_puct = 1.45f;
    float fpu_reduction = 0.18f;
    float policy_temp = 1.0f;
    int max_place_root = 32;
    int max_place_inner = 20;
    int max_remove_cands = 18;

    MCTSEngine() {
        nodes.reserve(MAX_NODES);
        edges.reserve(MAX_EDGES);
    }

    void clear() {
        nodes.clear();
        edges.clear();
    }

    // Expand node at `node_idx` given current board `fb`.
    // Returns leaf value from `fb.to_play`'s perspective in [-1, +1].
    float expand_node(int node_idx, const cge::FastBoard& fb, bool is_root) {
        MNode& nd = nodes[node_idx];
        nd.to_play = static_cast<int8_t>(fb.to_play);
        nd.visits = 0;
        nd.edge_start = static_cast<int32_t>(edges.size());
        nd.edge_count = 0;

        if (fb.done) {
            nd.is_terminal = 1;
            if (fb.winner == fb.to_play) nd.terminal_val = 1.0f;
            else if (fb.winner == -fb.to_play) nd.terminal_val = -1.0f;
            else nd.terminal_val = 0.0f;
            nd.init_val = nd.terminal_val;
            return nd.terminal_val;
        }
        nd.is_terminal = 0;

        // Extract 98 value features + per-cell tactical maps
        float vfeats[cge_feat::NUM_VALUE_FEATS];
        cge_feat::CellMaps maps;
        cge_feat::extract_all(
            fb.n, fb.board, fb.to_play, fb.phase,
            fb.reserve_black, fb.reserve_white,
            fb.is_bonus_move ? 1 : 0,
            vfeats, &maps
        );

        float val = cge_gbdt::predict_raw(vfeats);
        // Exact 1-move win check: in PHASE_PLACE, if opp_res == 0 and my_res >= 1, any move wins!
        int my_res = (fb.to_play == cge::BLACK) ? fb.reserve_black : fb.reserve_white;
        int opp_res = (fb.to_play == cge::BLACK) ? fb.reserve_white : fb.reserve_black;
        if (fb.phase == cge::PHASE_PLACE && opp_res == 0 && my_res >= 1) {
            val = 0.995f;
        } else if (val > 0.995f) {
            val = 0.995f;
        } else if (val < -0.995f) {
            val = -0.995f;
        }
        nd.init_val = val;

        // Build legal edges with classical priors
        struct Cand { int16_t act; float score; };
        Cand cands[cge::MAX_CELLS];
        int nc = 0;
        const int n = fb.n;
        const int hw = fb.nn;

        if (fb.phase == cge::PHASE_PLACE) {
            if (fb.on_board_black + fb.on_board_white == 0) {
                int mid = n / 2;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        int r = mid + dr, c = mid + dc;
                        if (r >= 0 && r < n && c >= 0 && c < n) {
                            float sc = (dr == 0 && dc == 0) ? 2.0f : 0.5f;
                            cands[nc++] = {static_cast<int16_t>(r * n + c), sc};
                        }
                    }
                }
            } else {
                float pfeats[cge_feat::NUM_POLICY_FEATS];
                for (int i = 0; i < hw; ++i) {
                    if (fb.board[i] != 0) continue;
                    // Consider cells within distance 2 of any stone OR with any threat
                    if (fb.near_cnt[i] == 0 && maps.my_l4[i] == 0 && maps.opp_l4[i] == 0 &&
                        maps.my_w3[i] == 0 && maps.opp_w3[i] == 0) {
                        continue;
                    }
                    cge_feat::extract_cell_policy_feats(
                        n, fb.board, fb.to_play,
                        fb.reserve_black, fb.reserve_white,
                        fb.is_bonus_move ? 1 : 0, fb.last_place_idx,
                        maps, i, pfeats
                    );
                    float sc = cge_policy::score_move(pfeats);
                    cands[nc++] = {static_cast<int16_t>(i), sc};
                }
                if (nc == 0) {
                    for (int i = 0; i < hw; ++i) {
                        if (fb.board[i] == 0) {
                            cands[nc++] = {static_cast<int16_t>(i), 0.0f};
                            if (nc >= 16) break;
                        }
                    }
                }
            }
            int limit = is_root ? max_place_root : max_place_inner;
            if (nc > limit) {
                std::nth_element(cands, cands + limit, cands + nc,
                    [](const Cand& a, const Cand& b) { return a.score > b.score; });
                nc = limit;
            }
        } else if (fb.phase == cge::PHASE_REMOVE) {
            const float mid = (n - 1) * 0.5f;
            const float inv_n = 1.0f / static_cast<float>(n);
            for (int i = 0; i < hw; ++i) {
                if (fb.board[i] != -fb.to_play) continue;
                int r = i / n, c = i % n;
                float cw = 1.0f - (std::fabs(r - mid) + std::fabs(c - mid)) * inv_n;
                float sc = 4.5f * static_cast<float>(maps.opp_stone_b4[i])
                         + 3.2f * static_cast<float>(maps.opp_stone_l4[i])
                         + 1.0f * static_cast<float>(maps.opp_stone_w3[i])
                         + 0.4f * cw;
                cands[nc++] = {static_cast<int16_t>(i), sc};
            }
            if (nc > max_remove_cands) {
                std::nth_element(cands, cands + max_remove_cands, cands + nc,
                    [](const Cand& a, const Cand& b) { return a.score > b.score; });
                nc = max_remove_cands;
            }
        } else {
            // PHASE_CHOOSE_LINE
            uint32_t mask = fb.candidate_lines_mask;
            while (mask) {
                int bit = __builtin_ctz(mask);
                mask &= (mask - 1);
                cands[nc++] = {static_cast<int16_t>(hw + bit), 0.0f};
            }
        }

        if (nc == 0) {
            nd.is_terminal = 1;
            nd.terminal_val = -1.0f;
            return -1.0f;
        }

        // Softmax over candidate scores
        float max_s = cands[0].score;
        for (int i = 1; i < nc; ++i) {
            if (cands[i].score > max_s) max_s = cands[i].score;
        }
        float inv_t = 1.0f / policy_temp;
        float sum_e = 0.0f;
        float exps[cge::MAX_CELLS];
        for (int i = 0; i < nc; ++i) {
            float e = std::exp((cands[i].score - max_s) * inv_t);
            exps[i] = e;
            sum_e += e;
        }
        float inv_sum = (sum_e > 1e-12f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(nc));

        nd.edge_start = static_cast<int32_t>(edges.size());
        nd.edge_count = static_cast<int16_t>(nc);
        for (int i = 0; i < nc; ++i) {
            edges.push_back(MEdge{cands[i].act, exps[i] * inv_sum, -1, 0, 0.0});
        }
        return val;
    }

    int search(const cge::FastBoard& root_board, int time_limit_ms,
               int64_t& out_nodes, int& out_depth, int& out_score) {
        auto t0 = std::chrono::steady_clock::now();
        clear();

        cge::FastBoard fb = root_board;
        nodes.push_back(MNode{});
        expand_node(0, fb, true);

        const MNode& root = nodes[0];
        if (root.edge_count == 0) {
            out_nodes = 1; out_depth = 0; out_score = 0;
            return 0;
        }
        if (root.edge_count == 1) {
            out_nodes = 1; out_depth = 1;
            out_score = static_cast<int>(root.init_val * 4000.0f);
            return edges[root.edge_start].action;
        }

        struct PathStep {
            int32_t node_idx;
            int32_t edge_idx;
            cge::UndoInfo undo;
        };
        PathStep path[256];

        int64_t sims = 0;
        int max_d = 0;

        while (true) {
            if ((sims & 63) == 0 && sims > 0) {
                auto now = std::chrono::steady_clock::now();
                int elapsed = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count()
                );
                if (elapsed >= time_limit_ms) break;
                if (static_cast<int>(nodes.size()) >= MAX_NODES - 4 ||
                    static_cast<int>(edges.size()) >= MAX_EDGES - 64) {
                    break;
                }
            }

            int cur = 0;
            int depth = 0;
            float leaf_val = 0.0f;
            int8_t leaf_tp = 0;

            while (depth < 250) {
                MNode& nd = nodes[cur];
                if (nd.is_terminal || nd.edge_count == 0) {
                    leaf_val = nd.terminal_val;
                    leaf_tp = nd.to_play;
                    break;
                }

                // Select best edge via PUCT
                float sqrt_n = std::sqrt(static_cast<float>(nd.visits + 1));
                float fpu = nd.init_val - fpu_reduction;
                if (fpu < -1.0f) fpu = -1.0f;

                int best_e = nd.edge_start;
                float best_u = -1e30f;
                const int e_end = nd.edge_start + nd.edge_count;
                for (int ei = nd.edge_start; ei < e_end; ++ei) {
                    const MEdge& e = edges[ei];
                    float q = (e.visits > 0) ? static_cast<float>(e.value_sum / e.visits) : fpu;
                    float u = q + c_puct * e.prior * sqrt_n / (1.0f + static_cast<float>(e.visits));
                    if (u > best_u) {
                        best_u = u;
                        best_e = ei;
                    }
                }

                path[depth].node_idx = cur;
                path[depth].edge_idx = best_e;
                fb.make_move(edges[best_e].action, path[depth].undo);
                ++depth;

                if (edges[best_e].child < 0) {
                    int new_idx = static_cast<int>(nodes.size());
                    nodes.push_back(MNode{});
                    edges[best_e].child = new_idx;
                    leaf_val = expand_node(new_idx, fb, false);
                    leaf_tp = nodes[new_idx].to_play;
                    nodes[new_idx].visits = 1;
                    break;
                } else {
                    cur = edges[best_e].child;
                }
            }

            if (depth > max_d) max_d = depth;

            // Unmake & backup
            for (int d = depth - 1; d >= 0; --d) {
                fb.unmake_move(path[d].undo);
                MNode& pnd = nodes[path[d].node_idx];
                MEdge& pe = edges[path[d].edge_idx];
                float v_for_parent = (pnd.to_play == leaf_tp) ? leaf_val : -leaf_val;
                pe.visits += 1;
                pe.value_sum += static_cast<double>(v_for_parent);
                pnd.visits += 1;
            }
            ++sims;
        }

        // Pick best root edge by visits (tie-break by Q)
        int best_ei = nodes[0].edge_start;
        int best_vis = -1;
        double best_q = -1e9;
        for (int ei = nodes[0].edge_start; ei < nodes[0].edge_start + nodes[0].edge_count; ++ei) {
            const MEdge& e = edges[ei];
            double q = (e.visits > 0) ? (e.value_sum / e.visits) : -1.0;
            if (e.visits > best_vis || (e.visits == best_vis && q > best_q)) {
                best_vis = e.visits;
                best_q = q;
                best_ei = ei;
            }
        }

        out_nodes = sims;
        out_depth = max_d;
        out_score = static_cast<int>(best_q * 4000.0);
        return edges[best_ei].action;
    }
};

} // namespace cge_mcts
