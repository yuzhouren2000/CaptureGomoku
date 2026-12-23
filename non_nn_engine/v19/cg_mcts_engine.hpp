#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "cg_engine.hpp"
#include "fast_features.hpp"
#include "ntuple_lut.hpp"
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
    int8_t expanded;    // 0 = value-only leaf, 1 = edges populated
    int32_t visits;
    float terminal_val; // from this node's to_play perspective
    float init_val;     // leaf eval from this node's to_play perspective
    double value_sum;   // accumulated value from THIS node's to_play perspective
};

class MCTSWorker {
public:
    static constexpr int MAX_NODES = 260000;
    static constexpr int MAX_EDGES = 3200000;

    std::vector<MNode> nodes;
    std::vector<MEdge> edges;

    float c_puct = 1.40f;
    float fpu_reduction = 0.22f;
    float policy_temp = 0.85f;
    int max_place_root = 30;
    int max_place_inner = 16;
    int max_prefilter = 44;
    int max_remove_cands = 18;

    MCTSWorker() {
        nodes.reserve(MAX_NODES);
        edges.reserve(MAX_EDGES);
    }

    void clear() {
        nodes.clear();
        edges.clear();
    }

    // Fast value-only leaf evaluation (skips policy & CellMaps!).
    // Returns value in [-1, +1] from fb.to_play's perspective.
    float eval_leaf(int node_idx, const cge::FastBoard& fb) {
        MNode& nd = nodes[node_idx];
        nd.to_play = static_cast<int8_t>(fb.to_play);
        nd.edge_start = 0;
        nd.edge_count = 0;
        nd.expanded = 0;
        nd.visits = 0;
        nd.value_sum = 0.0;

        if (fb.done) {
            nd.is_terminal = 1;
            nd.expanded = 1;
            if (fb.winner == fb.to_play) nd.terminal_val = 1.0f;
            else if (fb.winner == -fb.to_play) nd.terminal_val = -1.0f;
            else nd.terminal_val = 0.0f;
            nd.init_val = nd.terminal_val;
            return nd.terminal_val;
        }

        int my_res = (fb.to_play == cge::BLACK) ? fb.reserve_black : fb.reserve_white;
        int opp_res = (fb.to_play == cge::BLACK) ? fb.reserve_white : fb.reserve_black;
        if (node_idx != 0 && fb.phase == cge::PHASE_PLACE) {
            if (my_res <= 0) {
                nd.is_terminal = 1;
                nd.expanded = 1;
                nd.terminal_val = -1.0f;
                nd.init_val = -1.0f;
                return -1.0f;
            }
            if (opp_res <= 0 && my_res >= 1) {
                nd.is_terminal = 1;
                nd.expanded = 1;
                nd.terminal_val = 1.0f;
                nd.init_val = 1.0f;
                return 1.0f;
            }
        }
        nd.is_terminal = 0;

        float vfeats[cge_feat::NUM_VALUE_FEATS + cge_ntuple::NUM_NTUPLE_FEATS];
        cge_feat::extract_all(
            fb.n, fb.board, fb.to_play, fb.phase,
            fb.reserve_black, fb.reserve_white,
            fb.is_bonus_move ? 1 : 0,
            vfeats, nullptr
        );
        cge_ntuple::extract_ntuple_feats(
            fb.n, fb.board, fb.to_play,
            fb.reserve_black, fb.reserve_white,
            vfeats + cge_feat::NUM_VALUE_FEATS
        );

        float val = cge_gbdt::predict_raw(vfeats);
        if (val > 0.995f) val = 0.995f;
        else if (val < -0.995f) val = -0.995f;
        nd.init_val = val;
        return val;
    }

    // Populate legal edges with classical priors (called lazily on 2nd visit, or at root).
    void expand_edges(int node_idx, const cge::FastBoard& fb, bool is_root) {
        MNode& nd = nodes[node_idx];
        if (nd.expanded || nd.is_terminal) return;
        nd.expanded = 1;

        struct Cand { int16_t act; float score; int8_t must_keep; };
        Cand cands[cge::MAX_CELLS];
        int nc = 0;
        const int n = fb.n;
        const int hw = fb.nn;

        if (fb.phase == cge::PHASE_CHOOSE_LINE) {
            uint32_t mask = fb.candidate_lines_mask;
            while (mask) {
                int bit = __builtin_ctz(mask);
                mask &= (mask - 1);
                cands[nc++] = {static_cast<int16_t>(hw + bit), 0.0f, 1};
            }
        } else {
            float vfeats_unused[cge_feat::NUM_VALUE_FEATS];
            cge_feat::CellMaps maps;
            cge_feat::extract_all(
                fb.n, fb.board, fb.to_play, fb.phase,
                fb.reserve_black, fb.reserve_white,
                fb.is_bonus_move ? 1 : 0,
                vfeats_unused, &maps
            );

            if (fb.phase == cge::PHASE_PLACE) {
                if (fb.on_board_black + fb.on_board_white == 0) {
                    int mid = n / 2;
                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            int r = mid + dr, c = mid + dc;
                            if (r >= 0 && r < n && c >= 0 && c < n) {
                                float sc = (dr == 0 && dc == 0) ? 2.0f : 0.5f;
                                cands[nc++] = {static_cast<int16_t>(r * n + c), sc, 1};
                            }
                        }
                    }
                } else {
                    // Fast tactical pre-filter before running 64-tree GBDT policy
                    struct RawC { int16_t idx; int32_t pre; int8_t must; };
                    RawC raw[cge::MAX_CELLS];
                    int nr = 0;
                    for (int i = 0; i < hw; ++i) {
                        if (fb.board[i] != 0) continue;
                        uint8_t ml4 = maps.my_l4[i];
                        uint8_t ol4 = maps.opp_l4[i];
                        uint8_t mw3 = maps.my_w3[i];
                        uint8_t ow3 = maps.opp_w3[i];
                        if (fb.near_cnt[i] == 0 && ml4 == 0 && ol4 == 0 && mw3 == 0 && ow3 == 0) {
                            continue;
                        }
                        int8_t must = (ml4 > 0 || ol4 > 0) ? 1 : 0;
                        int32_t pre = (ml4 ? 100000 : 0) + (ol4 ? 90000 : 0)
                                    + static_cast<int32_t>(mw3) * 400 + static_cast<int32_t>(ow3) * 350
                                    + static_cast<int32_t>(maps.my_w2[i]) * 40 + static_cast<int32_t>(maps.opp_w2[i]) * 35
                                    + static_cast<int32_t>(fb.near_cnt[i]) * 5;
                        raw[nr++] = {static_cast<int16_t>(i), pre, must};
                    }
                    int pf_lim = is_root ? (max_prefilter + 16) : max_prefilter;
                    if (nr > pf_lim) {
                        std::nth_element(raw, raw + pf_lim, raw + nr,
                            [](const RawC& a, const RawC& b) { return a.pre > b.pre; });
                        nr = pf_lim;
                    }
                    float pfeats[cge_feat::NUM_POLICY_FEATS];
                    for (int k = 0; k < nr; ++k) {
                        int i = raw[k].idx;
                        cge_feat::extract_cell_policy_feats(
                            n, fb.board, fb.to_play,
                            fb.reserve_black, fb.reserve_white,
                            fb.is_bonus_move ? 1 : 0, fb.last_place_idx,
                            maps, i, pfeats
                        );
                        float sc = cge_policy::score_move(pfeats);
                        // Ensure immediate capture triggers / blocks stay high in ordering
                        if (maps.my_l4[i] > 0) sc += 0.35f;
                        cands[nc++] = {static_cast<int16_t>(i), sc, raw[k].must};
                    }
                    if (nc == 0) {
                        for (int i = 0; i < hw; ++i) {
                            if (fb.board[i] == 0) {
                                cands[nc++] = {static_cast<int16_t>(i), 0.0f, 0};
                                if (nc >= 16) break;
                            }
                        }
                    }
                }
                int limit = is_root ? max_place_root : max_place_inner;
                if (nc > limit) {
                    std::nth_element(cands, cands + limit, cands + nc,
                        [](const Cand& a, const Cand& b) {
                            if (a.must_keep != b.must_keep) return a.must_keep > b.must_keep;
                            return a.score > b.score;
                        });
                    nc = limit;
                }
            } else {
                // PHASE_REMOVE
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
                    cands[nc++] = {static_cast<int16_t>(i), sc, 0};
                }
                if (nc > max_remove_cands) {
                    std::nth_element(cands, cands + max_remove_cands, cands + nc,
                        [](const Cand& a, const Cand& b) { return a.score > b.score; });
                    nc = max_remove_cands;
                }
            }
        }

        if (nc == 0) {
            nd.is_terminal = 1;
            nd.terminal_val = -1.0f;
            return;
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
    }

    void run_search(const cge::FastBoard& root_board, int time_limit_ms,
                    int64_t& out_sims, int& out_depth, uint32_t seed_jitter) {
        auto t0 = std::chrono::steady_clock::now();
        clear();

        cge::FastBoard fb = root_board;
        nodes.push_back(MNode{});
        float root_v = eval_leaf(0, fb);
        nodes[0].visits = 1;
        nodes[0].value_sum = static_cast<double>(root_v);
        expand_edges(0, fb, true);

        if (nodes[0].edge_count <= 1) {
            out_sims = 1;
            out_depth = nodes[0].edge_count;
            return;
        }

        // Tiny deterministic prior jitter for multi-thread diversity
        if (seed_jitter != 0) {
            uint32_t s = seed_jitter * 2654435761u + 1013904223u;
            float sum_p = 0.0f;
            for (int ei = nodes[0].edge_start; ei < nodes[0].edge_start + nodes[0].edge_count; ++ei) {
                s = s * 1664525u + 1013904223u;
                float u = (static_cast<float>((s >> 8) & 0xFFFF) / 65535.0f) * 0.06f - 0.03f;
                edges[ei].prior = std::max(1e-4f, edges[ei].prior * (1.0f + u));
                sum_p += edges[ei].prior;
            }
            float inv = 1.0f / sum_p;
            for (int ei = nodes[0].edge_start; ei < nodes[0].edge_start + nodes[0].edge_count; ++ei) {
                edges[ei].prior *= inv;
            }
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
            if ((sims & 31) == 0 && sims > 0) {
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
                if (nd.is_terminal) {
                    leaf_val = nd.terminal_val;
                    leaf_tp = nd.to_play;
                    break;
                }
                if (!nd.expanded) {
                    expand_edges(cur, fb, cur == 0);
                    if (nd.is_terminal || nd.edge_count == 0) {
                        leaf_val = nd.terminal_val;
                        leaf_tp = nd.to_play;
                        break;
                    }
                }

                float sqrt_n = std::sqrt(static_cast<float>(nd.visits));
                float parent_q = (nd.visits > 0) ? static_cast<float>(nd.value_sum / nd.visits) : nd.init_val;
                float fpu = parent_q - fpu_reduction;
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
                    leaf_val = eval_leaf(new_idx, fb);
                    leaf_tp = nodes[new_idx].to_play;
                    nodes[new_idx].visits = 1;
                    nodes[new_idx].value_sum = static_cast<double>(leaf_val);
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
                pnd.value_sum += static_cast<double>(v_for_parent);
            }
            ++sims;
        }

        out_sims = sims;
        out_depth = max_d;
    }
};

class MCTSEngine {
public:
    static constexpr int NUM_THREADS = 2;
    MCTSWorker workers[NUM_THREADS];

    MCTSEngine() {
        workers[0].c_puct = 1.35f;
        workers[1].c_puct = 1.60f;
    }

    void clear() {
        for (int t = 0; t < NUM_THREADS; ++t) workers[t].clear();
    }

    int search(const cge::FastBoard& root_board, int time_limit_ms,
               int64_t& out_nodes, int& out_depth, int& out_score) {
        int budget = std::max(10, time_limit_ms - 8);
        int64_t sims[NUM_THREADS] = {0, 0};
        int depths[NUM_THREADS] = {0, 0};

        std::thread th([&]() {
            workers[1].run_search(root_board, budget, sims[1], depths[1], 1u);
        });
        workers[0].run_search(root_board, budget, sims[0], depths[0], 0u);
        th.join();

        out_nodes = sims[0] + sims[1];
        out_depth = std::max(depths[0], depths[1]);

        // Aggregate root visits & value_sum across workers by action
        struct Agg { int16_t act; int64_t visits; double vsum; };
        Agg aggs[cge::MAX_CELLS + 24];
        int na = 0;
        for (int t = 0; t < NUM_THREADS; ++t) {
            if (workers[t].nodes.empty()) continue;
            const MNode& r = workers[t].nodes[0];
            for (int ei = r.edge_start; ei < r.edge_start + r.edge_count; ++ei) {
                const MEdge& e = workers[t].edges[ei];
                int found = -1;
                for (int k = 0; k < na; ++k) {
                    if (aggs[k].act == e.action) { found = k; break; }
                }
                if (found < 0) {
                    aggs[na++] = {e.action, e.visits, e.value_sum};
                } else {
                    aggs[found].visits += e.visits;
                    aggs[found].vsum += e.value_sum;
                }
            }
        }

        if (na == 0) {
            out_score = 0;
            return 0;
        }
        int best_k = 0;
        double best_q = (aggs[0].visits > 0) ? (aggs[0].vsum / aggs[0].visits) : -1.0;
        for (int k = 1; k < na; ++k) {
            double q = (aggs[k].visits > 0) ? (aggs[k].vsum / aggs[k].visits) : -1.0;
            if (aggs[k].visits > aggs[best_k].visits ||
                (aggs[k].visits == aggs[best_k].visits && q > best_q)) {
                best_k = k;
                best_q = q;
            }
        }

        out_score = static_cast<int>(best_q * 4000.0);
        return aggs[best_k].act;
    }
};

} // namespace cge_mcts
