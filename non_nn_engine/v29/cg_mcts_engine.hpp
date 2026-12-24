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
#include "gomoku_patterns.hpp"
#include "gbdt_eval.hpp"
#include "gbdt_policy.hpp"
#include "gbdt_remove_policy.hpp"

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

inline bool states_equal(const cge::FastBoard& a, const cge::FastBoard& b) {
    if (a.n != b.n || a.to_play != b.to_play || a.phase != b.phase ||
        a.reserve_black != b.reserve_black || a.reserve_white != b.reserve_white ||
        a.is_bonus_move != b.is_bonus_move || a.candidate_lines_mask != b.candidate_lines_mask ||
        a.done != b.done) {
        return false;
    }
    return std::memcmp(a.board, b.board, a.nn) == 0;
}


struct ZobristEvalCache {
    static constexpr uint32_t SIZE = 131072; // 2^17 (~2 MB)
    static constexpr uint32_t MASK = SIZE - 1;
    struct Entry { uint64_t key; float val; int32_t pad; };
    std::vector<Entry> table;
    uint64_t hits = 0, probes = 0;

    static const uint64_t* cell_keys() {
        static uint64_t k[225 * 2];
        static bool init = false;
        if (!init) {
            uint64_t s = 0x9e3779b97f4a7c15ULL;
            auto next = [&]() {
                s += 0x9e3779b97f4a7c15ULL;
                uint64_t z = s;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            for (int i = 0; i < 450; ++i) k[i] = next();
            init = true;
        }
        return k;
    }

    ZobristEvalCache() : table(SIZE, Entry{0ULL, 0.0f, 0}) {}
    void clear() {
        std::memset(table.data(), 0, table.size() * sizeof(Entry));
        hits = 0; probes = 0;
    }

    static inline uint64_t hash_state(const cge::FastBoard& fb) {
        const uint64_t* ck = cell_keys();
        uint64_t h = (static_cast<uint64_t>(fb.n) << 56)
                   ^ (static_cast<uint64_t>(fb.to_play == 1 ? 1 : 2) << 52)
                   ^ (static_cast<uint64_t>(fb.phase) << 48)
                   ^ (static_cast<uint64_t>(fb.reserve_black & 0xFF) << 40)
                   ^ (static_cast<uint64_t>(fb.reserve_white & 0xFF) << 32)
                   ^ (static_cast<uint64_t>(fb.is_bonus_move ? 1 : 0) << 28)
                   ^ (static_cast<uint64_t>(fb.candidate_lines_mask) << 4);
        const int hw = fb.nn;
        const int8_t* b = fb.board;
        for (int i = 0; i < hw; ++i) {
            int8_t v = b[i];
            if (v == 1) h ^= ck[i * 2];
            else if (v == -1) h ^= ck[i * 2 + 1];
        }
        return h ? h : 1ULL;
    }

    inline bool lookup(uint64_t key, float& out_val) {
        ++probes;
        const Entry& e = table[key & MASK];
        if (e.key == key) {
            ++hits;
            out_val = e.val;
            return true;
        }
        return false;
    }

    inline void store(uint64_t key, float val) {
        table[key & MASK] = Entry{key, val, 0};
    }
};

class MCTSWorker {
public:
    static constexpr int MAX_NODES = 280000;
    static constexpr int MAX_EDGES = 3600000;

    std::vector<MNode> nodes;
    std::vector<MEdge> edges;
    std::vector<MNode> tmp_nodes;
    std::vector<MEdge> tmp_edges;

    ZobristEvalCache eval_cache;
    cge::FastBoard prev_root;
    bool has_prev = false;

    float c_puct = 1.25f;
    float fpu_reduction = 0.25f;
    float policy_temp = 0.55f;
    float remove_temp = 0.60f;
    int max_place_root = 28;
    int max_place_inner = 14;
    int max_prefilter = 44;
    int max_remove_cands = 16;

    MCTSWorker() {
        nodes.reserve(MAX_NODES);
        edges.reserve(MAX_EDGES);
        tmp_nodes.reserve(65536);
        tmp_edges.reserve(524288);
    }

    void clear() {
        nodes.clear();
        edges.clear();
        eval_cache.clear();
        has_prev = false;
    }

    // Try to locate `target` within 1..3 plies of `prev_root` in the existing tree.
    int find_reusable_node(const cge::FastBoard& target) {
        if (!has_prev || nodes.empty() || prev_root.n != target.n) return -1;
        if (states_equal(prev_root, target)) return 0;

        cge::FastBoard fb = prev_root;
        const MNode& r0 = nodes[0];
        if (!r0.expanded) return -1;

        for (int e0 = r0.edge_start; e0 < r0.edge_start + r0.edge_count; ++e0) {
            int c1 = edges[e0].child;
            if (c1 < 0 || nodes[c1].visits < 10) continue;
            cge::UndoInfo u1;
            fb.make_move(edges[e0].action, u1);
            if (states_equal(fb, target)) {
                fb.unmake_move(u1);
                return c1;
            }
            const MNode& n1 = nodes[c1];
            if (n1.expanded && !n1.is_terminal) {
                for (int e1 = n1.edge_start; e1 < n1.edge_start + n1.edge_count; ++e1) {
                    int c2 = edges[e1].child;
                    if (c2 < 0 || nodes[c2].visits < 10) continue;
                    cge::UndoInfo u2;
                    fb.make_move(edges[e1].action, u2);
                    if (states_equal(fb, target)) {
                        fb.unmake_move(u2);
                        fb.unmake_move(u1);
                        return c2;
                    }
                    const MNode& n2 = nodes[c2];
                    if (n2.expanded && !n2.is_terminal) {
                        for (int e2 = n2.edge_start; e2 < n2.edge_start + n2.edge_count; ++e2) {
                            int c3 = edges[e2].child;
                            if (c3 < 0 || nodes[c3].visits < 10) continue;
                            cge::UndoInfo u3;
                            fb.make_move(edges[e2].action, u3);
                            if (states_equal(fb, target)) {
                                fb.unmake_move(u3);
                                fb.unmake_move(u2);
                                fb.unmake_move(u1);
                                return c3;
                            }
                            fb.unmake_move(u3);
                        }
                    }
                    fb.unmake_move(u2);
                }
            }
            fb.unmake_move(u1);
        }
        return -1;
    }

    // Compact subtree rooted at `src_root` into `nodes` / `edges` starting at index 0.
    void compact_subtree(int src_root) {
        tmp_nodes.clear();
        tmp_edges.clear();
        struct Item { int32_t old_idx; int32_t new_idx; };
        std::vector<Item> q;
        q.reserve(16384);

        tmp_nodes.push_back(nodes[src_root]);
        q.push_back({src_root, 0});

        size_t head = 0;
        while (head < q.size()) {
            Item it = q[head++];
            const MNode& old_nd = nodes[it.old_idx];
            if (!old_nd.expanded || old_nd.edge_count == 0) {
                tmp_nodes[it.new_idx].edge_start = 0;
                tmp_nodes[it.new_idx].edge_count = 0;
                continue;
            }
            int32_t new_es = static_cast<int32_t>(tmp_edges.size());
            tmp_nodes[it.new_idx].edge_start = new_es;
            tmp_nodes[it.new_idx].edge_count = old_nd.edge_count;
            for (int ei = old_nd.edge_start; ei < old_nd.edge_start + old_nd.edge_count; ++ei) {
                MEdge e = edges[ei];
                if (e.child >= 0 && static_cast<int>(tmp_nodes.size()) < MAX_NODES - 16) {
                    int32_t new_c = static_cast<int32_t>(tmp_nodes.size());
                    tmp_nodes.push_back(nodes[e.child]);
                    q.push_back({e.child, new_c});
                    e.child = new_c;
                } else {
                    e.child = -1;
                }
                tmp_edges.push_back(e);
            }
        }
        nodes.swap(tmp_nodes);
        edges.swap(tmp_edges);
    }

    // Fast value-only leaf evaluation (skips policy & CellMaps!).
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

        uint64_t zkey = ZobristEvalCache::hash_state(fb);
        float cached_val = 0.0f;
        if (node_idx != 0 && eval_cache.lookup(zkey, cached_val)) {
            nd.init_val = cached_val;
            return cached_val;
        }

        float vfeats[cge_feat::NUM_VALUE_FEATS + cge_feat::NUM_EXTRA_FEATS + cge_feat::NUM_TACTICAL_FEATS + cge_pat::NUM_PATTERN_FEATS + cge_ntuple::NUM_NTUPLE_FEATS];
        cge_feat::CellMaps maps;
        cge_feat::extract_all(
            fb.n, fb.board, fb.to_play, fb.phase,
            fb.reserve_black, fb.reserve_white,
            fb.is_bonus_move ? 1 : 0,
            vfeats, &maps
        );
        // Exact 2-ply & 4-ply Endgame Reserve Theorems
        if (node_idx != 0 && fb.phase == cge::PHASE_PLACE) {
            int empty_cnt = fb.nn - fb.on_board_black - fb.on_board_white;
            if (my_res == 1 && opp_res >= 1 && empty_cnt >= 2 && vfeats[3] < 0.5f) {
                nd.is_terminal = 1;
                nd.expanded = 1;
                nd.terminal_val = -1.0f;
                nd.init_val = -1.0f;
                return -1.0f;
            }
            if (my_res >= 2 && opp_res == 1 && empty_cnt >= 3) {
                int opp_l4_cells = 0;
                for (int i = 0; i < fb.nn; ++i) {
                    if (fb.board[i] == 0 && maps.opp_l4[i] > 0) {
                        if (++opp_l4_cells >= 2) break;
                    }
                }
                if (opp_l4_cells <= 1) {
                    nd.is_terminal = 1;
                    nd.expanded = 1;
                    nd.terminal_val = 1.0f;
                    nd.init_val = 1.0f;
                    return 1.0f;
                }
            }
        }
        cge_feat::extract_extra_22(
            fb.n, fb.board, fb.to_play, maps,
            vfeats + cge_feat::NUM_VALUE_FEATS
        );
        cge_feat::extract_tactical_20(
            fb.n, fb.board, fb.to_play,
            fb.reserve_black, fb.reserve_white, maps,
            vfeats + cge_feat::NUM_VALUE_FEATS + cge_feat::NUM_EXTRA_FEATS
        );
        cge_pat::extract_board_patterns(
            fb.n, fb.board, fb.to_play,
            vfeats + cge_feat::NUM_VALUE_FEATS + cge_feat::NUM_EXTRA_FEATS + cge_feat::NUM_TACTICAL_FEATS
        );
        cge_ntuple::extract_ntuple_feats(
            fb.n, fb.board, fb.to_play,
            fb.reserve_black, fb.reserve_white,
            vfeats + cge_feat::NUM_VALUE_FEATS + cge_feat::NUM_EXTRA_FEATS + cge_feat::NUM_TACTICAL_FEATS + cge_pat::NUM_PATTERN_FEATS
        );

        float val = cge_gbdt::predict_raw(vfeats);
        if (val > 0.995f) val = 0.995f;
        else if (val < -0.995f) val = -0.995f;
        eval_cache.store(zkey, val);
        nd.init_val = val;
        return val;
    }

    // Populate legal edges with classical GBDT priors (PHASE_PLACE & PHASE_REMOVE).
    void expand_edges(int node_idx, const cge::FastBoard& fb, int depth) {
        const bool is_root = (depth == 0);
        MNode& nd = nodes[node_idx];
        if (nd.expanded || nd.is_terminal) return;
        nd.expanded = 1;

        struct Cand { int16_t act; float score; int8_t must_keep; };
        Cand cands[cge::MAX_CELLS];
        int nc = 0;
        const int n = fb.n;
        const int hw = fb.nn;
        float temp = policy_temp;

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
                    int pf_lim = is_root ? 44 : ((depth <= 2) ? 24 : 16);
                    int pol_trees = is_root ? 128 : ((depth <= 2) ? 48 : 24);
                    if (nr > pf_lim) {
                        std::nth_element(raw, raw + pf_lim, raw + nr,
                            [](const RawC& a, const RawC& b) { return a.pre > b.pre; });
                        nr = pf_lim;
                    }
                    uint8_t t_board[cge::MAX_CELLS];
                    for (int idx = 0; idx < hw; ++idx) {
                        int8_t v = fb.board[idx];
                        t_board[idx] = (v == fb.to_play) ? 1 : ((v == -fb.to_play) ? 2 : 0);
                    }
                    float pfeats[cge_feat::NUM_POLICY_FEATS + 4 + cge_pat::NUM_CELL_PAT_FEATS];
                    for (int k = 0; k < nr; ++k) {
                        int i = raw[k].idx;
                        cge_feat::extract_cell_policy_feats(
                            n, fb.board, fb.to_play,
                            fb.reserve_black, fb.reserve_white,
                            fb.is_bonus_move ? 1 : 0, fb.last_place_idx,
                            maps, i, pfeats
                        );
                        cge_ntuple::compute_cell_ntuple_deltas(
                            n, t_board,
                            fb.reserve_black, fb.reserve_white,
                            i, pfeats + cge_feat::NUM_POLICY_FEATS
                        );
                        cge_pat::compute_cell_pattern_deltas(
                            n, t_board, i,
                            pfeats + cge_feat::NUM_POLICY_FEATS + 4
                        );
                        float sc = cge_policy::score_move_n(pfeats, pol_trees);
                        if (maps.my_l4[i] > 0) sc += 0.30f;
                        int8_t mk = raw[k].must;
                        if (pfeats[38] > 0.5f || pfeats[42] > 0.5f || pfeats[43] > 0.5f || pfeats[47] > 0.5f) mk = 1;
                        cands[nc++] = {static_cast<int16_t>(i), sc, mk};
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
                int limit = is_root ? 24 : ((depth <= 2) ? 14 : 10);
                if (nc > limit) {
                    std::nth_element(cands, cands + limit, cands + nc,
                        [](const Cand& a, const Cand& b) {
                            if (a.must_keep != b.must_keep) return a.must_keep > b.must_keep;
                            return a.score > b.score;
                        });
                    nc = limit;
                }
            } else {
                // PHASE_REMOVE: dedicated 80-tree LambdaRank GBDT remove policy!
                temp = remove_temp;
                float rfeats[cge_feat::NUM_REMOVE_FEATS];
                for (int i = 0; i < hw; ++i) {
                    if (fb.board[i] != -fb.to_play) continue;
                    cge_feat::extract_remove_policy_feats(
                        n, fb.board, fb.to_play,
                        fb.reserve_black, fb.reserve_white,
                        fb.is_bonus_move ? 1 : 0, fb.last_place_idx,
                        maps, i, rfeats
                    );
                    float sc = cge_remove_policy::score_move(rfeats);
                    int8_t must = (maps.opp_stone_b4[i] > 0 || maps.opp_stone_l4[i] > 0 || rfeats[6] > 0.5f) ? 1 : 0;
                    cands[nc++] = {static_cast<int16_t>(i), sc, must};
                }
                if (nc > max_remove_cands) {
                    std::nth_element(cands, cands + max_remove_cands, cands + nc,
                        [](const Cand& a, const Cand& b) {
                            if (a.must_keep != b.must_keep) return a.must_keep > b.must_keep;
                            return a.score > b.score;
                        });
                    nc = max_remove_cands;
                }
            }
        }

        if (nc == 0) {
            nd.is_terminal = 1;
            nd.terminal_val = -1.0f;
            return;
        }

        float max_s = cands[0].score;
        for (int i = 1; i < nc; ++i) {
            if (cands[i].score > max_s) max_s = cands[i].score;
        }
        float inv_t = 1.0f / temp;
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

        cge::FastBoard fb = root_board;
        int reuse_idx = find_reusable_node(root_board);
        bool reused = false;
        if (reuse_idx > 0 && nodes[reuse_idx].visits >= 20 && !nodes[reuse_idx].is_terminal) {
            compact_subtree(reuse_idx);
            reused = true;
            if (!nodes[0].expanded) {
                expand_edges(0, fb, 0);
            }
        } else {
            nodes.clear();
            edges.clear();
            nodes.push_back(MNode{});
            float root_v = eval_leaf(0, fb);
            nodes[0].visits = 1;
            nodes[0].value_sum = static_cast<double>(root_v);
            expand_edges(0, fb, 0);
        }

        if (nodes[0].edge_count <= 1) {
            out_sims = nodes[0].visits;
            out_depth = nodes[0].edge_count;
            prev_root = root_board;
            has_prev = true;
            return;
        }

        // Tiny deterministic prior jitter on fresh roots for 2-thread diversity
        if (!reused && seed_jitter != 0) {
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
                if (static_cast<int>(nodes.size()) >= MAX_NODES - 8 ||
                    static_cast<int>(edges.size()) >= MAX_EDGES - 96) {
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
                    expand_edges(cur, fb, depth);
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

        out_sims = nodes[0].visits;
        out_depth = max_d;
        prev_root = root_board;
        has_prev = true;
    }
};

class MCTSEngine {
public:
    static constexpr int NUM_THREADS = 2;
    MCTSWorker workers[NUM_THREADS];

    MCTSEngine() {
        workers[0].c_puct = 1.15f;
        workers[1].c_puct = 1.35f;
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
