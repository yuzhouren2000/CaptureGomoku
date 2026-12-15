#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "game.hpp"
#include "mcts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace cg;

namespace {

struct PendingLeaf {
    int slot;
    int sym;
    std::vector<int> path;
};

struct CandidateAnalysis {
    int action;
    int visits;
    int win_rate;
};

struct MoveAnalysis {
    bool available = false;
    int black_win_rate = 0;
    int current_win_rate = 0;
    std::vector<CandidateAnalysis> candidates;
};

// Store probabilities in tenths of a percent to keep replay uploads compact.
int win_rate_from_q(float q) {
    return static_cast<int>(std::lround(std::clamp((1.0f + q) * 500.0f, 0.0f, 1000.0f)));
}

struct SelfPlaySlot {
    GameState state;
    SearchTree tree;
    int target_sims = 0;
    bool is_full_search = false;
    bool move_active = false;
    bool finished = true;
    bool tree_valid = false;
    std::vector<RecordedSample> ep_samples;
    std::vector<int> ep_moves;
    std::vector<MoveAnalysis> ep_analysis;
};

inline py::tuple build_eval_tensors(
    int b,
    int n,
    const std::vector<float>& spatial_buf,
    const std::vector<float>& global_buf,
    const std::vector<int32_t>& phase_buf,
    const std::vector<int32_t>& last_place_buf
) {
    py::array_t<float> sp_arr({b, NUM_SPATIAL_CHANNELS, n, n});
    py::array_t<float> gf_arr({b, NUM_GLOBAL_FEATURES});
    py::array_t<int32_t> ph_arr({b});
    py::array_t<int32_t> lp_arr({b});

    std::memcpy(sp_arr.mutable_data(), spatial_buf.data(), static_cast<size_t>(b) * NUM_SPATIAL_CHANNELS * n * n * sizeof(float));
    std::memcpy(gf_arr.mutable_data(), global_buf.data(), static_cast<size_t>(b) * NUM_GLOBAL_FEATURES * sizeof(float));
    std::memcpy(ph_arr.mutable_data(), phase_buf.data(), static_cast<size_t>(b) * sizeof(int32_t));
    std::memcpy(lp_arr.mutable_data(), last_place_buf.data(), static_cast<size_t>(b) * sizeof(int32_t));

    return py::make_tuple(sp_arr, gf_arr, ph_arr, lp_arr);
}

inline py::tuple call_eval_fn(
    const py::function& eval_fn,
    int b,
    int n,
    const std::vector<float>& spatial_buf,
    const std::vector<float>& global_buf,
    const std::vector<int32_t>& phase_buf,
    const std::vector<int32_t>& last_place_buf
) {
    py::tuple args = build_eval_tensors(b, n, spatial_buf, global_buf, phase_buf, last_place_buf);
    return eval_fn(args[0], args[1], args[2], args[3]).cast<py::tuple>();
}

py::dict run_batched_selfplay(
    int n,
    const std::vector<int>& init_rb_list,
    const std::vector<int>& init_rw_list,
    py::function eval_fn,
    int num_concurrent,
    int full_sims,
    int fast_sims,
    float full_prob,
    float c_puct,
    float fpu_reduction,
    float dirichlet_alpha_scale,
    float dirichlet_eps,
    int temp_moves,
    float late_temp,
    int parallel_leaves,
    int max_plies,
    uint64_t seed,
    py::object launch_fn_obj = py::none(),
    py::object finish_fn_obj = py::none(),
    bool use_d4_eval = true,
    bool use_subtree_reuse = true,
    bool use_forced_playouts = true
) {
    if (init_rb_list.size() != init_rw_list.size() || init_rb_list.empty()) {
        throw std::invalid_argument("init_rb_list and init_rw_list must be non-empty and equal length");
    }
    int total_games = static_cast<int>(init_rb_list.size());
    int slots_n = std::max(1, std::min(num_concurrent, total_games));
    int nn = n * n;
    int action_size = nn + NUM_LINE_ACTIONS;
    int sp_stride = NUM_SPATIAL_CHANNELS * nn;

    bool use_async = (!launch_fn_obj.is_none() && !finish_fn_obj.is_none() && slots_n >= 4);
    py::function launch_fn = use_async ? launch_fn_obj.cast<py::function>() : py::function();
    py::function finish_fn = use_async ? finish_fn_obj.cast<py::function>() : py::function();

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

    std::vector<SelfPlaySlot> slots(slots_n);
    int next_game_idx = 0;

    auto start_next_game = [&](int g) {
        if (next_game_idx < total_games) {
            slots[g].state.reset(n, init_rb_list[next_game_idx], init_rw_list[next_game_idx]);
            slots[g].ep_samples.clear();
            slots[g].ep_moves.clear();
            slots[g].ep_analysis.clear();
            slots[g].move_active = false;
            slots[g].finished = false;
            slots[g].tree_valid = false;
            ++next_game_idx;
        } else {
            slots[g].finished = true;
            slots[g].move_active = false;
            slots[g].tree_valid = false;
        }
    };

    for (int g = 0; g < slots_n; ++g) {
        start_next_game(g);
    }

    SelfPlayDataset ds;
    ds.n = n;
    std::vector<int> legal_buf;
    py::list py_summaries;
    struct ReplayEntry {
        int score;
        py::dict data;
    };
    std::vector<ReplayEntry> best_replays;

    auto replay_data = [](const py::dict& summary, const SelfPlaySlot& slot) {
        py::dict replay = summary.attr("copy")().cast<py::dict>();
        replay["moves"] = slot.ep_moves;
        py::list analysis;
        for (const MoveAnalysis& move : slot.ep_analysis) {
            if (!move.available) {
                analysis.append(py::none());
                continue;
            }
            py::list candidates;
            for (const CandidateAnalysis& child : move.candidates) {
                candidates.append(py::make_tuple(child.action, child.visits, child.win_rate));
            }
            analysis.append(py::make_tuple(move.black_win_rate, candidates, move.current_win_rate));
        }
        replay["analysis"] = analysis;
        return replay;
    };

    auto flush_episode = [&](int g) {
        SelfPlaySlot& sl = slots[g];
        int winner = sl.state.done ? sl.state.winner : EMPTY;
        int term_reason = sl.state.done ? sl.state.term_reason : TERM_MAX_PLIES;
        int b_tot = sl.state.total_stones(BLACK);
        int w_tot = sl.state.total_stones(WHITE);
        int total_plies_game = sl.state.ply;

        ds.total_games += 1;
        ds.total_plies += static_cast<double>(total_plies_game);
        if (winner == BLACK) ds.black_wins += 1;
        else if (winner == WHITE) ds.white_wins += 1;
        else ds.draws += 1;

        py::dict gsum;
        gsum["n"] = n;
        gsum["rb"] = sl.state.init_reserve_black;
        gsum["rw"] = sl.state.init_reserve_white;
        gsum["winner"] = winner;
        gsum["plies"] = total_plies_game;
        gsum["term_reason"] = term_reason;
        gsum["captures"] = sl.state.total_captures;
        gsum["max_chain"] = sl.state.max_chain;
        py_summaries.append(gsum);

        int r_score = sl.state.max_chain * 10 + sl.state.total_captures + (winner != EMPTY ? 1 : 0);
        if (best_replays.size() < 4) {
            best_replays.push_back(ReplayEntry{r_score, replay_data(gsum, sl)});
        } else {
            auto min_it = std::min_element(best_replays.begin(), best_replays.end(),
                [](const ReplayEntry& a, const ReplayEntry& b) { return a.score < b.score; });
            if (r_score > min_it->score) {
                *min_it = ReplayEntry{r_score, replay_data(gsum, sl)};
            }
        }

        int ep_len = static_cast<int>(sl.ep_samples.size());
        float z_black = (winner == EMPTY) ? 0.0f : ((winner == BLACK) ? 1.0f : -1.0f);
        std::vector<float> td_black(ep_len, z_black);
        float g_next = z_black;
        for (int idx = ep_len - 1; idx >= 0; --idx) {
            const auto& s = sl.ep_samples[idx];
            td_black[idx] = g_next;
            float q_black = std::max(-1.0f, std::min(1.0f, s.root_q)) * static_cast<float>(s.to_play);
            float lam = (s.train_policy != 0) ? 0.85f : 0.96f;
            g_next = (1.0f - lam) * q_black + lam * g_next;
        }
        for (int idx = 0; idx < ep_len; ++idx) {
            const auto& s = sl.ep_samples[idx];
            float val = (winner == EMPTY) ? 0.0f : ((winner == s.to_play) ? 1.0f : -1.0f);
            int diff = (s.to_play == BLACK) ? (b_tot - w_tot) : (w_tot - b_tot);
            float aux0 = static_cast<float>(diff) / 20.0f;
            float aux1 = std::log1p(static_cast<float>(std::max(0, total_plies_game - s.ply))) / 5.0f;
            float short_q = std::max(-1.0f, std::min(1.0f, td_black[idx] * static_cast<float>(s.to_play)));

            ds.spatial.insert(ds.spatial.end(), s.spatial.begin(), s.spatial.end());
            ds.global_feats.insert(ds.global_feats.end(), s.global_feats.begin(), s.global_feats.end());
            ds.policies.insert(ds.policies.end(), s.policy.begin(), s.policy.end());
            ds.values.push_back(val);
            ds.aux_targets.push_back(aux0);
            ds.aux_targets.push_back(aux1);
            ds.aux_targets.push_back(short_q);
            int32_t opp_mv = -1;
            for (int j = idx + 1; j < ep_len; ++j) {
                const auto& sj = sl.ep_samples[j];
                if (sj.to_play != s.to_play && sj.phase == PHASE_PLACE && sj.action_taken >= 0 && sj.action_taken < nn) {
                    opp_mv = static_cast<int32_t>(sj.action_taken);
                    break;
                }
            }
            const int8_t* fut_board = nullptr;
            int fut_idx = idx + 16;
            if (fut_idx < ep_len && static_cast<int>(sl.ep_samples[fut_idx].board_snapshot.size()) == nn) {
                fut_board = sl.ep_samples[fut_idx].board_snapshot.data();
            } else {
                fut_board = sl.state.board.data();
            }
            for (int c_i = 0; c_i < nn; ++c_i) {
                ds.ownership.push_back(static_cast<int8_t>(fut_board[c_i] * s.to_play));
            }

            ds.last_place_idx.push_back(static_cast<int32_t>(s.last_place_idx));
            ds.phases.push_back(static_cast<int32_t>(s.phase));
            ds.train_policy.push_back(s.train_policy);
            ds.opp_move_idx.push_back(opp_mv);
            ds.num_samples += 1;
        }
        start_next_game(g);
    };

    auto prepare_move = [&](int g) {
        SelfPlaySlot& sl = slots[g];
        while (!sl.state.done && sl.state.ply < max_plies) {
            sl.state.legal_actions(legal_buf);
            if (legal_buf.empty()) {
                sl.state.done = true;
                sl.state.winner = -sl.state.to_play;
                break;
            }
            if (legal_buf.size() == 1) {
                int forced_a = legal_buf[0];
                sl.ep_moves.push_back(forced_a);
                sl.ep_analysis.emplace_back();
                sl.state.step(forced_a);
                if (use_subtree_reuse && sl.tree_valid) {
                    sl.tree_valid = sl.tree.advance_root(forced_a, sl.state);
                }
                continue;
            }
            sl.is_full_search = (uni01(rng) < full_prob);
            if (!use_subtree_reuse || !sl.tree_valid) {
                sl.tree.reset(sl.state);
                sl.tree_valid = true;
            }
            int reused_v = sl.tree.nodes[0].visits;
            if (sl.is_full_search) {
                if (sl.tree.nodes[0].expanded) {
                    sl.tree.apply_root_dirichlet(dirichlet_alpha_scale, dirichlet_eps, rng);
                }
                sl.target_sims = std::max(full_sims, reused_v + std::max(16, full_sims / 2));
            } else {
                sl.target_sims = std::max(fast_sims, reused_v + std::max(8, fast_sims / 2));
            }
            sl.move_active = true;
            return;
        }
        flush_episode(g);
    };

    struct GroupBatch {
        int g_start = 0;
        int g_end = 0;
        std::vector<PendingLeaf> pending;
        std::vector<int> leaf_state_indices;
        std::vector<float> sp_batch;
        std::vector<float> gf_batch;
        std::vector<int32_t> ph_batch;
        std::vector<int32_t> lp_batch;
        std::vector<float> unperm_logits;
        py::object async_handle = py::none();
    };

    int num_groups = use_async ? 2 : 1;
    std::vector<GroupBatch> groups(num_groups);
    if (use_async) {
        int mid = slots_n / 2;
        groups[0].g_start = 0;
        groups[0].g_end = mid;
        groups[1].g_start = mid;
        groups[1].g_end = slots_n;
    } else {
        groups[0].g_start = 0;
        groups[0].g_end = slots_n;
    }

    std::vector<int> tmp_path;
    bool use_vloss = (parallel_leaves > 1);

    auto prepare_group = [&](GroupBatch& gb) -> bool {
        bool any_active = false;
        for (int g = gb.g_start; g < gb.g_end; ++g) {
            if (!slots[g].finished && !slots[g].move_active) {
                prepare_move(g);
            }
            if (!slots[g].finished) any_active = true;
        }
        gb.pending.clear();
        gb.leaf_state_indices.clear();
        if (!any_active) return false;

        for (int g = gb.g_start; g < gb.g_end; ++g) {
            SelfPlaySlot& sl = slots[g];
            if (sl.finished || !sl.move_active) continue;
            if (sl.tree.nodes[0].visits >= sl.target_sims) continue;

            int k = sl.tree.nodes[0].expanded
                ? std::min(parallel_leaves, sl.target_sims - sl.tree.nodes[0].visits)
                : 1;
            bool force_root = use_forced_playouts && sl.is_full_search;
            for (int l = 0; l < k; ++l) {
                if (sl.tree.select_leaf(tmp_path, c_puct, fpu_reduction, use_vloss, force_root)) {
                    int leaf_id = tmp_path.back();
                    if (use_vloss && sl.tree.nodes[leaf_id].virtual_loss > 1) {
                        sl.tree.revert_virtual_loss(tmp_path);
                        break;
                    }
                    sl.tree.get_or_build_state(leaf_id);
                    gb.leaf_state_indices.push_back(sl.tree.state_idx[leaf_id]);
                    int sym = use_d4_eval ? static_cast<int>(rng() & 7ULL) : 0;
                    gb.pending.push_back(PendingLeaf{g, sym, tmp_path});
                }
            }
        }

        if (!gb.pending.empty()) {
            int b = static_cast<int>(gb.pending.size());
            gb.sp_batch.resize(static_cast<size_t>(b) * sp_stride);
            gb.gf_batch.resize(static_cast<size_t>(b) * NUM_GLOBAL_FEATURES);
            gb.ph_batch.resize(b);
            gb.lp_batch.resize(b);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (b >= 16)
#endif
            for (int i = 0; i < b; ++i) {
                const PendingLeaf& pl = gb.pending[i];
                const GameState& lst = slots[pl.slot].tree.states[gb.leaf_state_indices[i]];
                int lp_d4 = lst.encode_features_d4(
                    pl.sym,
                    gb.sp_batch.data() + static_cast<size_t>(i) * sp_stride,
                    gb.gf_batch.data() + static_cast<size_t>(i) * NUM_GLOBAL_FEATURES
                );
                gb.ph_batch[i] = static_cast<int32_t>(lst.phase);
                gb.lp_batch[i] = static_cast<int32_t>(lp_d4);
            }
        }
        return true;
    };

    auto apply_group_results = [&](GroupBatch& gb, py::tuple res) {
        if (!gb.pending.empty()) {
            int b = static_cast<int>(gb.pending.size());
            ds.total_nn_evals += b;
            auto logits_arr = res[0].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            auto vals_arr = res[1].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            const float* logits_ptr = logits_arr.data();
            const float* vals_ptr = vals_arr.data();

            gb.unperm_logits.resize(action_size);
            for (int i = 0; i < b; ++i) {
                const PendingLeaf& pl = gb.pending[i];
                SelfPlaySlot& sl = slots[pl.slot];
                int leaf_id = pl.path.back();
                bool add_noise = (leaf_id == 0) && sl.is_full_search;
                const float* l_src = logits_ptr + static_cast<size_t>(i) * action_size;
                if (pl.sym != 0) {
                    unpermute_logits_d4(pl.sym, n, l_src, gb.unperm_logits.data());
                    l_src = gb.unperm_logits.data();
                }
                sl.tree.expand_node(
                    leaf_id,
                    l_src,
                    action_size,
                    add_noise,
                    dirichlet_alpha_scale,
                    dirichlet_eps,
                    rng
                );
                sl.tree.backpropagate(pl.path, vals_ptr[i], use_vloss);
            }
        }

        for (int g = gb.g_start; g < gb.g_end; ++g) {
            SelfPlaySlot& sl = slots[g];
            if (sl.finished || !sl.move_active) continue;
            if (sl.tree.nodes[0].visits >= sl.target_sims) {
                RecordedSample rec;
                rec.spatial.resize(sp_stride);
                rec.global_feats.resize(NUM_GLOBAL_FEATURES);
                sl.state.encode_features(rec.spatial.data(), rec.global_feats.data());
                sl.tree.extract_root_policy_pruned(action_size, c_puct, sl.is_full_search && use_forced_playouts, rec.policy);
                rec.to_play = sl.state.to_play;
                rec.ply = sl.state.ply;
                rec.last_place_idx = sl.state.last_place_idx;
                rec.phase = sl.state.phase;
                rec.root_q = (sl.tree.nodes[0].visits > 0)
                    ? static_cast<float>(sl.tree.nodes[0].value_sum / sl.tree.nodes[0].visits)
                    : 0.0f;
                rec.train_policy = sl.is_full_search ? 1 : 0;
                float temp = (sl.state.ply < temp_moves) ? 1.0f : late_temp;
                int action = (sl.is_full_search && use_forced_playouts)
                    ? sl.tree.pick_action_from_policy(rec.policy, temp, rng)
                    : sl.tree.pick_action(temp, rng);
                rec.action_taken = action;
                rec.board_snapshot.assign(sl.state.board.begin(), sl.state.board.begin() + nn);
                sl.ep_samples.push_back(std::move(rec));
                MoveAnalysis analysis;
                const MCTSNode& root = sl.tree.nodes[0];
                if (root.visits > 0) {
                    analysis.available = true;
                    const float root_q = static_cast<float>(root.value_sum / root.visits);
                    analysis.black_win_rate = win_rate_from_q(root_q * sl.state.to_play);
                    analysis.current_win_rate = win_rate_from_q(root_q);
                    for (int i = 0; i < root.num_children; ++i) {
                        const MCTSNode& child = sl.tree.nodes[root.child_start + i];
                        if (child.visits > 0) {
                            // The edge Q is already in the parent (current player) perspective.
                            const float q = static_cast<float>(child.value_sum / child.visits);
                            analysis.candidates.push_back({child.action_from_parent, child.visits, win_rate_from_q(q)});
                        }
                    }
                    auto ranked = [](const CandidateAnalysis& left, const CandidateAnalysis& right) {
                        return left.visits != right.visits ? left.visits > right.visits : left.action < right.action;
                    };
                    const size_t keep = std::min<size_t>(3, analysis.candidates.size());
                    std::partial_sort(analysis.candidates.begin(), analysis.candidates.begin() + keep,
                                      analysis.candidates.end(), ranked);
                    analysis.candidates.resize(keep);
                }
                sl.ep_analysis.push_back(std::move(analysis));
                sl.ep_moves.push_back(action);
                sl.state.step(action);
                if (use_subtree_reuse) {
                    sl.tree_valid = sl.tree.advance_root(action, sl.state);
                } else {
                    sl.tree_valid = false;
                }
                sl.move_active = false;
            }
        }
    };

    if (!use_async) {
        while (prepare_group(groups[0])) {
            if (!groups[0].pending.empty()) {
                int b = static_cast<int>(groups[0].pending.size());
                py::tuple res = call_eval_fn(
                    eval_fn, b, n, groups[0].sp_batch, groups[0].gf_batch, groups[0].ph_batch, groups[0].lp_batch
                );
                apply_group_results(groups[0], res);
            } else {
                apply_group_results(groups[0], py::tuple());
            }
        }
    } else {
        auto launch_group = [&](GroupBatch& gb) {
            if (!gb.pending.empty()) {
                int b = static_cast<int>(gb.pending.size());
                py::tuple args = build_eval_tensors(b, n, gb.sp_batch, gb.gf_batch, gb.ph_batch, gb.lp_batch);
                gb.async_handle = launch_fn(args[0], args[1], args[2], args[3]);
            } else {
                gb.async_handle = py::none();
            }
        };

        bool active0 = prepare_group(groups[0]);
        if (active0) launch_group(groups[0]);
        bool active1 = prepare_group(groups[1]);

        int cur = 0;
        while (active0 || active1) {
            int nxt = 1 - cur;
            bool cur_active = (cur == 0) ? active0 : active1;
            bool nxt_active = (nxt == 0) ? active0 : active1;

            if (cur_active) {
                py::tuple res = groups[cur].async_handle.is_none()
                    ? py::tuple()
                    : finish_fn(groups[cur].async_handle).cast<py::tuple>();
                groups[cur].async_handle = py::none();

                if (nxt_active) {
                    launch_group(groups[nxt]);
                }
                apply_group_results(groups[cur], res);
                bool still_active = prepare_group(groups[cur]);
                if (cur == 0) active0 = still_active;
                else active1 = still_active;
            } else if (nxt_active) {
                launch_group(groups[nxt]);
            }
            cur = nxt;
        }
    }

    int m = ds.num_samples;
    py::array_t<float> out_sp({m, NUM_SPATIAL_CHANNELS, n, n});
    py::array_t<float> out_gf({m, NUM_GLOBAL_FEATURES});
    py::array_t<float> out_pi({m, action_size});
    py::array_t<float> out_val({m});
    py::array_t<float> out_aux({m, 3});
    py::array_t<int32_t> out_lp({m});
    py::array_t<int32_t> out_ph({m});
    py::array_t<uint8_t> out_tp({m});
    py::array_t<int32_t> out_opp({m});
    py::array_t<int8_t> out_own({m, n, n});

    if (m > 0) {
        std::memcpy(out_sp.mutable_data(), ds.spatial.data(), ds.spatial.size() * sizeof(float));
        std::memcpy(out_gf.mutable_data(), ds.global_feats.data(), ds.global_feats.size() * sizeof(float));
        std::memcpy(out_pi.mutable_data(), ds.policies.data(), ds.policies.size() * sizeof(float));
        std::memcpy(out_val.mutable_data(), ds.values.data(), ds.values.size() * sizeof(float));
        std::memcpy(out_aux.mutable_data(), ds.aux_targets.data(), ds.aux_targets.size() * sizeof(float));
        std::memcpy(out_lp.mutable_data(), ds.last_place_idx.data(), ds.last_place_idx.size() * sizeof(int32_t));
        std::memcpy(out_ph.mutable_data(), ds.phases.data(), ds.phases.size() * sizeof(int32_t));
        std::memcpy(out_tp.mutable_data(), ds.train_policy.data(), ds.train_policy.size() * sizeof(uint8_t));
        std::memcpy(out_opp.mutable_data(), ds.opp_move_idx.data(), ds.opp_move_idx.size() * sizeof(int32_t));
        std::memcpy(out_own.mutable_data(), ds.ownership.data(), ds.ownership.size() * sizeof(int8_t));
    }

    py::list py_replays;
    for (const auto& re : best_replays) {
        py_replays.append(re.data);
    }

    py::dict out;
    out["spatial"] = out_sp;
    out["global_feats"] = out_gf;
    out["policies"] = out_pi;
    out["values"] = out_val;
    out["aux_targets"] = out_aux;
    out["last_place_idx"] = out_lp;
    out["phases"] = out_ph;
    out["train_policy"] = out_tp;
    out["opp_move_idx"] = out_opp;
    out["ownership"] = out_own;
    out["total_games"] = ds.total_games;
    out["num_samples"] = ds.num_samples;
    out["total_nn_evals"] = ds.total_nn_evals;
    out["black_wins"] = ds.black_wins;
    out["white_wins"] = ds.white_wins;
    out["draws"] = ds.draws;
    out["avg_plies"] = ds.total_games > 0 ? (ds.total_plies / ds.total_games) : 0.0;
    out["game_summaries"] = py_summaries;
    out["sample_replays"] = py_replays;
    return out;
}

py::tuple run_single_mcts(
    const GameState& root_state,
    py::function eval_fn,
    int num_sims,
    float c_puct,
    float fpu_reduction,
    int parallel_leaves,
    bool add_noise,
    float dirichlet_alpha_scale,
    float dirichlet_eps,
    float temperature,
    uint64_t seed
) {
    if (root_state.done) {
        throw std::invalid_argument("Cannot run MCTS on finished game");
    }
    int n = root_state.n;
    int nn = n * n;
    int action_size = nn + NUM_LINE_ACTIONS;
    int sp_stride = NUM_SPATIAL_CHANNELS * nn;

    std::mt19937_64 rng(seed);
    SearchTree tree;
    tree.reset(root_state);

    std::vector<std::vector<int>> paths;
    std::vector<int> leaf_state_indices;
    std::vector<float> sp_batch;
    std::vector<float> gf_batch;
    std::vector<int32_t> ph_batch;
    std::vector<int32_t> lp_batch;
    std::vector<int> tmp_path;

    bool use_vloss = (parallel_leaves > 1);
    int max_iters = std::max(1, num_sims * 2 + 10);
    int iters = 0;

    while (tree.nodes[0].visits < num_sims && iters < max_iters) {
        ++iters;
        paths.clear();
        leaf_state_indices.clear();

        int k = tree.nodes[0].expanded ? std::min(parallel_leaves, num_sims - tree.nodes[0].visits) : 1;
        for (int l = 0; l < k; ++l) {
            if (tree.select_leaf(tmp_path, c_puct, fpu_reduction, use_vloss, false)) {
                int leaf_id = tmp_path.back();
                if (use_vloss && tree.nodes[leaf_id].virtual_loss > 1) {
                    tree.revert_virtual_loss(tmp_path);
                    break;
                }
                tree.get_or_build_state(leaf_id);
                leaf_state_indices.push_back(tree.state_idx[leaf_id]);
                paths.push_back(tmp_path);
            }
        }

        if (!paths.empty()) {
            int b = static_cast<int>(paths.size());
            sp_batch.resize(static_cast<size_t>(b) * sp_stride);
            gf_batch.resize(static_cast<size_t>(b) * NUM_GLOBAL_FEATURES);
            ph_batch.resize(b);
            lp_batch.resize(b);
            for (int i = 0; i < b; ++i) {
                const GameState& lst = tree.states[leaf_state_indices[i]];
                lst.encode_features(
                    sp_batch.data() + static_cast<size_t>(i) * sp_stride,
                    gf_batch.data() + static_cast<size_t>(i) * NUM_GLOBAL_FEATURES
                );
                ph_batch[i] = static_cast<int32_t>(lst.phase);
                lp_batch[i] = static_cast<int32_t>(lst.last_place_idx);
            }
            py::tuple res = call_eval_fn(eval_fn, b, n, sp_batch, gf_batch, ph_batch, lp_batch);
            auto logits_arr = res[0].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            auto vals_arr = res[1].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            const float* logits_ptr = logits_arr.data();
            const float* vals_ptr = vals_arr.data();

            for (int i = 0; i < b; ++i) {
                int leaf_id = paths[i].back();
                bool noise_here = add_noise && (leaf_id == 0);
                tree.expand_node(
                    leaf_id,
                    logits_ptr + static_cast<size_t>(i) * action_size,
                    action_size,
                    noise_here,
                    dirichlet_alpha_scale,
                    dirichlet_eps,
                    rng
                );
                tree.backpropagate(paths[i], vals_ptr[i], use_vloss);
            }
        }
    }

    std::vector<float> pi;
    tree.extract_root_policy_pruned(action_size, c_puct, false, pi);
    int action = tree.pick_action(temperature, rng);
    float root_val = (tree.nodes[0].visits > 0)
        ? static_cast<float>(tree.nodes[0].value_sum / tree.nodes[0].visits)
        : 0.0f;

    py::array_t<float> pi_arr({action_size});
    std::memcpy(pi_arr.mutable_data(), pi.data(), action_size * sizeof(float));
    return py::make_tuple(action, root_val, pi_arr);
}

py::dict run_eval_match(
    int n,
    const std::vector<int>& init_rb_list,
    const std::vector<int>& init_rw_list,
    const std::vector<uint8_t>& player_a_is_black,
    py::function eval_fn_a,
    py::function eval_fn_b,
    int num_sims,
    float c_puct,
    float fpu_reduction,
    int parallel_leaves,
    int opening_temp_moves,
    float opening_temp,
    int max_plies,
    uint64_t seed
) {
    int total_games = static_cast<int>(init_rb_list.size());
    if (total_games == 0 ||
        init_rw_list.size() != static_cast<size_t>(total_games) ||
        player_a_is_black.size() != static_cast<size_t>(total_games)) {
        throw std::invalid_argument("Mismatched eval match config lengths");
    }

    int nn = n * n;
    int action_size = nn + NUM_LINE_ACTIONS;
    int sp_stride = NUM_SPATIAL_CHANNELS * nn;
    std::mt19937_64 rng(seed);

    struct MatchSlot {
        GameState state;
        SearchTree tree;
        bool a_is_black = true;
        bool move_active = false;
        bool finished = false;
    };

    std::vector<MatchSlot> slots(total_games);
    for (int g = 0; g < total_games; ++g) {
        slots[g].state.reset(n, init_rb_list[g], init_rw_list[g]);
        slots[g].a_is_black = (player_a_is_black[g] != 0);
    }

    int a_wins = 0;
    int b_wins = 0;
    int draws = 0;
    double total_plies = 0.0;
    int total_nn_evals = 0;
    std::vector<int> legal_buf;

    auto finish_slot = [&](int g) {
        MatchSlot& sl = slots[g];
        sl.finished = true;
        sl.move_active = false;
        total_plies += static_cast<double>(sl.state.ply);
        int winner = sl.state.done ? sl.state.winner : EMPTY;
        if (winner == EMPTY) {
            ++draws;
        } else {
            bool black_won = (winner == BLACK);
            if (black_won == sl.a_is_black) ++a_wins;
            else ++b_wins;
        }
    };

    auto prepare_move = [&](int g) {
        MatchSlot& sl = slots[g];
        while (!sl.state.done && sl.state.ply < max_plies) {
            sl.state.legal_actions(legal_buf);
            if (legal_buf.empty()) {
                sl.state.done = true;
                sl.state.winner = -sl.state.to_play;
                break;
            }
            if (legal_buf.size() == 1) {
                sl.state.step(legal_buf[0]);
                continue;
            }
            sl.tree.reset(sl.state);
            sl.move_active = true;
            return;
        }
        finish_slot(g);
    };

    std::vector<PendingLeaf> pending_a, pending_b;
    std::vector<int> lsi_a, lsi_b;
    std::vector<float> sp_a, gf_a, sp_b, gf_b;
    std::vector<int32_t> ph_a, lp_a, ph_b, lp_b;
    std::vector<int> tmp_path;

    bool use_vloss = (parallel_leaves > 1);
    while (true) {
        bool any_active = false;
        for (int g = 0; g < total_games; ++g) {
            if (!slots[g].finished && !slots[g].move_active) {
                prepare_move(g);
            }
            if (!slots[g].finished) any_active = true;
        }
        if (!any_active) break;

        pending_a.clear(); lsi_a.clear();
        pending_b.clear(); lsi_b.clear();

        for (int g = 0; g < total_games; ++g) {
            MatchSlot& sl = slots[g];
            if (sl.finished || !sl.move_active) continue;
            if (sl.tree.nodes[0].visits >= num_sims) continue;

            bool is_a_turn = ((sl.state.to_play == BLACK) == sl.a_is_black);
            int k = sl.tree.nodes[0].expanded ? std::min(parallel_leaves, num_sims - sl.tree.nodes[0].visits) : 1;
            for (int l = 0; l < k; ++l) {
                if (sl.tree.select_leaf(tmp_path, c_puct, fpu_reduction, use_vloss, false)) {
                    int leaf_id = tmp_path.back();
                    if (use_vloss && sl.tree.nodes[leaf_id].virtual_loss > 1) {
                        sl.tree.revert_virtual_loss(tmp_path);
                        break;
                    }
                    sl.tree.get_or_build_state(leaf_id);
                    int si = sl.tree.state_idx[leaf_id];
                    if (is_a_turn) {
                        lsi_a.push_back(si);
                        pending_a.push_back(PendingLeaf{g, 0, tmp_path});
                    } else {
                        lsi_b.push_back(si);
                        pending_b.push_back(PendingLeaf{g, 0, tmp_path});
                    }
                }
            }
        }

        auto process_batch = [&](const py::function& fn,
                                 std::vector<PendingLeaf>& pend,
                                 const std::vector<int>& lsi,
                                 std::vector<float>& sp,
                                 std::vector<float>& gf,
                                 std::vector<int32_t>& ph,
                                 std::vector<int32_t>& lp) {
            if (pend.empty()) return;
            int b = static_cast<int>(pend.size());
            sp.resize(static_cast<size_t>(b) * sp_stride);
            gf.resize(static_cast<size_t>(b) * NUM_GLOBAL_FEATURES);
            ph.resize(b);
            lp.resize(b);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (b >= 16)
#endif
            for (int i = 0; i < b; ++i) {
                const GameState& lst = slots[pend[i].slot].tree.states[lsi[i]];
                lst.encode_features(
                    sp.data() + static_cast<size_t>(i) * sp_stride,
                    gf.data() + static_cast<size_t>(i) * NUM_GLOBAL_FEATURES
                );
                ph[i] = lst.phase;
                lp[i] = lst.last_place_idx;
            }
            total_nn_evals += b;
            py::tuple res = call_eval_fn(fn, b, n, sp, gf, ph, lp);
            auto logits_arr = res[0].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            auto vals_arr = res[1].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            const float* lptr = logits_arr.data();
            const float* vptr = vals_arr.data();
            for (int i = 0; i < b; ++i) {
                MatchSlot& sl = slots[pend[i].slot];
                sl.tree.expand_node(
                    pend[i].path.back(),
                    lptr + static_cast<size_t>(i) * action_size,
                    action_size,
                    false,
                    10.0f,
                    0.0f,
                    rng
                );
                sl.tree.backpropagate(pend[i].path, vptr[i], use_vloss);
            }
        };

        process_batch(eval_fn_a, pending_a, lsi_a, sp_a, gf_a, ph_a, lp_a);
        process_batch(eval_fn_b, pending_b, lsi_b, sp_b, gf_b, ph_b, lp_b);

        for (int g = 0; g < total_games; ++g) {
            MatchSlot& sl = slots[g];
            if (sl.finished || !sl.move_active) continue;
            if (sl.tree.nodes[0].visits >= num_sims) {
                float temp = (sl.state.ply < opening_temp_moves) ? opening_temp : 0.0f;
                int action = sl.tree.pick_action(temp, rng);
                sl.state.step(action);
                sl.move_active = false;
            }
        }
    }

    py::dict out;
    out["a_wins"] = a_wins;
    out["b_wins"] = b_wins;
    out["draws"] = draws;
    out["avg_plies"] = total_games > 0 ? (total_plies / total_games) : 0.0;
    out["total_nn_evals"] = total_nn_evals;
    return out;
}

}  // namespace

PYBIND11_MODULE(_capture_gomoku_cpp, m) {
    m.doc() = "C++17 CaptureGomoku game and double-buffered batched MCTS engine";

    py::class_<GameState>(m, "CppGame")
        .def(py::init<int, int, int>(), py::arg("n") = 15, py::arg("init_reserve_black") = 30, py::arg("init_reserve_white") = 30)
        .def_readonly("n", &GameState::n)
        .def_readonly("init_reserve_black", &GameState::init_reserve_black)
        .def_readonly("init_reserve_white", &GameState::init_reserve_white)
        .def_readonly("to_play", &GameState::to_play)
        .def_readonly("phase", &GameState::phase)
        .def_readonly("reserve_black", &GameState::reserve_black)
        .def_readonly("reserve_white", &GameState::reserve_white)
        .def_readonly("on_board_black", &GameState::on_board_black)
        .def_readonly("on_board_white", &GameState::on_board_white)
        .def_readonly("empty_count", &GameState::empty_count)
        .def_readonly("last_place_idx", &GameState::last_place_idx)
        .def_readonly("candidate_lines_mask", &GameState::candidate_lines_mask)
        .def_readonly("is_bonus_move", &GameState::is_bonus_move)
        .def_readonly("chain_length", &GameState::chain_length)
        .def_readonly("total_captures", &GameState::total_captures)
        .def_readonly("max_chain", &GameState::max_chain)
        .def_readonly("ply", &GameState::ply)
        .def_readonly("done", &GameState::done)
        .def_readonly("winner", &GameState::winner)
        .def_readonly("term_reason", &GameState::term_reason)
        .def_property_readonly("board", [](const GameState& s) {
            return std::vector<int>(s.board.begin(), s.board.end());
        })
        .def_static("from_state", [](
            int n,
            int init_rb,
            int init_rw,
            const std::vector<int>& board,
            int to_play,
            int phase,
            int reserve_black,
            int reserve_white,
            int on_board_black,
            int on_board_white,
            int empty_count,
            int last_place_idx,
            uint32_t candidate_lines_mask,
            bool is_bonus_move,
            int chain_length,
            int total_captures,
            int max_chain,
            int ply,
            bool done,
            int winner,
            int term_reason
        ) {
            GameState s(n, init_rb, init_rw);
            if (static_cast<int>(board.size()) != n * n) {
                throw std::invalid_argument("Invalid board length for CppGame.from_state");
            }
            s.board.resize(n * n);
            for (int i = 0; i < n * n; ++i) {
                s.board[i] = static_cast<int8_t>(board[i]);
            }
            s.to_play = to_play;
            s.phase = phase;
            s.reserve_black = reserve_black;
            s.reserve_white = reserve_white;
            s.on_board_black = on_board_black;
            s.on_board_white = on_board_white;
            s.empty_count = empty_count;
            s.last_place_idx = last_place_idx;
            s.candidate_lines_mask = candidate_lines_mask;
            s.is_bonus_move = is_bonus_move;
            s.chain_length = chain_length;
            s.total_captures = total_captures;
            s.max_chain = max_chain;
            s.ply = ply;
            s.done = done;
            s.winner = winner;
            s.term_reason = term_reason;
            return s;
        })
        .def("clone", [](const GameState& s) { return GameState(s); })
        .def("legal_actions", [](const GameState& s) {
            std::vector<int> out;
            s.legal_actions(out);
            return out;
        })
        .def("step", &GameState::step, py::arg("action"))
        .def("total_stones", &GameState::total_stones, py::arg("player"))
        .def("encode_features", [](const GameState& s) {
            py::array_t<float> sp({NUM_SPATIAL_CHANNELS, s.n, s.n});
            py::array_t<float> gf({NUM_GLOBAL_FEATURES});
            s.encode_features(sp.mutable_data(), gf.mutable_data());
            return py::make_tuple(sp, gf);
        })
        .def("encode_features_d4", [](const GameState& s, int sym) {
            py::array_t<float> sp({NUM_SPATIAL_CHANNELS, s.n, s.n});
            py::array_t<float> gf({NUM_GLOBAL_FEATURES});
            int lp = s.encode_features_d4(sym, sp.mutable_data(), gf.mutable_data());
            return py::make_tuple(sp, gf, lp);
        }, py::arg("sym"));

    m.def("unpermute_logits_d4", [](int sym, int n, py::array_t<float, py::array::c_style | py::array::forcecast> logits_in) {
        int action_size = n * n + NUM_LINE_ACTIONS;
        if (logits_in.size() != action_size) {
            throw std::invalid_argument("Invalid logits length for unpermute_logits_d4");
        }
        py::array_t<float> out({action_size});
        unpermute_logits_d4(sym, n, logits_in.data(), out.mutable_data());
        return out;
    }, py::arg("sym"), py::arg("n"), py::arg("logits_in"));

    m.def("run_single_mcts", &run_single_mcts,
          py::arg("root_state"),
          py::arg("eval_fn"),
          py::arg("num_sims") = 100,
          py::arg("c_puct") = 1.5f,
          py::arg("fpu_reduction") = 0.25f,
          py::arg("parallel_leaves") = 4,
          py::arg("add_noise") = false,
          py::arg("dirichlet_alpha_scale") = 10.0f,
          py::arg("dirichlet_eps") = 0.25f,
          py::arg("temperature") = 0.0f,
          py::arg("seed") = 42ULL);

    m.def("run_batched_selfplay", &run_batched_selfplay,
          py::arg("n"),
          py::arg("init_rb_list"),
          py::arg("init_rw_list"),
          py::arg("eval_fn"),
          py::arg("num_concurrent") = 96,
          py::arg("full_sims") = 200,
          py::arg("fast_sims") = 40,
          py::arg("full_prob") = 0.25f,
          py::arg("c_puct") = 1.5f,
          py::arg("fpu_reduction") = 0.25f,
          py::arg("dirichlet_alpha_scale") = 10.0f,
          py::arg("dirichlet_eps") = 0.25f,
          py::arg("temp_moves") = 20,
          py::arg("late_temp") = 0.15f,
          py::arg("parallel_leaves") = 4,
          py::arg("max_plies") = 600,
          py::arg("seed") = 42ULL,
          py::arg("launch_fn") = py::none(),
          py::arg("finish_fn") = py::none(),
          py::arg("use_d4_eval") = true,
          py::arg("use_subtree_reuse") = true,
          py::arg("use_forced_playouts") = true);

    m.def("run_eval_match", &run_eval_match,
          py::arg("n"),
          py::arg("init_rb_list"),
          py::arg("init_rw_list"),
          py::arg("player_a_is_black"),
          py::arg("eval_fn_a"),
          py::arg("eval_fn_b"),
          py::arg("num_sims") = 100,
          py::arg("c_puct") = 1.5f,
          py::arg("fpu_reduction") = 0.25f,
          py::arg("parallel_leaves") = 4,
          py::arg("opening_temp_moves") = 4,
          py::arg("opening_temp") = 0.25f,
          py::arg("max_plies") = 600,
          py::arg("seed") = 42ULL);
}
