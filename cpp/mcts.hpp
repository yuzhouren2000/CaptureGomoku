#pragma once

#include "game.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace cg {

struct MCTSConfig {
    int full_sims = 200;
    int fast_sims = 40;
    float full_prob = 0.25f;
    float c_puct = 1.5f;
    float fpu_reduction = 0.25f;
    float dirichlet_alpha_scale = 10.0f;
    float dirichlet_eps = 0.25f;
    int temp_moves = 20;
    float late_temp = 0.15f;
    int parallel_leaves = 4;
    int max_plies = 600;
};

struct MCTSNode {
    int parent = -1;
    int action_from_parent = -1;
    int to_play = BLACK;
    float prior = 0.0f;
    int visits = 0;
    int virtual_loss = 0;
    double value_sum = 0.0;
    bool expanded = false;
    bool is_terminal = false;
    float terminal_val = 0.0f;  // from this node's to_play perspective
    int child_start = -1;
    int num_children = 0;
};

class SearchTree {
public:
    std::vector<MCTSNode> nodes;
    std::vector<GameState> states;
    std::vector<int> state_idx;
    bool root_noise_applied = false;

    void reset(const GameState& root_state) {
        nodes.clear();
        states.clear();
        state_idx.clear();
        root_noise_applied = false;

        MCTSNode root;
        root.to_play = root_state.to_play;
        root.is_terminal = root_state.done;
        if (root_state.done) {
            root.terminal_val = (root_state.winner == EMPTY)
                ? 0.0f
                : ((root_state.winner == root_state.to_play) ? 1.0f : -1.0f);
        }
        nodes.push_back(root);
        states.push_back(root_state);
        state_idx.push_back(0);
    }

    bool advance_root(int action, const GameState& new_root_state) {
        if (nodes.empty() || !nodes[0].expanded || nodes[0].num_children == 0) {
            reset(new_root_state);
            return false;
        }
        int target_cid = -1;
        const MCTSNode& old_root = nodes[0];
        const int old_root_to_play = old_root.to_play;
        for (int i = 0; i < old_root.num_children; ++i) {
            int cid = old_root.child_start + i;
            if (nodes[cid].action_from_parent == action) {
                target_cid = cid;
                break;
            }
        }
        if (target_cid < 0 || !nodes[target_cid].expanded || nodes[target_cid].visits <= 0) {
            reset(new_root_state);
            return false;
        }

        // Compact subtree rooted at target_cid using BFS so children stay contiguous
        std::vector<MCTSNode> new_nodes;
        std::vector<GameState> new_states;
        std::vector<int> new_state_idx;
        std::vector<int> old_queue;
        old_queue.reserve(nodes.size() / 4 + 16);

        auto copy_node = [&](int old_id, int new_parent) -> int {
            int new_id = static_cast<int>(new_nodes.size());
            MCTSNode copy = nodes[old_id];
            copy.parent = new_parent;
            copy.virtual_loss = 0;
            copy.child_start = -1;
            if (new_parent == -1) {
                copy.action_from_parent = -1;
                copy.prior = 1.0f;
                copy.to_play = new_root_state.to_play;
                copy.is_terminal = new_root_state.done;
                if (old_root_to_play != new_root_state.to_play) {
                    copy.value_sum = -copy.value_sum;
                }
            }
            new_nodes.push_back(copy);
            if (state_idx[old_id] >= 0) {
                int nsi = static_cast<int>(new_states.size());
                new_states.push_back(states[state_idx[old_id]]);
                new_state_idx.push_back(nsi);
            } else if (new_parent == -1) {
                new_states.push_back(new_root_state);
                new_state_idx.push_back(0);
                new_nodes[0].to_play = new_root_state.to_play;
                new_nodes[0].is_terminal = new_root_state.done;
            } else {
                new_state_idx.push_back(-1);
            }
            old_queue.push_back(old_id);
            return new_id;
        };

        copy_node(target_cid, -1);
        size_t head = 0;
        while (head < old_queue.size()) {
            int cur_new_id = static_cast<int>(head);
            int cur_old_id = old_queue[head];
            ++head;

            int nc = nodes[cur_old_id].num_children;
            int cs = nodes[cur_old_id].child_start;
            if (nodes[cur_old_id].expanded && nc > 0 && cs >= 0) {
                int new_cs = static_cast<int>(new_nodes.size());
                new_nodes[cur_new_id].child_start = new_cs;
                for (int i = 0; i < nc; ++i) {
                    copy_node(cs + i, cur_new_id);
                }
            }
        }

        nodes = std::move(new_nodes);
        states = std::move(new_states);
        state_idx = std::move(new_state_idx);
        root_noise_applied = false;
        return true;
    }

    const GameState& get_or_build_state(int node_id) {
        if (state_idx[node_id] >= 0) {
            return states[state_idx[node_id]];
        }
        std::vector<int> path;
        int cur = node_id;
        while (state_idx[cur] < 0) {
            path.push_back(cur);
            cur = nodes[cur].parent;
        }
        GameState s = states[state_idx[cur]];
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            int nid = path[i];
            s.step(nodes[nid].action_from_parent);
            int si = static_cast<int>(states.size());
            states.push_back(s);
            state_idx[nid] = si;
            nodes[nid].to_play = s.to_play;
            nodes[nid].is_terminal = s.done;
            if (s.done) {
                nodes[nid].terminal_val = (s.winner == EMPTY)
                    ? 0.0f
                    : ((s.winner == s.to_play) ? 1.0f : -1.0f);
            }
        }
        return states[state_idx[node_id]];
    }

    void apply_root_dirichlet(float dirichlet_alpha_scale, float dirichlet_eps, std::mt19937_64& rng) {
        if (root_noise_applied || nodes.empty() || !nodes[0].expanded) return;
        int k = nodes[0].num_children;
        if (k <= 1 || dirichlet_eps <= 0.0f) {
            root_noise_applied = true;
            return;
        }
        float alpha = std::min(0.3f, dirichlet_alpha_scale / static_cast<float>(k));
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(k, 0.0f);
        float nsum = 0.0f;
        for (int i = 0; i < k; ++i) {
            noise[i] = std::max(1e-6f, gamma(rng));
            nsum += noise[i];
        }
        if (nsum > 0.0f) {
            int cs = nodes[0].child_start;
            for (int i = 0; i < k; ++i) {
                nodes[cs + i].prior = (1.0f - dirichlet_eps) * nodes[cs + i].prior + dirichlet_eps * (noise[i] / nsum);
            }
        }
        root_noise_applied = true;
    }

    int select_child(int node_id, float c_puct, float fpu_reduction, bool use_forced_playouts) const {
        const MCTSNode& p = nodes[node_id];
        int parent_n = p.visits + p.virtual_loss;
        float sqrt_parent = std::sqrt(static_cast<float>(std::max(1, parent_n)));
        float parent_q = 0.0f;
        if (p.visits > 0) {
            parent_q = static_cast<float>(p.value_sum / p.visits);
            if (p.parent >= 0 && p.to_play != nodes[p.parent].to_play) {
                parent_q = -parent_q;
            }
        }

        float visited_policy_mass = 0.0f;
        for (int i = 0; i < p.num_children; ++i) {
            const MCTSNode& ch = nodes[p.child_start + i];
            if (ch.visits > 0 || ch.virtual_loss > 0) {
                visited_policy_mass += ch.prior;
            }
        }
        float fpu_val = std::max(-1.0f, parent_q - fpu_reduction * std::sqrt(std::max(0.0f, visited_policy_mass)));

        if (use_forced_playouts && node_id == 0 && p.visits > 4) {
            int best_forced_id = -1;
            float best_forced_deficit = 0.0f;
            for (int i = 0; i < p.num_children; ++i) {
                int cid = p.child_start + i;
                const MCTSNode& ch = nodes[cid];
                int n_eff = ch.visits + ch.virtual_loss;
                if (ch.visits > 0 && !ch.is_terminal) {
                    float n_forced = std::sqrt(2.0f * ch.prior * static_cast<float>(p.visits));
                    float deficit = n_forced - static_cast<float>(n_eff);
                    if (deficit > best_forced_deficit) {
                        best_forced_deficit = deficit;
                        best_forced_id = cid;
                    }
                }
            }
            if (best_forced_id >= 0) {
                return best_forced_id;
            }
        }

        // KataGo-style dynamic c_puct: gently scales exploration with log(parent_n)
        constexpr float CPUCT_BASE = 196.0f;
        constexpr float CPUCT_LOG_FACTOR = 0.35f;
        float eff_c_puct = c_puct * (
            1.0f + CPUCT_LOG_FACTOR * std::log((static_cast<float>(parent_n) + CPUCT_BASE + 1.0f) / CPUCT_BASE)
        );

        int best_id = p.child_start;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < p.num_children; ++i) {
            int cid = p.child_start + i;
            const MCTSNode& ch = nodes[cid];
            int n_eff = ch.visits + ch.virtual_loss;
            float q = (n_eff == 0)
                ? fpu_val
                : static_cast<float>((ch.value_sum - static_cast<double>(ch.virtual_loss)) / n_eff);
            float u = eff_c_puct * ch.prior * sqrt_parent / (1.0f + static_cast<float>(n_eff));
            float score = q + u;
            if (score > best_score) {
                best_score = score;
                best_id = cid;
            }
        }
        return best_id;
    }

    void backpropagate(const std::vector<int>& path, float leaf_val, bool remove_vloss) {
        float v_node = leaf_val;
        for (int i = static_cast<int>(path.size()) - 1; i >= 1; --i) {
            int nid = path[i];
            int pid = path[i - 1];
            if (remove_vloss && nodes[nid].virtual_loss > 0) {
                --nodes[nid].virtual_loss;
            }
            float v_for_parent = (nodes[nid].to_play == nodes[pid].to_play) ? v_node : -v_node;
            nodes[nid].visits += 1;
            nodes[nid].value_sum += static_cast<double>(v_for_parent);
            v_node = v_for_parent;
        }
        if (remove_vloss && nodes[path[0]].virtual_loss > 0) {
            --nodes[path[0]].virtual_loss;
        }
        nodes[path[0]].visits += 1;
        nodes[path[0]].value_sum += static_cast<double>(v_node);
    }

    void revert_virtual_loss(const std::vector<int>& path) {
        for (int nid : path) {
            if (nodes[nid].virtual_loss > 0) {
                --nodes[nid].virtual_loss;
            }
        }
    }

    bool select_leaf(
        std::vector<int>& path_out,
        float c_puct,
        float fpu_reduction,
        bool add_vloss,
        bool use_forced_playouts = false
    ) {
        path_out.clear();
        int cur = 0;
        path_out.push_back(cur);
        if (add_vloss) ++nodes[cur].virtual_loss;

        while (nodes[cur].expanded && !nodes[cur].is_terminal && nodes[cur].num_children > 0) {
            cur = select_child(cur, c_puct, fpu_reduction, use_forced_playouts);
            path_out.push_back(cur);
            if (add_vloss) ++nodes[cur].virtual_loss;
        }

        const GameState& st = get_or_build_state(cur);
        if (st.done) {
            backpropagate(path_out, nodes[cur].terminal_val, add_vloss);
            return false;
        }
        return true;
    }

    void expand_node(
        int node_id,
        const float* policy_logits,
        int action_size,
        bool add_dirichlet,
        float dirichlet_alpha_scale,
        float dirichlet_eps,
        std::mt19937_64& rng
    ) {
        if (nodes[node_id].expanded || nodes[node_id].is_terminal) {
            return;
        }
        const GameState& st = get_or_build_state(node_id);
        std::vector<int> legal;
        st.legal_actions(legal);
        int k = static_cast<int>(legal.size());
        if (k == 0) {
            nodes[node_id].expanded = true;
            nodes[node_id].num_children = 0;
            return;
        }

        float max_l = -std::numeric_limits<float>::infinity();
        for (int a : legal) {
            if (a < action_size && policy_logits[a] > max_l) {
                max_l = policy_logits[a];
            }
        }
        std::vector<float> priors(k, 0.0f);
        float sum_p = 0.0f;
        for (int i = 0; i < k; ++i) {
            float e = std::exp(policy_logits[legal[i]] - max_l);
            priors[i] = e;
            sum_p += e;
        }
        if (sum_p > 0.0f) {
            float inv = 1.0f / sum_p;
            for (int i = 0; i < k; ++i) priors[i] *= inv;
        } else {
            float uni = 1.0f / static_cast<float>(k);
            std::fill(priors.begin(), priors.end(), uni);
        }

        int start = static_cast<int>(nodes.size());
        nodes[node_id].child_start = start;
        nodes[node_id].num_children = k;
        nodes[node_id].expanded = true;

        int parent_to_play = st.to_play;
        for (int i = 0; i < k; ++i) {
            MCTSNode child;
            child.parent = node_id;
            child.action_from_parent = legal[i];
            child.to_play = parent_to_play;
            child.prior = priors[i];
            nodes.push_back(child);
            state_idx.push_back(-1);
        }

        if (node_id == 0 && add_dirichlet) {
            apply_root_dirichlet(dirichlet_alpha_scale, dirichlet_eps, rng);
        }
    }

    void extract_root_policy_pruned(int action_size, float c_puct, bool prune, std::vector<float>& pi_out) const {
        pi_out.assign(action_size, 0.0f);
        const MCTSNode& root = nodes[0];
        if (root.num_children == 0) return;

        int best_idx = 0;
        int best_v = -1;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.child_start + i];
            if (ch.visits > best_v) {
                best_v = ch.visits;
                best_idx = i;
            }
        }
        if (best_v <= 0) {
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.child_start + i];
                pi_out[ch.action_from_parent] = ch.prior;
            }
            return;
        }

        std::vector<float> weights(root.num_children, 0.0f);
        if (!prune || root.visits <= 4) {
            for (int i = 0; i < root.num_children; ++i) {
                weights[i] = static_cast<float>(nodes[root.child_start + i].visits);
            }
        } else {
            const MCTSNode& cb = nodes[root.child_start + best_idx];
            float root_n_f = static_cast<float>(root.visits);
            float sqrt_n = std::sqrt(root_n_f);
            constexpr float CPUCT_BASE = 196.0f;
            constexpr float CPUCT_LOG_FACTOR = 0.35f;
            float eff_c_puct = c_puct * (
                1.0f + CPUCT_LOG_FACTOR * std::log((root_n_f + CPUCT_BASE + 1.0f) / CPUCT_BASE)
            );
            float q_best = static_cast<float>(cb.value_sum / cb.visits);
            float target_puct = q_best + eff_c_puct * cb.prior * sqrt_n / (1.0f + static_cast<float>(cb.visits));

            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.child_start + i];
                if (i == best_idx) {
                    weights[i] = static_cast<float>(ch.visits);
                    continue;
                }
                if (ch.visits <= 0) {
                    weights[i] = 0.0f;
                    continue;
                }
                float q_c = static_cast<float>(ch.value_sum / ch.visits);
                int n_forced_max = static_cast<int>(std::floor(std::sqrt(2.0f * ch.prior * root_n_f)));
                int n_target = ch.visits;
                if (q_c < target_puct) {
                    float denom = eff_c_puct * ch.prior * sqrt_n / std::max(1e-5f, target_puct - q_c);
                    n_target = static_cast<int>(std::ceil(denom - 1.0f));
                }
                int min_keep = std::max(0, ch.visits - n_forced_max);
                int pruned = std::min(ch.visits, std::max(min_keep, n_target));
                if (pruned <= 1 && q_c < q_best && cb.visits > 1) {
                    pruned = 0;
                }
                weights[i] = static_cast<float>(pruned);
            }
        }

        float total = std::accumulate(weights.begin(), weights.end(), 0.0f);
        if (total <= 0.0f) {
            pi_out[nodes[root.child_start + best_idx].action_from_parent] = 1.0f;
            return;
        }
        float inv = 1.0f / total;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.child_start + i];
            pi_out[ch.action_from_parent] = weights[i] * inv;
        }
    }

    int pick_action(float temperature, std::mt19937_64& rng) const {
        const MCTSNode& root = nodes[0];
        if (root.num_children == 0) return -1;
        if (root.num_children == 1) return nodes[root.child_start].action_from_parent;

        if (temperature <= 1e-3f) {
            int best_a = nodes[root.child_start].action_from_parent;
            int best_v = -1;
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.child_start + i];
                if (ch.visits > best_v) {
                    best_v = ch.visits;
                    best_a = ch.action_from_parent;
                }
            }
            return best_a;
        }

        int max_v = 0;
        int best_a = nodes[root.child_start].action_from_parent;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.child_start + i];
            if (ch.visits > max_v) {
                max_v = ch.visits;
                best_a = ch.action_from_parent;
            }
        }
        if (max_v <= 0) {
            return nodes[root.child_start].action_from_parent;
        }
        double inv_temp = 1.0 / static_cast<double>(temperature);
        std::vector<double> probs(root.num_children, 0.0);
        double sum = 0.0;
        double max_vd = static_cast<double>(max_v);
        for (int i = 0; i < root.num_children; ++i) {
            int v = nodes[root.child_start + i].visits;
            double p = (v > 0) ? std::pow(static_cast<double>(v) / max_vd, inv_temp) : 0.0;
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0 || !std::isfinite(sum)) {
            return best_a;
        }
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        return nodes[root.child_start + dist(rng)].action_from_parent;
    }

    int pick_action_from_policy(const std::vector<float>& pi, float temperature, std::mt19937_64& rng) const {
        const MCTSNode& root = nodes[0];
        if (root.num_children == 0) return -1;
        if (root.num_children == 1) return nodes[root.child_start].action_from_parent;

        if (temperature <= 1e-3f) {
            int best_a = nodes[root.child_start].action_from_parent;
            float best_p = -1.0f;
            int best_v = -1;
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.child_start + i];
                int a = ch.action_from_parent;
                float p = (a >= 0 && a < static_cast<int>(pi.size())) ? pi[a] : 0.0f;
                if (p > best_p || (p == best_p && ch.visits > best_v)) {
                    best_p = p;
                    best_v = ch.visits;
                    best_a = a;
                }
            }
            return best_a;
        }

        double max_w = 0.0;
        for (int i = 0; i < root.num_children; ++i) {
            int a = nodes[root.child_start + i].action_from_parent;
            if (a >= 0 && a < static_cast<int>(pi.size()) && pi[a] > 0.0f) {
                max_w = std::max(max_w, static_cast<double>(pi[a]));
            }
        }
        if (max_w <= 0.0) {
            return pick_action(temperature, rng);
        }

        double inv_temp = 1.0 / static_cast<double>(temperature);
        std::vector<double> probs(root.num_children, 0.0);
        double sum = 0.0;
        for (int i = 0; i < root.num_children; ++i) {
            int a = nodes[root.child_start + i].action_from_parent;
            double w = (a >= 0 && a < static_cast<int>(pi.size()) && pi[a] > 0.0f)
                ? static_cast<double>(pi[a])
                : 0.0;
            double p = (w > 0.0) ? std::pow(w / max_w, inv_temp) : 0.0;
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) {
            return pick_action(temperature, rng);
        }
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        return nodes[root.child_start + dist(rng)].action_from_parent;
    }
};

struct RecordedSample {
    std::vector<float> spatial;
    std::vector<float> global_feats;
    std::vector<float> policy;
    std::vector<int8_t> board_snapshot;
    int to_play = BLACK;
    int ply = 0;
    int last_place_idx = -1;
    int phase = PHASE_PLACE;
    int action_taken = -1;
    float root_q = 0.0f;
    uint8_t train_policy = 0;
};

struct SelfPlayDataset {
    int n = 15;
    int num_samples = 0;
    int total_games = 0;
    int total_nn_evals = 0;
    int black_wins = 0;
    int white_wins = 0;
    int draws = 0;
    double total_plies = 0.0;

    std::vector<float> spatial;       // (M, 14, n, n)
    std::vector<float> global_feats;  // (M, 24)
    std::vector<float> policies;      // (M, n*n + 20)
    std::vector<float> values;        // (M,)
    std::vector<float> aux_targets;   // (M, 3): [stone_diff/20, log1p(rem)/5, short_term_q]
    std::vector<int32_t> last_place_idx;
    std::vector<int32_t> phases;
    std::vector<uint8_t> train_policy;
    std::vector<int32_t> opp_move_idx;   // (M,) next opponent PLACE action index or -1
    std::vector<int8_t> ownership;       // (M, n, n) near-future occupancy in {-1, 0, +1}
};

}  // namespace cg
