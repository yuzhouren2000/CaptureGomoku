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
    int parallel_leaves = 2;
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
    std::vector<GameState> states;  // stored lazily per expanded/visited node
    std::vector<int> state_idx;     // index into states for each node (-1 if uncreated)

    void reset(const GameState& root_state) {
        nodes.clear();
        states.clear();
        state_idx.clear();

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

    const GameState& get_or_build_state(int node_id) {
        if (state_idx[node_id] >= 0) {
            return states[state_idx[node_id]];
        }
        // Reconstruct path up to nearest materialized ancestor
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

    int select_child(int node_id, float c_puct, float fpu_reduction) const {
        const MCTSNode& p = nodes[node_id];
        int parent_n = p.visits + p.virtual_loss;
        float sqrt_parent = std::sqrt(static_cast<float>(std::max(1, parent_n)));
        float parent_q = (p.visits > 0) ? static_cast<float>(p.value_sum / p.visits) : 0.0f;

        float visited_policy_mass = 0.0f;
        for (int i = 0; i < p.num_children; ++i) {
            const MCTSNode& ch = nodes[p.child_start + i];
            if (ch.visits > 0 || ch.virtual_loss > 0) {
                visited_policy_mass += ch.prior;
            }
        }
        float fpu_val = parent_q - fpu_reduction * std::sqrt(std::max(0.0f, visited_policy_mass));

        int best_id = p.child_start;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < p.num_children; ++i) {
            int cid = p.child_start + i;
            const MCTSNode& ch = nodes[cid];
            int n_eff = ch.visits + ch.virtual_loss;
            float q = (n_eff == 0)
                ? fpu_val
                : static_cast<float>((ch.value_sum - static_cast<double>(ch.virtual_loss)) / n_eff);
            float u = c_puct * ch.prior * sqrt_parent / (1.0f + static_cast<float>(n_eff));
            float score = q + u;
            if (score > best_score) {
                best_score = score;
                best_id = cid;
            }
        }
        return best_id;
    }

    void backpropagate(const std::vector<int>& path, float leaf_val, bool remove_vloss) {
        // leaf_val is from path.back()'s to_play perspective.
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

    // Select a leaf path; returns true if leaf needs NN evaluation, false if terminal was backed up immediately
    bool select_leaf(
        std::vector<int>& path_out,
        float c_puct,
        float fpu_reduction,
        bool add_vloss
    ) {
        path_out.clear();
        int cur = 0;
        path_out.push_back(cur);
        if (add_vloss) ++nodes[cur].virtual_loss;

        while (nodes[cur].expanded && !nodes[cur].is_terminal && nodes[cur].num_children > 0) {
            cur = select_child(cur, c_puct, fpu_reduction);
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

        if (add_dirichlet && k > 1 && dirichlet_eps > 0.0f) {
            float alpha = std::min(0.3f, dirichlet_alpha_scale / static_cast<float>(k));
            std::gamma_distribution<float> gamma(alpha, 1.0f);
            std::vector<float> noise(k, 0.0f);
            float nsum = 0.0f;
            for (int i = 0; i < k; ++i) {
                noise[i] = std::max(1e-6f, gamma(rng));
                nsum += noise[i];
            }
            if (nsum > 0.0f) {
                for (int i = 0; i < k; ++i) {
                    priors[i] = (1.0f - dirichlet_eps) * priors[i] + dirichlet_eps * (noise[i] / nsum);
                }
            }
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
            // Tentative to_play; updated accurately when child state is materialized
            child.to_play = parent_to_play;
            child.prior = priors[i];
            nodes.push_back(child);
            state_idx.push_back(-1);
        }
    }

    void extract_root_policy(int action_size, std::vector<float>& pi_out) const {
        pi_out.assign(action_size, 0.0f);
        const MCTSNode& root = nodes[0];
        if (root.num_children == 0) return;
        float total = 0.0f;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.child_start + i];
            total += static_cast<float>(ch.visits);
        }
        if (total <= 0.0f) {
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.child_start + i];
                pi_out[ch.action_from_parent] = ch.prior;
            }
            return;
        }
        float inv = 1.0f / total;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.child_start + i];
            pi_out[ch.action_from_parent] = static_cast<float>(ch.visits) * inv;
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

        double inv_temp = 1.0 / static_cast<double>(temperature);
        std::vector<double> probs(root.num_children, 0.0);
        double sum = 0.0;
        for (int i = 0; i < root.num_children; ++i) {
            int v = nodes[root.child_start + i].visits;
            double p = (v > 0) ? std::pow(static_cast<double>(v), inv_temp) : 0.0;
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0) {
            return nodes[root.child_start].action_from_parent;
        }
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        return nodes[root.child_start + dist(rng)].action_from_parent;
    }
};

struct RecordedSample {
    std::vector<float> spatial;
    std::vector<float> global_feats;
    std::vector<float> policy;
    int to_play = BLACK;
    int ply = 0;
    int last_place_idx = -1;
    int phase = PHASE_PLACE;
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
    std::vector<float> global_feats;  // (M, 22)
    std::vector<float> policies;      // (M, n*n + 20)
    std::vector<float> values;        // (M,)
    std::vector<float> aux_targets;   // (M, 2)
    std::vector<int32_t> last_place_idx;
    std::vector<int32_t> phases;
    std::vector<uint8_t> train_policy;
};

}  // namespace cg
