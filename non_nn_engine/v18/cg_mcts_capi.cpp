#include "cg_mcts_engine.hpp"

extern "C" {

void* cg_engine_create() {
    return new cge_mcts::MCTSEngine();
}

void cg_engine_destroy(void* ptr) {
    delete static_cast<cge_mcts::MCTSEngine*>(ptr);
}

void cg_engine_clear(void* ptr) {
    static_cast<cge_mcts::MCTSEngine*>(ptr)->clear();
}

int cg_engine_search(
    void* ptr,
    int n,
    int init_rb,
    int init_rw,
    const int8_t* board,
    int to_play,
    int phase,
    int reserve_black,
    int reserve_white,
    int last_place_idx,
    uint32_t candidate_lines_mask,
    int is_bonus_move,
    int chain_length,
    int ply,
    int time_limit_ms,
    int64_t* out_nodes,
    int* out_depth,
    int* out_score
) {
    auto* eng = static_cast<cge_mcts::MCTSEngine*>(ptr);
    cge::FastBoard fb;
    fb.load_state(
        n, init_rb, init_rw, board, to_play, phase,
        reserve_black, reserve_white, last_place_idx,
        candidate_lines_mask, is_bonus_move != 0, chain_length, ply
    );
    int64_t nodes = 0;
    int depth = 0;
    int score = 0;
    int best = eng->search(fb, time_limit_ms, nodes, depth, score);
    if (out_nodes) *out_nodes = nodes;
    if (out_depth) *out_depth = depth;
    if (out_score) *out_score = score;
    return best;
}

} // extern "C"
