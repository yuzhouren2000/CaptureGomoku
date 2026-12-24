#include "cg_trad_engine.hpp"

extern "C" {

void* cg_engine_create() {
    return new cge_trad::TradEngine();
}

void cg_engine_destroy(void* ptr) {
    delete static_cast<cge_trad::TradEngine*>(ptr);
}

void cg_engine_clear(void* ptr) {
    static_cast<cge_trad::TradEngine*>(ptr)->clear();
}

void cg_engine_set_weights(void* ptr, const int* weights, int count) {
    static_cast<cge_trad::TradEngine*>(ptr)->set_weights(weights, count);
}

void cg_engine_set_threads(void* ptr, int num_threads) {
    static_cast<cge_trad::TradEngine*>(ptr)->num_threads = std::max(1, std::min(4, num_threads));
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
    auto* eng = static_cast<cge_trad::TradEngine*>(ptr);
    cge_trad::TradBoard tb;
    tb.load_state(
        n, init_rb, init_rw, board, to_play, phase,
        reserve_black, reserve_white, last_place_idx,
        candidate_lines_mask, is_bonus_move != 0, chain_length, ply
    );
    return eng->search(tb, time_limit_ms, out_nodes, out_depth, out_score);
}

}  // extern "C"
