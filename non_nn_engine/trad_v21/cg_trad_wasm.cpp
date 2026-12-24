#include <cstdint>
#include <emscripten/emscripten.h>

// Single-threaded WASM build for browser Studio (no COOP/COEP SharedArrayBuffer required)
#include "cg_trad_engine.hpp"

namespace {
// 1M TT entries (16 MB) — fast & lightweight in browser WebWorker!
cge_trad::TradEngine* g_eng = nullptr;
int8_t g_board_buf[cge_trad::MAX_CELLS]{};
int g_last_depth = 0;
int g_last_score = 0;
int g_last_nodes = 0;

cge_trad::TradEngine* get_eng() {
    if (!g_eng) {
        g_eng = new cge_trad::TradEngine(1u << 20);
        g_eng->num_threads = 1;
    }
    return g_eng;
}
} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
int8_t* cg_wasm_board_ptr() {
    return g_board_buf;
}

EMSCRIPTEN_KEEPALIVE
void cg_wasm_clear() {
    get_eng()->clear();
}

EMSCRIPTEN_KEEPALIVE
int cg_wasm_last_depth() { return g_last_depth; }

EMSCRIPTEN_KEEPALIVE
int cg_wasm_last_score() { return g_last_score; }

EMSCRIPTEN_KEEPALIVE
int cg_wasm_last_nodes() { return g_last_nodes; }

EMSCRIPTEN_KEEPALIVE
int cg_wasm_search(
    int n,
    int init_rb,
    int init_rw,
    int to_play,
    int phase,
    int reserve_black,
    int reserve_white,
    int last_place_idx,
    uint32_t candidate_lines_mask,
    int is_bonus_move,
    int chain_length,
    int ply,
    int time_limit_ms
) {
    auto* eng = get_eng();
    cge_trad::TradBoard tb;
    tb.load_state(
        n, init_rb, init_rw, g_board_buf, to_play, phase,
        reserve_black, reserve_white, last_place_idx,
        candidate_lines_mask, is_bonus_move != 0, chain_length, ply
    );
    int64_t nodes = 0;
    int d = 0, sc = 0;
    int mv = eng->select_move(tb, time_limit_ms, d, nodes, sc, 1);
    g_last_depth = d;
    g_last_score = sc;
    g_last_nodes = static_cast<int>(nodes > 2000000000LL ? 2000000000LL : nodes);
    return mv;
}

} // extern "C"
