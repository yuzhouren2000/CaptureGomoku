#include "../repo/cpp/game.hpp"
#include "cg_engine.hpp"

#include <cassert>
#include <iostream>
#include <random>

void verify_fb_matches_gs(const cge::FastBoard& fb, const cg::GameState& gs) {
    assert(fb.n == gs.n);
    assert(fb.to_play == gs.to_play);
    assert(fb.phase == gs.phase);
    assert(fb.reserve_black == gs.reserve_black);
    assert(fb.reserve_white == gs.reserve_white);
    assert(fb.on_board_black == gs.on_board_black);
    assert(fb.on_board_white == gs.on_board_white);
    assert(fb.empty_count == gs.empty_count);
    assert(fb.last_place_idx == gs.last_place_idx);
    assert(fb.candidate_lines_mask == gs.candidate_lines_mask);
    assert(fb.is_bonus_move == gs.is_bonus_move);
    assert(fb.chain_length == gs.chain_length);
    assert(fb.done == gs.done);
    assert(fb.winner == gs.winner);
    for (int i = 0; i < gs.n * gs.n; ++i) {
        assert(fb.board[i] == gs.board[i]);
    }
    cge::FastBoard fresh;
    fresh.load_state(
        gs.n, gs.init_reserve_black, gs.init_reserve_white, gs.board.data(),
        gs.to_play, gs.phase, gs.reserve_black, gs.reserve_white,
        gs.last_place_idx, gs.candidate_lines_mask, gs.is_bonus_move, gs.chain_length, gs.ply
    );
    assert(fb.zobrist_board == fresh.zobrist_board);
    for (int c = 0; c < 2; ++c) {
        assert(fb.tot_live4_cells[c] == fresh.tot_live4_cells[c]);
        assert(fb.tot_b4_win[c] == fresh.tot_b4_win[c]);
        assert(fb.tot_b4_multi_blk[c] == fresh.tot_b4_multi_blk[c]);
        assert(fb.tot_c3[c] == fresh.tot_c3[c]);
        assert(fb.tot_s3[c] == fresh.tot_s3[c]);
        assert(fb.tot_c2[c] == fresh.tot_c2[c]);
        assert(fb.tot_s2[c] == fresh.tot_s2[c]);
        assert(fb.tot_c1[c] == fresh.tot_c1[c]);
        assert(fb.tot_adj8[c] == fresh.tot_adj8[c]);
        assert(fb.tot_iso[c] == fresh.tot_iso[c]);
    }
    for (int i = 0; i < gs.n * gs.n; ++i) {
        assert(fb.near_cnt[i] == fresh.near_cnt[i]);
        assert(fb.near1_cnt[i] == fresh.near1_cnt[i]);
        assert(fb.same_adj[i] == fresh.same_adj[i]);
        assert(fb.four_cell_cnt[i][0] == fresh.four_cell_cnt[i][0]);
        assert(fb.four_cell_cnt[i][1] == fresh.four_cell_cnt[i][1]);
        assert(fb.b4_blk_cnt[i][0] == fresh.b4_blk_cnt[i][0]);
        assert(fb.b4_blk_cnt[i][1] == fresh.b4_blk_cnt[i][1]);
    }
}

int main() {
    std::mt19937 rng(12345);
    int sizes[] = {7, 9, 11, 15};
    int total_moves = 0;
    int total_captures = 0;
    for (int sz : sizes) {
        int res = sz * 2 + 5;
        for (int g = 0; g < 30; ++g) {
            cg::GameState gs(sz, res, res);
            cge::FastBoard fb;
            fb.load_state(
                gs.n, gs.init_reserve_black, gs.init_reserve_white, gs.board.data(),
                gs.to_play, gs.phase, gs.reserve_black, gs.reserve_white,
                gs.last_place_idx, gs.candidate_lines_mask, gs.is_bonus_move, gs.chain_length, gs.ply
            );
            std::vector<int> legal;
            while (!gs.done && gs.ply < 250) {
                gs.legal_actions(legal);
                if (legal.empty()) break;
                int act = legal[rng() % legal.size()];

                uint64_t h_before = fb.hash();
                cge::UndoInfo u;
                fb.make_move(act, u);
                fb.unmake_move(u);
                assert(fb.hash() == h_before);
                verify_fb_matches_gs(fb, gs);

                fb.make_move(act, u);
                gs.step(act);
                verify_fb_matches_gs(fb, gs);
                ++total_moves;
            }
            total_captures += gs.total_captures;
        }
    }
    std::cout << "PASS: 120 random games, " << total_moves << " moves, "
              << total_captures << " captures, 100% bit-exact parity!\n";
    return 0;
}
