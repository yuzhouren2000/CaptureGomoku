// Pure Zero-NN Self-Play Data Generator for Texel Shape-Table Optimization
// Generates quiet positions + exact game outcomes from pure C++17 TradEngine self-play.
// ZERO neural networks used anywhere.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "cg_trad_engine.hpp"
#include "cg_trad_shape_tables.hpp"

using namespace cge_trad;

struct Sample {
    float outcome_black;  // 1.0 = Black win, 0.5 = Draw, 0.0 = White win
    float eg_frac;        // endgame fraction [0, 1]
    float base_eval_b;    // current TradEngine static eval from Black perspective
    // Sparse canonical shape counts (feat_id in [0, total_canon), signed count)
    std::vector<std::pair<int16_t, int16_t>> feats;
};

static void extract_shape_feats(const TradBoard& b, const ShapeSymmetry& sym,
                                std::vector<std::pair<int16_t, int16_t>>& out) {
    static thread_local std::vector<int16_t> acc;
    if ((int)acc.size() != sym.total_canon) acc.assign(sym.total_canon, 0);
    else std::fill(acc.begin(), acc.end(), 0);

    const int n = b.n;
    auto enc = [&](int r, int c) -> int {
        int8_t v = b.board[r * n + c];
        return (v == BLACK) ? 1 : ((v == WHITE) ? 2 : 0);
    };

    int off_2x2 = 0;
    int off_p5  = off_2x2 + sym.n_2x2;
    int off_d5  = off_p5  + sym.n_p5;
    int off_p6  = off_d5  + sym.n_d5;

    // 1. PAT2X2
    for (int r = 0; r < n - 1; ++r) {
        for (int c = 0; c < n - 1; ++c) {
            int s = enc(r, c) + enc(r, c+1)*3 + enc(r+1, c)*9 + enc(r+1, c+1)*27;
            if (s == 0) continue;
            int cid = sym.cid_2x2[s];
            if (cid >= 0) acc[off_2x2 + cid] += sym.sgn_2x2[s];
        }
    }
    // 2. PAT_PLUS & PAT_DIAG
    for (int r = 1; r < n - 1; ++r) {
        for (int c = 1; c < n - 1; ++c) {
            int sp = enc(r, c) + enc(r-1, c)*3 + enc(r, c+1)*9 + enc(r+1, c)*27 + enc(r, c-1)*81;
            if (sp != 0) {
                int cid = sym.cid_p5[sp];
                if (cid >= 0) acc[off_p5 + cid] += sym.sgn_p5[sp];
            }
            int sd = enc(r, c) + enc(r-1, c-1)*3 + enc(r-1, c+1)*9 + enc(r+1, c+1)*27 + enc(r+1, c-1)*81;
            if (sd != 0) {
                int cid = sym.cid_d5[sd];
                if (cid >= 0) acc[off_d5 + cid] += sym.sgn_d5[sd];
            }
        }
    }
    // 3. PAT6 (1D 6-cell windows along all lines)
    for (int lid = 0; lid < b.num_lines; ++lid) {
        int len = b.line_len[lid];
        if (len < 6) continue;
        uint32_t b0 = b.line_bits[lid][0];
        uint32_t b1 = b.line_bits[lid][1];
        if ((b0 | b1) == 0) continue;
        for (int s = 0; s <= len - 6; ++s) {
            uint32_t m0 = (b0 >> s) & 0x3Fu;
            uint32_t m1 = (b1 >> s) & 0x3Fu;
            if ((m0 | m1) == 0) continue;
            int code = 0;
            for (int k = 0; k < 6; ++k) {
                int v = ((m0 >> k) & 1u) ? 1 : (((m1 >> k) & 1u) ? 2 : 0);
                code += v * POW3_S[k];
            }
            int cid = sym.cid_p6[code];
            if (cid >= 0) acc[off_p6 + cid] += sym.sgn_p6[code];
        }
    }

    out.clear();
    for (int i = 0; i < sym.total_canon; ++i) {
        if (acc[i] != 0) out.emplace_back(static_cast<int16_t>(i), acc[i]);
    }
}

int main(int argc, char** argv) {
    int total_games = (argc > 1) ? std::atoi(argv[1]) : 900;
    int time_ms     = (argc > 2) ? std::atoi(argv[2]) : 18;
    const char* out_path = (argc > 3) ? argv[3] : "/tmp/texel_gen0.bin";
    int n_workers   = (argc > 4) ? std::atoi(argv[4]) : 2;

    const auto& sym = get_shape_sym();
    std::cout << "ShapeSymmetry: 2x2=" << sym.n_2x2 << " p5=" << sym.n_p5
              << " d5=" << sym.n_d5 << " p6=" << sym.n_p6
              << " TOTAL_CANON=" << sym.total_canon << "\n";

    std::atomic<int> game_idx{0};
    std::atomic<int> total_samples{0};
    std::atomic<int> b_wins{0}, w_wins{0}, draws{0};
    std::mutex file_mtx;

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) { std::cerr << "Cannot open output file\n"; return 1; }
    int32_t header[2] = { sym.total_canon, 0 };
    std::fwrite(header, sizeof(int32_t), 2, fp);

    struct Cfg { int n; int rb; int rw; };
    const Cfg cfgs[3] = {{9, 20, 20}, {11, 25, 25}, {15, 40, 40}};

    std::vector<std::thread> threads;
    for (int tid = 0; tid < n_workers; ++tid) {
        threads.emplace_back([&, tid]() {
            TradEngine eng(1 << 18); // 256K TT per self-play worker (4 MB)
            eng.num_threads = 1;
            std::mt19937 rng(20261224 + tid * 99991);
            std::vector<Sample> buf;
            buf.reserve(256);

            while (true) {
                int g = game_idx.fetch_add(1);
                if (g >= total_games) break;

                Cfg cfg = cfgs[g % 3];
                TradBoard b;
                b.reset_new_game(cfg.n, cfg.rb, cfg.rw);
                eng.clear();
                buf.clear();

                // Diverse random opening (4 to 6 plies near center)
                int open_plies = 4 + (rng() % 3);
                int mid = cfg.n / 2;
                int rad = (cfg.n <= 9) ? 2 : 3;
                for (int k = 0; k < open_plies && !b.done; ++k) {
                    std::vector<int> cands;
                    for (int r = mid - rad; r <= mid + rad; ++r)
                        for (int c = mid - rad; c <= mid + rad; ++c) {
                            int idx = r * cfg.n + c;
                            if (b.board[idx] == EMPTY) cands.push_back(idx);
                        }
                    if (cands.empty()) break;
                    int mv = cands[rng() % cands.size()];
                    UndoInfo u;
                    b.make_move(mv, u);
                }

                for (int step = 0; step < 360 && !b.done; ++step) {
                    // Record quiet positions (stride 2 on 15x15 to keep dataset balanced)
                    if (b.phase == PHASE_PLACE && !b.is_bonus_move &&
                        b.tot_live4_cells[0] == 0 && b.tot_live4_cells[1] == 0 &&
                        b.ply >= 8 && (cfg.n <= 11 || (step % 2 == 0))) {
                        Sample s;
                        s.outcome_black = 0.5f;
                        int init_sum = std::max(1, b.init_rb + b.init_rw);
                        int res_sum = b.reserve_black + b.reserve_white;
                        int ph = 256 - (256 * std::min(res_sum, init_sum)) / init_sum;
                        int min_res = std::min(b.reserve_black, b.reserve_white);
                        int det_thresh = std::max(7, b.init_rb / 3);
                        int eg_ramp = (min_res >= det_thresh) ? 0 : ((det_thresh - min_res) * 256) / det_thresh;
                        int eg = std::max(ph, eg_ramp);
                        s.eg_frac = static_cast<float>(eg) / 256.0f;
                        int ev = evaluate_trad(b, eng.weights);
                        s.base_eval_b = static_cast<float>(b.to_play == BLACK ? ev : -ev);
                        extract_shape_feats(b, sym, s.feats);
                        if (!s.feats.empty()) buf.push_back(std::move(s));
                    }

                    int64_t nodes = 0; int d = 0, sc = 0;
                    int mv = eng.search(b, time_ms, &nodes, &d, &sc);
                    UndoInfo u;
                    b.make_move(mv, u);
                }

                float outcome = 0.5f;
                if (b.winner == BLACK) { outcome = 1.0f; ++b_wins; }
                else if (b.winner == WHITE) { outcome = 0.0f; ++w_wins; }
                else { ++draws; }

                {
                    std::lock_guard<std::mutex> lk(file_mtx);
                    for (auto& s : buf) {
                        s.outcome_black = outcome;
                        uint16_t nf = static_cast<uint16_t>(s.feats.size());
                        std::fwrite(&s.outcome_black, sizeof(float), 1, fp);
                        std::fwrite(&s.eg_frac, sizeof(float), 1, fp);
                        std::fwrite(&s.base_eval_b, sizeof(float), 1, fp);
                        std::fwrite(&nf, sizeof(uint16_t), 1, fp);
                        std::fwrite(s.feats.data(), sizeof(std::pair<int16_t, int16_t>), nf, fp);
                    }
                    total_samples += (int)buf.size();
                }

                if ((g + 1) % 100 == 0) {
                    std::cout << "Progress: " << (g + 1) << "/" << total_games
                              << " games | samples=" << total_samples.load()
                              << " | B=" << b_wins.load() << " W=" << w_wins.load() << " D=" << draws.load() << "\n" << std::flush;
                }
            }
        });
    }

    for (auto& th : threads) th.join();
    int32_t nsamp = total_samples.load();
    std::fseek(fp, sizeof(int32_t), SEEK_SET);
    std::fwrite(&nsamp, sizeof(int32_t), 1, fp);
    std::fclose(fp);
    std::cout << "DONE: " << total_games << " games, " << nsamp << " quiet samples saved to " << out_path << "\n";
    return 0;
}
