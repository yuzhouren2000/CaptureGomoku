// Gen-3 Pure Zero-NN Self-Play Joint Physical + Shape Data Generator (powered by trad_v20)
// Exports ALL 31 physical feature terms (18 early/late + 13 static) AND 248 canonical shape counts.
// ZERO neural networks used anywhere.

#include <algorithm>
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

static constexpr int NUM_PHYS_FEATS = 31;

struct SampleV3 {
    int16_t board_n;
    float outcome_black;
    float eg_frac;
    float cur_eval_b;  // current trad_v20 full eval (for baseline comparison)
    float phys[NUM_PHYS_FEATS];
    std::vector<std::pair<int16_t, int16_t>> shapes;
};

static void extract_phys_feats(const TradBoard& b, const TradWeights& tw, float phys[NUM_PHYS_FEATS]) {
    const int* W = tw.w;
    int me = b.to_play;
    int opp = -me;
    int mi = TradBoard::color_idx(me);
    int oi = 1 - mi;
    float sgn = (me == BLACK) ? 1.0f : -1.0f;

    int my_res = b.get_reserve(me);
    int opp_res = b.get_reserve(opp);
    int my_on = b.get_on_board(me);
    int opp_on = b.get_on_board(opp);

    int my_l4c = b.tot_live4_cells[mi];
    int opp_l4c = b.tot_live4_cells[oi];
    bool parity_ahead = (my_res > opp_res);

    int ml4 = 0, ml3 = 0, mb3 = 0, ml2 = 0;
    int ol4 = 0, ol3 = 0, ob3 = 0, ol2 = 0;
    const int nlines = b.num_lines;
    for (int lid = 0; lid < nlines; ++lid) {
        uint32_t m = b.line_bits[lid][mi];
        uint32_t o = b.line_bits[lid][oi];
        uint32_t occ = m | o;
        if (occ == 0) continue;
        int len = b.line_len[lid];
        uint32_t valid = (1u << len) - 1u;
        uint32_t e = valid & ~occ;
        uint32_t e1 = e >> 1, e2 = e >> 2, e3 = e >> 3, e4 = e >> 4, e5 = e >> 5;
        if (m && (m & (m - 1))) {
            uint32_t m1 = m >> 1, m2 = m >> 2, m3 = m >> 3, m4 = m >> 4;
            uint32_t l4 = e & m1 & m2 & m3 & m4 & e5;
            uint32_t l3 = (e & e1 & m2 & m3 & m4 & e5) | (e & m1 & m2 & m3 & e4 & e5);
            uint32_t b3 = (e & m1 & e2 & m3 & m4 & e5) | (e & m1 & m2 & e3 & m4 & e5);
            uint32_t l2 = (e & e1 & m2 & m3 & e4 & e5)
                        | (e & m1 & e2 & m3 & e4 & e5)
                        | (e & e1 & m2 & e3 & m4 & e5)
                        | (e & m1 & e2 & e3 & m4 & e5);
            if (l4) ml4 += __builtin_popcount(l4);
            if (l3) ml3 += __builtin_popcount(l3);
            if (b3) mb3 += __builtin_popcount(b3);
            if (l2) ml2 += __builtin_popcount(l2);
        }
        if (o && (o & (o - 1))) {
            uint32_t o1 = o >> 1, o2 = o >> 2, o3 = o >> 3, o4 = o >> 4;
            uint32_t l4 = e & o1 & o2 & o3 & o4 & e5;
            uint32_t l3 = (e & e1 & o2 & o3 & o4 & e5) | (e & o1 & o2 & o3 & e4 & e5);
            uint32_t b3 = (e & o1 & e2 & o3 & o4 & e5) | (e & o1 & o2 & e3 & o4 & e5);
            uint32_t l2 = (e & e1 & o2 & o3 & e4 & e5)
                        | (e & o1 & e2 & o3 & e4 & e5)
                        | (e & e1 & o2 & e3 & o4 & e5)
                        | (e & o1 & e2 & e3 & o4 & e5);
            if (l4) ol4 += __builtin_popcount(l4);
            if (l3) ol3 += __builtin_popcount(l3);
            if (b3) ob3 += __builtin_popcount(b3);
            if (l2) ol2 += __builtin_popcount(l2);
        }
    }

    int ms4 = std::max(0, my_l4c - 2 * ml4);
    int os4 = std::max(0, opp_l4c - 2 * ol4);
    int ms3 = std::max(0, b.tot_c3[mi] - 2 * ml3 - mb3);
    int os3 = std::max(0, b.tot_c3[oi] - 2 * ol3 - ob3);

    float off_pct = parity_ahead ? 1.0f : (W[46] / 100.0f);
    float def_pct = parity_ahead ? (W[47] / 100.0f) : ((opp_l4c == 0) ? 0.90f : 1.0f);
    float opp_urg = (W[40] / 100.0f) * def_pct;

    int mt3 = ml3 + mb3;
    int ot3 = ol3 + ob3;
    int my_b4 = b.tot_b4_win[mi];
    int opp_b4 = b.tot_b4_win[oi];

    float clump_sc = (b.n <= 9) ? 0.37f : 1.0f;

    // [0..17] Early/Late paired physical features
    phys[0]  = (my_on - opp_on) * sgn;
    phys[1]  = (my_res - opp_res) * sgn;
    phys[2]  = (b.phase == PHASE_PLACE && !b.is_bonus_move) ? ((parity_ahead ? 1.0f : -1.0f) * sgn) : 0.0f;
    phys[3]  = (ml4 * off_pct - ol4 * opp_urg) * sgn;
    phys[4]  = (ms4 * off_pct - os4 * opp_urg) * sgn;
    phys[5]  = (ml3 * off_pct - ol3 * opp_urg) * sgn;
    phys[6]  = (mb3 * off_pct - ob3 * opp_urg) * sgn;
    phys[7]  = (ms3 * off_pct - os3 * opp_urg) * sgn;
    phys[8]  = (ml2 * off_pct - ol2 * opp_urg) * sgn;
    phys[9]  = (my_l4c >= 1 ? 1.0f : 0.0f) * sgn;
    phys[10] = (my_l4c == 0 && opp_l4c >= 2 ? -1.0f : 0.0f) * sgn;
    phys[11] = (my_b4 - opp_b4) * sgn;
    phys[12] = (b.tot_adj8[mi] - b.tot_adj8[oi]) * sgn;
    phys[13] = (b.tot_iso[mi] - b.tot_iso[oi]) * sgn;
    phys[14] = (b.tot_center_w[mi] - b.tot_center_w[oi]) * sgn;
    phys[15] = -(b.tot_clump2x2[mi] - b.tot_clump2x2[oi]) * clump_sc * sgn;
    phys[16] = -(b.tot_heavy[mi] - b.tot_heavy[oi]) * clump_sc * sgn;
    phys[17] = (b.tot_c1[mi] - b.tot_c1[oi]) * sgn;

    // [18..30] Phase-independent physical features
    int my_eff_res = my_res + std::min(my_l4c, 3) * 2;
    int opp_eff_res = opp_res + std::min(opp_l4c, 3) * 2;
    float my_st = (1.0f / (my_eff_res + 1.0f)) * (my_l4c > 0 ? 0.375f : 1.0f);
    float opp_st = (1.0f / (opp_eff_res + 1.0f)) * (opp_l4c > 0 ? 0.375f : 1.0f);
    phys[18] = (opp_st - my_st) * sgn;

    float sd = 0.0f;
    if (my_res <= 4 && opp_l4c >= 2 && my_l4c == 0) sd -= (5 - my_res);
    if (opp_res <= 4 && my_l4c >= 2) sd += (5 - opp_res);
    phys[19] = sd * sgn;

    int on_diff = my_on - opp_on;
    float def_sq = 0.0f;
    if (on_diff < -2 && opp_res >= 6 && (my_res - opp_res) < 6) {
        int d = std::min(-on_diff - 2, 8);
        def_sq -= d * d;
    } else if (on_diff > 2 && my_res >= 6 && (opp_res - my_res) < 6) {
        int d = std::min(on_diff - 2, 8);
        def_sq += d * d;
    }
    phys[20] = def_sq * sgn;

    float f33 = 0.0f;
    if (mt3 >= 2 && opp_l4c == 0) f33 += 1.0f;
    if (ot3 >= 2 && my_l4c == 0) f33 -= opp_urg;
    phys[21] = f33 * sgn;

    float f43 = 0.0f;
    if (ms4 >= 1 && mt3 >= 1 && opp_l4c == 0) f43 += 1.0f;
    if (os4 >= 1 && ot3 >= 1 && my_l4c == 0) f43 -= opp_urg;
    phys[22] = f43 * sgn;

    phys[23] = (b.tot_b4_multi_blk[mi] - b.tot_b4_multi_blk[oi]) * sgn;

    float det = 0.0f;
    if (my_l4c > 0 || mt3 > 0) det += std::min(my_b4, 8);
    if (opp_l4c > 0 || ot3 > 0) det -= std::min(opp_b4, 8);
    phys[24] = det * sgn;

    phys[25] = (b.tot_c2[mi] - b.tot_c2[oi]) * sgn;
    phys[26] = (b.tot_s3[mi] - b.tot_s3[oi]) * sgn;
    phys[27] = (b.tot_s2[mi] - b.tot_s2[oi]) * sgn;
    phys[28] = 1.0f * sgn;
    phys[29] = (!parity_ahead && opp_l4c == 0 && mt3 >= 1 && ml2 >= 2) ? sgn : 0.0f;
    phys[30] = (!parity_ahead && opp_l4c == 0 && ml2 >= 3) ? sgn : 0.0f;
}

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

    for (int r = 0; r < n - 1; ++r) {
        for (int c = 0; c < n - 1; ++c) {
            int s = enc(r, c) + enc(r, c+1)*3 + enc(r+1, c)*9 + enc(r+1, c+1)*27;
            if (s == 0) continue;
            int cid = sym.cid_2x2[s];
            if (cid >= 0) acc[off_2x2 + cid] += sym.sgn_2x2[s];
        }
    }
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
    int total_games = (argc > 1) ? std::atoi(argv[1]) : 600;
    int time_ms     = (argc > 2) ? std::atoi(argv[2]) : 14;
    const char* out_path = (argc > 3) ? argv[3] : "/tmp/texel_gen3.bin";
    int n_workers   = (argc > 4) ? std::atoi(argv[4]) : 4;

    const auto& sym = get_shape_sym();
    std::atomic<int> game_idx{0};
    std::atomic<int> total_samples{0};
    std::atomic<int> b_wins{0}, w_wins{0}, draws{0};
    std::mutex file_mtx;

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) { std::cerr << "Cannot open output file\n"; return 1; }
    int32_t header[3] = { sym.total_canon, NUM_PHYS_FEATS, 0 };
    std::fwrite(header, sizeof(int32_t), 3, fp);

    struct Cfg { int n; int rb; int rw; };
    const Cfg cfgs[3] = {{9, 20, 20}, {11, 25, 25}, {15, 40, 40}};

    std::vector<std::thread> threads;
    for (int tid = 0; tid < n_workers; ++tid) {
        threads.emplace_back([&, tid]() {
            TradEngine eng(1 << 18);
            eng.num_threads = 1;
            std::mt19937 rng(202612257 + tid * 262139);
            std::vector<SampleV3> buf;
            buf.reserve(256);

            while (true) {
                int g = game_idx.fetch_add(1);
                if (g >= total_games) break;

                Cfg cfg = cfgs[g % 3];
                TradBoard b;
                b.reset_new_game(cfg.n, cfg.rb, cfg.rw);
                eng.clear();
                buf.clear();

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
                    int stride = (cfg.n <= 9) ? 1 : ((cfg.n <= 11) ? 2 : 3);
                    if (b.phase == PHASE_PLACE && !b.is_bonus_move && b.ply >= 6 && (step % stride == 0)) {
                        SampleV3 s;
                        s.board_n = static_cast<int16_t>(cfg.n);
                        s.outcome_black = 0.5f;
                        int init_sum = std::max(1, b.init_rb + b.init_rw);
                        int res_sum = b.reserve_black + b.reserve_white;
                        int ph = 256 - (256 * std::min(res_sum, init_sum)) / init_sum;
                        int min_res = std::min(b.reserve_black, b.reserve_white);
                        int det_thresh = std::max(7, b.init_rb / 3);
                        int eg_ramp = (min_res >= det_thresh) ? 0 : ((det_thresh - min_res) * 256) / det_thresh;
                        int eg = std::max(ph, eg_ramp);
                        s.eg_frac = static_cast<float>(eg) / 256.0f;

                        int ev_full = evaluate_trad(b, eng.weights);
                        s.cur_eval_b = static_cast<float>(b.to_play == BLACK ? ev_full : -ev_full);

                        extract_phys_feats(b, eng.weights, s.phys);
                        extract_shape_feats(b, sym, s.shapes);
                        if (!s.shapes.empty()) buf.push_back(std::move(s));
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
                        uint16_t nf = static_cast<uint16_t>(s.shapes.size());
                        std::fwrite(&s.board_n, sizeof(int16_t), 1, fp);
                        std::fwrite(&s.outcome_black, sizeof(float), 1, fp);
                        std::fwrite(&s.eg_frac, sizeof(float), 1, fp);
                        std::fwrite(&s.cur_eval_b, sizeof(float), 1, fp);
                        std::fwrite(s.phys, sizeof(float), NUM_PHYS_FEATS, fp);
                        std::fwrite(&nf, sizeof(uint16_t), 1, fp);
                        std::fwrite(s.shapes.data(), sizeof(std::pair<int16_t, int16_t>), nf, fp);
                    }
                    total_samples += (int)buf.size();
                }

                if ((g + 1) % 100 == 0 || g + 1 == total_games) {
                    std::cout << "Games: " << (g + 1) << "/" << total_games
                              << " Samples: " << total_samples.load()
                              << " (B=" << b_wins.load() << " W=" << w_wins.load()
                              << " D=" << draws.load() << ")" << std::endl;
                }
            }
        });
    }
    for (auto& t : threads) t.join();

    int32_t ns = total_samples.load();
    std::fseek(fp, sizeof(int32_t) * 2, SEEK_SET);
    std::fwrite(&ns, sizeof(int32_t), 1, fp);
    std::fclose(fp);
    std::cout << "DONE Gen-3! Total samples: " << ns << " -> " << out_path << std::endl;
    return 0;
}
