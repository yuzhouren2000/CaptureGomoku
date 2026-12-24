# CaptureGomoku Pure C++17 Non-NN Engine — Benchmark & Engineering Report (`v10` – `v31`)

## 1. Hard Constraints Verification
- **Zero Neural Networks at Runtime**: Verified via source audit across `non_nn_engine/latest/*.{hpp,cpp}` — 100% pure C++17 (`FastBoard` bitboard/incremental state + 180-feature classical/Gomoku-pattern/N-Tuple extractors + LightGBM decision-tree GBDTs + 2-thread PUCT-MCTS + Zobrist Eval Cache).
- **Per-Move Latency ≤ 500 ms**: All `v16`–`v31` evaluations ran at `--time-ms 460`, with verified worst-case single-move latency **`459.8 ms – 464.4 ms`** (strictly `< 500 ms`).
- **Git Archiving**: Every milestone version (`v10`–`v15`, `v16`, `v17`, `v18`, `v19`, `v24`, `v25`, `v26`, `v28`, `v29`, `v30`, `v31`, and `latest/`) is committed on branch `feat/non-nn-cpp17-engine` in this repository. (Remote `git push` requires GitHub credentials outside the sandbox VM; run `git push -u origin feat/non-nn-cpp17-engine` from a machine with push access.)

## 2. Final Production Engine (`v31` -> `non_nn_engine/latest/`)
- **Search Architecture**: 2-thread Root-Parallel Lazy PUCT-MCTS (`c_puct = 1.25 / 1.45`, `fpu_reduction = 0.22`, `policy_temp = 0.65`, `remove_temp = 0.60`, `limit = 28 / 16 / 12`) with 1–3 ply exact-state Tree Reuse, per-worker 131k-entry 64-bit Zobrist Eval Cache, Tiered Policy Expansion (`128 / 48 / 24` trees -> **13x faster** inner expansion), and **Exact 2-Ply & 4-Ply Endgame Reserve Theorems**.
- **Value Evaluator (`gbdt_eval.hpp`, 180 bit-exact C++ features)**:
  - `98` base board/window/reserve features (`fast_features.hpp`)
  - `22` spatial spread / choked-stone / chain-unblock / quadrant features (`extract_extra_22`)
  - `20` tactical fork (`double-4`, `4-3`, `double-3`), peak-threat & endgame-parity features (`extract_tactical_20`)
  - `26` exact 6-cell Gomoku/Renju pattern LUT features (`LIVE_4`, `SLEEP_4`, `LIVE_3`, `BROKEN_3`, `LIVE_2`, `DOUBLE_L3`, `4-3 FORK` in `gomoku_patterns.hpp`)
  - `14` **5-Fold Block-OOF De-Confounded Residual N-Tuple** features (`Line-6`, `Line-7`, `3×3 D4` trained on `y - y_base` in `ntuple_lut.hpp`)
  - Dual Board-Specialized LightGBM GBDTs (`Small n<=11: 550×63`, `Large n>=13: 650×63`), calibrated to `2 * sigmoid(val_logit) - 1`, trained on **142,267** positions (`130,827` self-play + `11,440` on-policy DAgger R1+R2).
  - **Honest Block-Level Validation**: `Overall R² = 0.6632`, **`SignAcc = 81.09%`** (`n=9: 0.6701`, `n=11: 0.6924`, `n=13: 0.6692`, **`n=15: 0.6516`**).
- **Policy Evaluators**:
  - `PHASE_PLACE` (`gbdt_policy.hpp`): `128×31` LambdaRank GBDT on **48 features** (`34` base + `4` Residual N-Tuple deltas + `10` Gomoku pattern creation/blocking deltas) — **Val Top-1 = 45.7%, Top-3 = 75.1%, Top-5 = 88.6%**.
  - `PHASE_REMOVE` (`gbdt_remove_policy.hpp`): `96×31` LambdaRank GBDT on **24 features** (including `unblock_my_w4/w3/w2` chain-capture bombs) — **Val Top-1 = 44.3%, Top-3 = 70.3%, Top-5 = 83.6%**.

## 3. Verified Progression Table (`--time-ms 460`, vs `lv10.onnx`)

| Version | Key Architecture | vs `lv10 @ 1–8po` | `9×9` vs `lv10 @ 64po` | `15×15` vs `lv10 @ 64po` | Max Move | Nodes / Move (`9×9` / `15×15`) |
|---|---|---|---|---|---|---|
| `v15` | Alpha-Beta + linear eval | `8–0` vs `1po`, `0–8` vs `8po` | — | — | `<480ms` | — |
| `v16` | First PUCT-MCTS + 98-feat GBDT | `1–3 (25%)` vs `8po` | — | — | `<480ms` | ~8k / ~3k |
| `v17` | Lazy expand + 2-thread root-parallel | `4–1 (80%)` vs `4po` @ 25ms | — | — | `461.0ms` | 120k / 24k |
| `v18` | N-Tuple LUTs + `400×63` GBDT | **`4–0 (100%)` vs `8po`** | `1–1 (50%)` | `0–2` | `462ms` | ~110k / ~25k |
| `v23_ab` | Policy-Guided Alpha-Beta PVS + TT | `1–3 (25%)` vs `8po` | `0–2` | `0–2` (`33:33`, `37:36`) | `461ms` | `d=5.9 / 2.9` |
| `v24` | Dual `450×63` (134 feats) + 38-feat Policy | — | **`3–3 (50.0%)`** (B+W wins!) | `0–6` | `464.4ms` | 125k–373k / 29k–51k |
| `v25` | + Zobrist Cache + Tiered Policy (13x faster inner expand) | `2–2 (50%)` vs `8po` (won 15×15 B!) | **`2–2 (50.0%)`** (B+W wins!) | `0–4` (`21:21` 315-ply, `37:36`) | `462.3ms` | 123k–148k / 31k–54k |
| `v28` | + 26 Exact Gomoku Patterns + 48-feat Policy | — | `1–3 (25%)` (won 9×9 B `20:18`) | `0–4` | `459.6ms` | 93k–456k / 33k–43k |
| `v29` | + 5-Fold Residual N-Tuple (`SignAcc=81.09%`) | — | `1–3 (25%)` | `0–4` | `460.6ms` | 94k–208k / 35k–70k |
| `v30` | Sharp Deep-PV (`temp=0.35, c_puct=0.90/1.10`) | `1–3 (25%)` vs `8po` | `1–3 (25%)` (`d=25.2`) | `0–4` (`24:24, 36:35, 33:33`, `d=17.9`) | `460.5ms` | 187k–362k / 30k–67k |
| **`v31`** | **`v29` Residual-NT + Gomoku Patterns + Wide Exploration (`temp=0.65, c_puct=1.25/1.45`)** | — | **`2–2 (50.0%)`** (B+W wins!) | `0–4` (`27:27` 239-ply) | **`459.8ms`** | **119k–454k / 36k–52k** |

## 4. Key Engineering Findings & Remaining Gap to 80% vs `lv10 @ 64po`
1. **PUCT-MCTS decisively outperforms Alpha-Beta PVS** (`4–0` vs `1–3` on `lv10 @ 8po`) under noisy non-NN leaf evaluation (`R² ~ 0.66`), because MCTS averages leaf variance ($O(1/\sqrt{N})$) and handles multi-step `PLACE -> CHOOSE_LINE -> REMOVE -> BONUS` chains natively.
2. **Value Target Calibration (`2*sigmoid(logit)-1` vs `tanh(logit)`)** is critical: over-sharpening (`tanh(logit)`) caused Black to turn passive on `9×9` and lose `cap=0` games by the Endgame Parity Theorem.
3. **De-Confounded Residual N-Tuple (`y - y_base`) + 5-Fold Block-OOF** solved in-sample N-Tuple overfitting and pushed honest block-level `15×15 Val R²` to `0.6516` and `SignAcc` to `81.09%`.
4. **Honest Gap Analysis (Why `9×9` hit `50%` while `15×15` is `0%` despite repeated `21:21 / 24:24 / 27:27 / 33:33 / 36:35` ties/1-capture losses)**:
   - On `9×9`, `v24/v25/v31` reaches **50.0% combined (`7/14`, including both Black and White wins)** vs `lv10 @ 64po` at `120k–454k` nodes/move.
   - On `15×15`, `v25`–`v31` routinely match `lv10 @ 64po` capture-for-capture through 150–315 plies (22–38 captures), losing repeatedly by **0–1 capture** (`res=0:0` or `res=3:0`). Closing the final 1-capture gap on `15×15` to reach `80%` requires pushing non-NN `15×15` leaf `Val R²` from `0.65` into the `0.78+` regime (e.g., via multi-scale spatial 2D pattern tables / VCF-VCT continuous-four threat search / 100k+ on-policy `15×15` DAgger positions).
