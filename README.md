# CaptureGomoku

AlphaZero / KataGo-style AI for CaptureGomoku (variable square boards `7x7..15x15`, configurable/asymmetric initial reserves `10..60`, 5-in-a-row capture & bonus placement chaining).

[Training dashboard](https://yuzhouren2000.github.io/CaptureGomoku/) · [AI Studio](https://yuzhouren2000.github.io/CaptureGomoku/studio/) · [棋理研究 / Strategy guide](https://yuzhouren2000.github.io/CaptureGomoku/theory/)

The Chinese [strategy guide](research/capture_theory/README.md) derives opening and middlegame principles from the rules, traces one position through a full game, and compares the analysis with self-play and model predictions. It also includes a [computer-assisted 7×7 proof](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/10).

## Architecture
- **C++17 Batched MCTS (`cpp/game.hpp`, `cpp/mcts.hpp`, `cpp/bindings.cpp`)**: Multi-game concurrent MCTS with virtual loss, FPU reduction, Playout Cap Randomization, and same-player sub-turn backup invariance.
- **KataGo-Inspired Hybrid Transformer (`capture_gomoku/model.py`)**: Interleaved Nested Bottleneck Conv blocks (`GlobalPoolBias`, `MaskedRMSNorm2d`) and `2D-RoPE` Self-Attention + SwiGLU FFN with strict spatial padding invariance.
- **Generalized Training (`capture_gomoku/selfplay.py`, `train.py`, `eval.py`, `pipeline.py`)**: D4 8-fold symmetry augmentation (including 20-way `CHOOSE_LINE` permutations), mixed-size padded training, opening komi / first-mover advantage probe, and resumable Google Drive checkpoints.

## Replay analysis

New self-play replays record MCTS results before each action in `analysis`, aligned with `moves`. A search entry is `[black_win_rate, [[action, visits, win_rate], ...], current_win_rate]`, with up to three visited actions ranked by visit count. Candidate rates and `current_win_rate` use the searching player's perspective. The chart plots Black's estimate only on Black turns and White's estimate only on White turns on the left axis, and overlays actual/predicted final stone difference (`pred_diff`, tenths of a stone, Black − White) or predicted remaining plies (`pred_rem`) on the right axis. Rates are tenths of a percent, derived from the search score (a draw counts as half a win). Forced moves without search are `null`; older games have no `analysis` or prediction fields, and the previous two-value entry format remains readable.

## Quick Verification
```bash
python -m unittest tests/test_all.py -v
```
