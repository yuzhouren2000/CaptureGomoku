# CaptureGomoku

AlphaZero / KataGo-style AI for CaptureGomoku (variable square boards `7x7..15x15`, configurable/asymmetric initial reserves `10..60`, 5-in-a-row capture & bonus placement chaining).

## Architecture
- **C++17 Batched MCTS (`cpp/game.hpp`, `cpp/mcts.hpp`, `cpp/bindings.cpp`)**: Multi-game concurrent MCTS with virtual loss, FPU reduction, Playout Cap Randomization, and same-player sub-turn backup invariance.
- **KataGo-Inspired Hybrid Transformer (`capture_gomoku/model.py`)**: Interleaved Nested Bottleneck Conv blocks (`GlobalPoolBias`, `MaskedRMSNorm2d`) and `2D-RoPE` Self-Attention + SwiGLU FFN with strict spatial padding invariance.
- **Generalized Training (`capture_gomoku/selfplay.py`, `train.py`, `eval.py`, `pipeline.py`)**: D4 8-fold symmetry augmentation (including 20-way `CHOOSE_LINE` permutations), mixed-size padded training, opening komi / first-mover advantage probe, and resumable Google Drive checkpoints.

## Quick Verification
```bash
python -m unittest tests/test_all.py -v
```
