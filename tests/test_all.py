"""Comprehensive verification suite for CaptureGomoku."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from capture_gomoku import (
    BLACK,
    WHITE,
    EMPTY,
    PHASE_PLACE,
    PHASE_CHOOSE_LINE,
    PHASE_REMOVE,
    TERM_NONE,
    TERM_WIPED_OUT,
    TERM_RESERVE_EXHAUSTED,
    TERM_BOARD_FULL,
    NUM_LINE_ACTIONS,
    LINE_D4_PERM,
    CaptureGomokuState,
    HeuristicPlayer,
    d4_transform_array,
    d4_transform_coord,
    d4_transform_policy,
)
from capture_gomoku.engine import (
    HAS_CPP_ENGINE,
    PySearchTree,
    prune_policy_from_visits,
    run_selfplay_bucket,
    make_batched_nn_eval,
)
from capture_gomoku.model import CaptureGomokuNet
from capture_gomoku.pipeline import (
    STAGE1_WEIGHTS,
    compute_adaptive_train_steps,
    resolve_active_stage,
    run_pipeline,
)
from capture_gomoku.selfplay import sample_game_configs


class TestRules(unittest.TestCase):
    def test_single_five_and_remove(self) -> None:
        s = CaptureGomokuState(9, 20, 20)
        # Black at (4,0..3), White at (0,0..3)
        for i in range(4):
            s.step(4 * 9 + i)  # B
            s.step(0 * 9 + i)  # W
        self.assertEqual(s.phase, PHASE_PLACE)
        self.assertEqual(s.to_play, BLACK)
        self.assertEqual(s.reserve_black, 16)
        self.assertEqual(s.on_board_black, 4)

        # Black places (4,4) -> 5 in a row, auto-resolves single line, enters REMOVE
        s.step(4 * 9 + 4)
        self.assertFalse(s.done)
        self.assertEqual(s.to_play, BLACK)
        self.assertEqual(s.phase, PHASE_REMOVE)
        self.assertEqual(s.on_board_black, 0)
        self.assertEqual(s.reserve_black, 20)

        # Black removes White (0, 2) -> enters bonus PLACE for Black
        s.step(0 * 9 + 2)
        self.assertFalse(s.done)
        self.assertEqual(s.to_play, BLACK)
        self.assertEqual(s.phase, PHASE_PLACE)
        self.assertTrue(s.is_bonus_move)
        self.assertEqual(s.chain_length, 1)
        self.assertEqual(s.on_board_white, 3)
        self.assertEqual(s.reserve_white, 16)
        self.assertEqual(s.total_captures, 1)
        self.assertEqual(s.max_chain, 1)

    def test_six_in_a_row_leaves_extra_stone(self) -> None:
        s = CaptureGomokuState(9, 20, 20)
        # Black builds (4,0),(4,1),(4,2) and (4,4),(4,5) using White moves elsewhere
        pts_b = [(4, 0), (4, 1), (4, 2), (4, 4), (4, 5)]
        pts_w = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
        for (br, bc), (wr, wc) in zip(pts_b, pts_w):
            s.step(br * 9 + bc)
            s.step(wr * 9 + wc)
        # Black bridges at (4,3) -> 6-in-a-row!
        s.step(4 * 9 + 3)
        self.assertEqual(s.phase, PHASE_CHOOSE_LINE)
        legal = s.legal_actions()
        # Should have exactly 2 windows along horizontal axis 0: offset=2 ((4,1..5)) and offset=3 ((4,0..4))
        self.assertEqual(len(legal), 2)
        # Choose window (4,0..4) (axis=0, offset=3) -> (4,5) stays on board!
        self.step_choice = 9 * 9 + 0 * 5 + 3
        self.assertIn(self.step_choice, legal)
        s.step(self.step_choice)
        self.assertEqual(s.phase, PHASE_REMOVE)
        self.assertEqual(s.on_board_black, 1)
        self.assertEqual(s.board[4 * 9 + 5], BLACK)

    def test_multi_line_intersection_resolves_only_one(self) -> None:
        s = CaptureGomokuState(9, 25, 25)
        pts_b = [
            (4, 0), (4, 1), (4, 2), (4, 3),
            (0, 4), (1, 4), (2, 4), (3, 4),
        ]
        pts_w = [
            (0, 0), (0, 1), (0, 2), (0, 3),
            (1, 0), (1, 1), (1, 2), (1, 3),
        ]
        for (br, bc), (wr, wc) in zip(pts_b, pts_w):
            s.step(br * 9 + bc)
            s.step(wr * 9 + wc)
        # Black plays (4,4) -> horizontal + vertical 5-in-a-row simultaneously!
        s.step(4 * 9 + 4)
        self.assertEqual(s.phase, PHASE_CHOOSE_LINE)
        legal = s.legal_actions()
        self.assertEqual(len(legal), 2)
        nn = 81
        # Choose horizontal (axis 0, offset 4)
        s.step(nn + 0 * 5 + 4)
        self.assertEqual(s.phase, PHASE_REMOVE)
        # Vertical 4 stones remain on board!
        self.assertEqual(s.on_board_black, 4)
        for r in range(4):
            self.assertEqual(s.board[r * 9 + 4], BLACK)

    def test_reserve_one_saved_by_forming_five(self) -> None:
        s = CaptureGomokuState(7, 5, 5)
        for i in range(4):
            s.step(3 * 7 + i)  # B
            s.step(0 * 7 + i)  # W
        self.assertEqual(s.reserve_black, 1)
        # Black places final reserve stone to complete 5!
        s.step(3 * 7 + 4)
        self.assertFalse(s.done)
        self.assertEqual(s.reserve_black, 5)
        self.assertEqual(s.phase, PHASE_REMOVE)

    def test_opp_zero_on_board_removes_reserve_and_wins_at_zero(self) -> None:
        s = CaptureGomokuState(7, 10, 2)
        # Setup a state where White has 0 on board and 2 in reserve
        s.board[3 * 7 + 0] = BLACK
        s.board[3 * 7 + 1] = BLACK
        s.board[3 * 7 + 2] = BLACK
        s.board[3 * 7 + 3] = BLACK
        s.on_board_black = 4
        s.reserve_black = 6
        s.on_board_white = 0
        s.reserve_white = 2
        s.empty_count = 49 - 4

        # Black forms 5 -> White has 0 on board -> deducts 1 reserve -> reserve_white=1 -> bonus PLACE
        s.step(3 * 7 + 4)
        self.assertFalse(s.done)
        self.assertEqual(s.reserve_white, 1)
        self.assertEqual(s.phase, PHASE_PLACE)
        self.assertTrue(s.is_bonus_move)

        # Black places again (doesn't form 5), passing turn to White (reserve=1)
        s.step(2 * 7 + 0)
        self.assertFalse(s.done)
        self.assertEqual(s.to_play, WHITE)
        # White places final reserve stone (no 5) -> turn passes to Black
        s.step(0 * 7 + 0)
        self.assertFalse(s.done)
        # Now White has 1 on board, 0 in reserve. Black plays a non-capturing move -> White has 0 reserve on turn -> Black wins!
        s.step(2 * 7 + 1)
        self.assertTrue(s.done)
        self.assertEqual(s.winner, BLACK)
        self.assertEqual(s.term_reason, TERM_RESERVE_EXHAUSTED)

    def test_opp_zero_total_immediate_win(self) -> None:
        s = CaptureGomokuState(7, 10, 1)
        s.board[3 * 7 + 0] = BLACK
        s.board[3 * 7 + 1] = BLACK
        s.board[3 * 7 + 2] = BLACK
        s.board[3 * 7 + 3] = BLACK
        s.board[0 * 7 + 0] = WHITE
        s.on_board_black = 4
        s.reserve_black = 6
        s.on_board_white = 1
        s.reserve_white = 0
        s.empty_count = 49 - 5

        s.step(3 * 7 + 4)
        self.assertEqual(s.phase, PHASE_REMOVE)
        s.step(0 * 7 + 0)
        self.assertTrue(s.done)
        self.assertEqual(s.winner, BLACK)
        self.assertEqual(s.term_reason, TERM_WIPED_OUT)

    def test_full_board_reserve_comparison(self) -> None:
        for rb_rem, rw_rem, expected_winner in [(3, 1, BLACK), (1, 4, WHITE), (2, 2, EMPTY)]:
            s = CaptureGomokuState(5, 20, 20)
            # Fill all cells except (4,4) with checkerboard-like pattern that has no 5-in-a-row
            b_cnt = 0
            w_cnt = 0
            for r in range(5):
                for c in range(5):
                    if r == 4 and c == 4:
                        continue
                    # Pattern preventing 5-in-a-row: alternate every 2 cells with row parity shift
                    color = BLACK if ((r + (c // 2)) % 2 == 0) else WHITE
                    s.board[r * 5 + c] = color
                    if color == BLACK:
                        b_cnt += 1
                    else:
                        w_cnt += 1
            s.on_board_black = b_cnt
            s.on_board_white = w_cnt
            s.empty_count = 1
            s.reserve_black = rb_rem + 1  # Black will place 1 stone on (4,4)
            s.reserve_white = rw_rem
            s.to_play = BLACK
            s.step(4 * 5 + 4)
            self.assertTrue(s.done)
            self.assertEqual(s.winner, expected_winner)
            self.assertEqual(s.term_reason, TERM_BOARD_FULL)


class TestModelAndSymmetry(unittest.TestCase):
    def test_model_padding_invariance(self) -> None:
        torch.manual_seed(0)
        model = CaptureGomokuNet(preset="small").eval()

        s = CaptureGomokuState(9, 18, 22)
        s.step(4 * 9 + 4)
        s.step(3 * 9 + 3)
        s.step(4 * 9 + 5)
        sp, gf = s.encode_features()

        sp_9 = torch.from_numpy(sp[None, ...])
        gf_t = torch.from_numpy(gf[None, ...])
        mask_9 = torch.ones((1, 1, 9, 9), dtype=torch.float32)
        lp_9 = torch.tensor([s.last_place_idx], dtype=torch.long)

        sp_15 = torch.zeros((1, 14, 15, 15), dtype=torch.float32)
        sp_15[:, :, :9, :9] = sp_9
        mask_15 = torch.zeros((1, 1, 15, 15), dtype=torch.float32)
        mask_15[:, :, :9, :9] = 1.0
        r0, c0 = divmod(s.last_place_idx, 9)
        lp_15 = torch.tensor([r0 * 15 + c0], dtype=torch.long)

        with torch.inference_mode():
            out9 = model(sp_9, gf_t, board_mask=mask_9, last_place_idx=lp_9)
            out15 = model(sp_15, gf_t, board_mask=mask_15, last_place_idx=lp_15)

        p9 = out9["place_logits"].reshape(9, 9)
        p15 = out15["place_logits"].reshape(15, 15)[:9, :9]
        r9 = out9["remove_logits"].reshape(9, 9)
        r15 = out15["remove_logits"].reshape(15, 15)[:9, :9]

        self.assertLess((p9 - p15).abs().max().item(), 1e-4)
        self.assertLess((r9 - r15).abs().max().item(), 1e-4)
        self.assertLess((out9["line_logits"] - out15["line_logits"]).abs().max().item(), 1e-4)
        self.assertLess((out9["value_logit"] - out15["value_logit"]).abs().max().item(), 1e-4)
        self.assertLess((out9["aux_pred"] - out15["aux_pred"]).abs().max().item(), 1e-4)
        self.assertEqual(out9["aux_pred"].shape, (1, 3))

    def test_unmasked_fast_path_matches_masked(self) -> None:
        torch.manual_seed(7)
        model = CaptureGomokuNet(preset="small").eval()
        s = CaptureGomokuState(11, 25, 25)
        s.step(5 * 11 + 5)
        s.step(5 * 11 + 6)
        sp, gf = s.encode_features()
        sp_t = torch.from_numpy(sp[None, ...])
        gf_t = torch.from_numpy(gf[None, ...])
        ones = torch.ones((1, 1, 11, 11), dtype=torch.float32)
        lp = torch.tensor([s.last_place_idx], dtype=torch.long)

        with torch.inference_mode():
            out_unmasked = model(sp_t, gf_t, board_mask=None, last_place_idx=lp)
            out_masked = model(sp_t, gf_t, board_mask=ones, last_place_idx=lp)

        for key in ("place_logits", "remove_logits", "line_logits", "value_logit", "aux_pred"):
            diff = (out_unmasked[key] - out_masked[key]).abs().max().item()
            self.assertLess(diff, 1e-5, f"Mismatch on {key}: {diff}")

    def test_d4_symmetry_and_line_perm(self) -> None:
        # Build a 6-in-a-row horizontal + 5-in-a-row vertical intersection on 11x11
        n = 11
        base = CaptureGomokuState(n, 30, 30)
        pts_b = [(5, 1), (5, 2), (5, 3), (5, 4), (5, 6), (2, 5), (3, 5), (4, 5), (6, 5)]
        pts_w = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0)]
        for (br, bc), (wr, wc) in zip(pts_b, pts_w):
            base.step(br * n + bc)
            base.step(wr * n + wc)
        # Play (5, 5) -> 3 candidate 5-windows (2 horizontal, 1 vertical)
        base.step(5 * n + 5)
        self.assertEqual(base.phase, PHASE_CHOOSE_LINE)
        sp_base, _ = base.encode_features()

        for t in range(8):
            for idx in range(NUM_LINE_ACTIONS):
                if not ((base.candidate_lines_mask >> idx) & 1):
                    continue
                # Resolve line idx on base, then D4-transform the resulting board
                s1 = base.clone()
                s1.step(n * n + idx)
                b1 = d4_transform_array(np.array(s1.board, dtype=np.int8).reshape(n, n), t)

                # Construct D4-transformed state BEFORE line resolution and resolve transformed line idx
                s2 = CaptureGomokuState(n, 30, 30)
                b_pre = d4_transform_array(np.array(base.board, dtype=np.int8).reshape(n, n), t)
                s2.board = b_pre.reshape(-1).tolist()
                s2.on_board_black = base.on_board_black
                s2.on_board_white = base.on_board_white
                s2.reserve_black = base.reserve_black
                s2.reserve_white = base.reserve_white
                s2.empty_count = base.empty_count
                lr, lc = divmod(base.last_place_idx, n)
                lr2, lc2 = d4_transform_coord(lr, lc, n, t)
                s2.last_place_idx = lr2 * n + lc2
                s2.to_play = base.to_play
                s2.phase = PHASE_CHOOSE_LINE
                new_idx = LINE_D4_PERM[t][idx]
                s2.candidate_lines_mask = 1 << new_idx
                s2.step(n * n + new_idx)
                b2 = np.array(s2.board, dtype=np.int8).reshape(n, n)
                np.testing.assert_array_equal(b1, b2)

            # Also verify isotropic spatial feature D4 equivariance on a general state
            sp_t = d4_transform_array(sp_base, t)
            s_check = CaptureGomokuState(n, 30, 30)
            s_check.board = d4_transform_array(
                np.array(base.board, dtype=np.int8).reshape(n, n), t
            ).reshape(-1).tolist()
            s_check.on_board_black = base.on_board_black
            s_check.on_board_white = base.on_board_white
            s_check.reserve_black = base.reserve_black
            s_check.reserve_white = base.reserve_white
            s_check.empty_count = base.empty_count
            lr, lc = divmod(base.last_place_idx, n)
            lr2, lc2 = d4_transform_coord(lr, lc, n, t)
            s_check.last_place_idx = lr2 * n + lc2
            s_check.to_play = base.to_play
            s_check.phase = PHASE_CHOOSE_LINE
            new_mask = 0
            for idx in range(NUM_LINE_ACTIONS):
                if (base.candidate_lines_mask >> idx) & 1:
                    new_mask |= 1 << LINE_D4_PERM[t][idx]
            s_check.candidate_lines_mask = new_mask
            sp_check, _ = s_check.encode_features()
            np.testing.assert_allclose(sp_t, sp_check, atol=1e-6)

            # Policy array permutation check
            pi = np.arange(n * n + NUM_LINE_ACTIONS, dtype=np.float32)
            pi_t = d4_transform_policy(pi, n, t)
            self.assertEqual(pi_t.shape, (n * n + NUM_LINE_ACTIONS,))


class TestMCTSAndPipeline(unittest.TestCase):
    def test_same_player_backup_sign(self) -> None:
        # Both sides have ample reserve (10) so no reserve-depletion shortcut exists.
        # Black has (3,0..3) and White has (0,0). Playing (3,4) triggers:
        #   PLACE(BLACK) -> REMOVE(BLACK) -> bonus PLACE(BLACK).
        # eval_fn returns +0.9 ONLY when is_bonus_move == True (global_feats[13] == 1.0), 0.0 elsewhere.
        # Correct same-player backup MUST keep +0.9 across both same-player edges so action 19 wins!
        s = CaptureGomokuState(5, 10, 10)
        for c in range(4):
            s.board[3 * 5 + c] = BLACK
        s.board[0 * 5 + 0] = WHITE
        s.on_board_black = 4
        s.reserve_black = 10
        s.on_board_white = 1
        s.reserve_white = 10
        s.empty_count = 25 - 5
        s.to_play = BLACK

        def bonus_eval(sp, gf, ph, lp):
            b = sp.shape[0]
            # Initial total diff is 14 - 11 = 3 (3/60 = 0.05). After capture, |total_diff| >= 4 (4/60 = 0.0667) at ALL depths!
            captured = np.abs(gf[:, 6]) > 0.06
            vals = np.where(
                captured,
                np.where(gf[:, 15] > 0.5, 0.9, -0.9),
                0.0,
            ).astype(np.float32)
            return np.zeros((b, 5 * 5 + NUM_LINE_ACTIONS), dtype=np.float32), vals

        tree = PySearchTree(s, np.random.default_rng(0))
        action, root_val, _ = tree.run(bonus_eval, num_sims=120, add_noise=False, temperature=0.0)
        self.assertEqual(action, 3 * 5 + 4)
        self.assertGreater(root_val, 0.5)

    def test_policy_target_pruning(self) -> None:
        # Child 0 is best (visits=80, Q=+0.4, prior=0.3).
        # Child 1 is a weak noisy move boosted by forced playouts (visits=3, Q=-0.6, prior=0.08).
        # Child 2 is a genuine runner-up (visits=30, Q=+0.35, prior=0.25).
        visits = np.array([80, 3, 30], dtype=np.float32)
        q_vals = np.array([0.4, -0.6, 0.35], dtype=np.float32)
        priors = np.array([0.3, 0.08, 0.25], dtype=np.float32)
        pi = prune_policy_from_visits(visits, q_vals, priors, c_puct=1.5)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(float(pi[1]), 0.0)
        self.assertGreater(float(pi[0]), float(pi[2]))
        self.assertGreater(float(pi[2]), 0.0)

    def test_balanced_board_size_sampling(self) -> None:
        last_seen: dict[int, int] = {}
        counts = {s: 0 for s in [7, 9, 11, 13, 15]}
        max_gap = 0
        for it in range(1, 9):
            buckets = sample_game_configs(
                num_games=40,
                seed=42 + it,
                allowed_sizes=[7, 9, 11, 13, 15],
                sizes_per_iter=2,
                size_weights=STAGE1_WEIGHTS,
                iteration=it,
            )
            self.assertEqual(len(buckets), 2)
            for s in buckets:
                counts[s] += 1
                if s in last_seen:
                    max_gap = max(max_gap, it - last_seen[s])
                last_seen[s] = it
        for s, c in counts.items():
            self.assertGreaterEqual(c, 2, f"Board size {s} appeared only {c} times")
        self.assertLessEqual(max_gap, 4)
        # Active sizes in a single iteration must split num_games evenly (no w^2 double-weighting)
        for it in range(1, 5):
            buckets = sample_game_configs(
                num_games=192,
                seed=100 + it,
                allowed_sizes=[7, 8, 9, 10, 11, 12, 13, 14, 15],
                sizes_per_iter=2,
                iteration=it,
            )
            self.assertEqual(len(buckets), 2)
            self.assertEqual(sorted(len(v) for v in buckets.values()), [96, 96])

    def test_adaptive_train_steps_and_start_cu_stages(self) -> None:
        self.assertEqual(
            compute_adaptive_train_steps(25_600, batch_size=256, target_reuse=0.95, min_steps=60, max_steps=220),
            95,
        )
        self.assertEqual(
            compute_adaptive_train_steps(5_000, batch_size=256, target_reuse=0.95, min_steps=60, max_steps=220),
            60,
        )
        self.assertEqual(
            compute_adaptive_train_steps(90_000, batch_size=256, target_reuse=0.95, min_steps=60, max_steps=220),
            220,
        )
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=12.0, max_cu=48.0, start_cu=7.5), "stage1")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=20.0, max_cu=48.0, start_cu=7.5), "stage2")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=40.0, max_cu=48.0, start_cu=7.5), "stage3")

    def test_stage_curriculum_resolution(self) -> None:
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=3.0, max_cu=48.0), "stage1")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=20.0, max_cu=48.0), "stage2")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=40.0, max_cu=48.0), "stage3")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=3.0, max_cu=30.0), "stage1")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=15.0, max_cu=30.0), "stage2")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=25.0, max_cu=30.0), "stage3")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=0.0, max_cu=0.0), "stage1")
        self.assertEqual(resolve_active_stage("auto", 101, cu_used=0.0, max_cu=0.0), "stage2")
        self.assertEqual(resolve_active_stage("auto", 351, cu_used=0.0, max_cu=0.0), "stage3")
        # skip_stage1 shifts 45% split to stage2/stage3 directly
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=10.0, max_cu=30.0, skip_stage1=True), "stage2")
        self.assertEqual(resolve_active_stage("auto", 1, cu_used=20.0, max_cu=30.0, skip_stage1=True), "stage3")
        self.assertEqual(resolve_active_stage("auto", 50, cu_used=0.0, max_cu=0.0, skip_stage1=True), "stage2")
        self.assertEqual(resolve_active_stage("auto", 150, cu_used=0.0, max_cu=0.0, skip_stage1=True), "stage3")

    def test_cu_based_stage_and_budget_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = run_pipeline(
                drive_dir=Path(tmp),
                run_name="budget_stop_test",
                preset="tiny",
                mode="smoke",
                max_iters=5,
                device_str="cpu",
                allowed_sizes=[7],
                games_per_iter=2,
                train_steps_per_iter=2,
                max_cu=0.0001,
                cu_per_hour=36.0,
            )
            lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertGreaterEqual(rec["cu_used"], 0.0001)
            budget_path = metrics_path.parent / "budget.json"
            self.assertTrue(budget_path.exists())
            b = json.loads(budget_path.read_text(encoding="utf-8"))
            self.assertEqual(b["max_cu"], 0.0001)

    def test_replay_search_analysis(self) -> None:
        n = 7

        def evaluate(sp, gf, ph, lp):
            # A constant estimate of 80% from Black's perspective.
            q = np.where(gf[:, 15] > 0.5, 0.6, -0.6).astype(np.float32)
            return np.zeros((len(sp), n * n + NUM_LINE_ACTIONS), dtype=np.float32), q

        result = run_selfplay_bucket(
            n=n, init_rb_list=[15], init_rw_list=[15], eval_fn=evaluate,
            num_concurrent=1, full_sims=12, fast_sims=8, parallel_leaves=1,
            seed=19, max_plies=40,
        )
        game = result["sample_replays"][0]
        self.assertEqual(len(game["analysis"]), len(game["moves"]))
        self.assertNotIn("analysis", result["game_summaries"][0])
        state = CaptureGomokuState(n, game["rb"], game["rw"])
        for i, (move, entry) in enumerate(zip(game["moves"], game["analysis"])):
            legal = state.legal_actions()
            if len(legal) == 1:
                self.assertIsNone(entry)
            else:
                black_rate, candidates, current_rate = entry
                self.assertTrue(0 <= black_rate <= 1000)
                self.assertTrue(0 <= current_rate <= 1000)
                self.assertTrue(1 <= len(candidates) <= 3)
                self.assertEqual(candidates, sorted(candidates, key=lambda c: (-c[1], c[0])))
                for action, visits, rate in candidates:
                    self.assertIn(action, legal)
                    self.assertGreater(visits, 0)
                    self.assertTrue(0 <= rate <= 1000)
                    if i < 2:
                        self.assertEqual(black_rate, 800)
                        self.assertEqual(current_rate, 800 if state.to_play == BLACK else 200)
                        self.assertEqual(rate, 800 if state.to_play == BLACK else 200)
            state.step(move)


    def test_replay_buffer_resume_preserves_shards(self) -> None:
        from capture_gomoku.train import ReplayBuffer

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            n = 7
            m = 10_000
            for idx in range(1, 7):
                np.savez(
                    rdir / f"iter_{idx:04d}_n07.npz",
                    n=np.int32(n),
                    spatial=np.zeros((m, 14, n, n), dtype=np.float16),
                    global_feats=np.zeros((m, 24), dtype=np.float32),
                    policies=np.zeros((m, n * n + NUM_LINE_ACTIONS), dtype=np.float16),
                    values=np.zeros((m,), dtype=np.float32),
                    aux_targets=np.zeros((m, 3), dtype=np.float32),
                    last_place_idx=np.full((m,), -1, dtype=np.int32),
                    phases=np.zeros((m,), dtype=np.int32),
                    train_policy=np.ones((m,), dtype=np.uint8),
                )
            buf = ReplayBuffer(max_samples=100_000, min_window=40_000)
            loaded = buf.load_from_dir(rdir)
            self.assertEqual(loaded, 60_000)

    def test_reserve_bounds_scale_with_board_size(self) -> None:
        buckets_7 = sample_game_configs(num_games=50, seed=1, allowed_sizes=[7])
        for rb, rw in buckets_7[7]:
            self.assertGreaterEqual(rb, 11)
            self.assertLessEqual(rb, 24)
            self.assertGreaterEqual(rw, 11)
            self.assertLessEqual(rw, 24)

        buckets_15 = sample_game_configs(num_games=50, seed=2, allowed_sizes=[15])
        for rb, rw in buckets_15[15]:
            self.assertGreaterEqual(rb, 24)
            self.assertLessEqual(rb, 44)
            self.assertGreaterEqual(rw, 24)
            self.assertLessEqual(rw, 44)

    def test_score_utility_in_infer_mcts(self) -> None:
        model = CaptureGomokuNet("tiny").eval()
        with torch.no_grad():
            for param in model.value_head.parameters():
                param.zero_()
            for param in model.aux_head.parameters():
                param.zero_()
            # Force aux_head output[0] (stone_diff / 20) to +0.75 (+15 stones)
            model.aux_head[-1].bias[0] = 0.75

        sp = torch.zeros((1, 14, 7, 7), dtype=torch.float32)
        gf = torch.zeros((1, 24), dtype=torch.float32)
        ph = torch.zeros((1,), dtype=torch.long)
        lp = torch.full((1,), -1, dtype=torch.long)

        _, v_pure = model.infer_mcts(sp, gf, ph, lp, score_utility_weight=0.0)
        _, v_util = model.infer_mcts(sp, gf, ph, lp, score_utility_weight=0.15)
        self.assertAlmostEqual(float(v_pure[0]), 0.0, places=5)
        self.assertGreater(float(v_util[0]), 0.10)
        self.assertLessEqual(float(v_util[0]), 1.0)

        with torch.no_grad():
            model.aux_head[-1].bias[0] = -0.75
        _, v_neg = model.infer_mcts(sp, gf, ph, lp, score_utility_weight=0.15)
        self.assertLess(float(v_neg[0]), -0.10)

    def test_td_lambda_targets_in_selfplay(self) -> None:
        n = 7

        def constant_black_advantage(sp, gf, ph, lp):
            q = np.where(gf[:, 15] > 0.5, 0.5, -0.5).astype(np.float32)
            return np.zeros((len(sp), n * n + NUM_LINE_ACTIONS), dtype=np.float32), q

        res = run_selfplay_bucket(
            n=n, init_rb_list=[12], init_rw_list=[12], eval_fn=constant_black_advantage,
            num_concurrent=1, full_sims=12, fast_sims=8, parallel_leaves=1,
            seed=7, max_plies=40,
        )
        td_targets = res["aux_targets"][:, 2]
        self.assertGreater(len(td_targets), 5)
        self.assertTrue(np.all(td_targets >= -1.0) and np.all(td_targets <= 1.0))
        # Early steps should reflect the positive future MCTS root_q signal rather than only terminal z
        self.assertGreater(float(np.abs(td_targets[0] - res["values"][0])), 1e-4)

    def test_board_size_sim_scaling_and_curriculum(self) -> None:
        from capture_gomoku.pipeline import _stage_defaults
        from capture_gomoku.selfplay import scale_sims_for_board_size

        s7 = scale_sims_for_board_size(240, 7)
        s11 = scale_sims_for_board_size(240, 11)
        s15 = scale_sims_for_board_size(240, 15)
        self.assertLess(s7, s11)
        self.assertLess(s11, s15)
        self.assertEqual(s11, 240)

        self.assertEqual(_stage_defaults("stage1")["allowed_sizes"], [7, 9, 11])
        self.assertEqual(_stage_defaults("stage2")["allowed_sizes"], [7, 9, 11, 13, 15])
        self.assertEqual(_stage_defaults("stage3")["allowed_sizes"], [7, 9, 11, 13, 15])

    def test_stage3_dominant_15x15_sampling_and_eval_cadence(self) -> None:
        from capture_gomoku.pipeline import _stage_defaults, STAGE23_WEIGHTS

        self.assertEqual(_stage_defaults("stage1")["eval_every"], 5)
        self.assertEqual(_stage_defaults("stage2")["eval_every"], 5)
        cfg3 = _stage_defaults("stage3")
        self.assertEqual(cfg3["eval_every"], 5)
        self.assertEqual(cfg3["size_weights"], STAGE23_WEIGHTS)

        secondary_sizes = set()
        total_15 = 0
        total_all = 0
        for it in range(1, 13):
            buckets = sample_game_configs(
                num_games=int(cfg3["games_per_iter"]),
                seed=42 + it,
                allowed_sizes=list(cfg3["allowed_sizes"]),
                sizes_per_iter=int(cfg3["sizes_per_iter"]),
                size_weights=cfg3["size_weights"],
                iteration=it,
            )
            self.assertEqual(len(buckets), 2)
            self.assertEqual(len(buckets.get(15, [])), 98)
            others = [s for s in buckets if s != 15]
            self.assertEqual(len(others), 1)
            self.assertEqual(len(buckets[others[0]]), 42)
            secondary_sizes.add(others[0])
            total_15 += len(buckets[15])
            total_all += sum(len(v) for v in buckets.values())
        self.assertEqual(secondary_sizes, {7, 9, 11, 13})
        self.assertEqual(total_15 * 10, total_all * 7)

    def test_static_score_utility_never_penalizes_captures(self) -> None:
        model = CaptureGomokuNet("tiny").eval()
        with torch.no_grad():
            for param in model.value_head.parameters():
                param.zero_()
            for param in model.aux_head.parameters():
                param.zero_()
            model.aux_head[-1].bias[0] = 0.50

        sp = torch.zeros((1, 14, 7, 7), dtype=torch.float32)
        ph = torch.zeros((1,), dtype=torch.long)
        lp = torch.full((1,), -1, dtype=torch.long)

        gf_even = torch.zeros((1, 24), dtype=torch.float32)
        _, v_even = model.infer_mcts(sp, gf_even, ph, lp, score_utility_weight=0.15)

        # Increasing current stone diff (after capturing) at fixed pred_score must NOT reduce utility
        gf_captured = torch.zeros((1, 24), dtype=torch.float32)
        gf_captured[0, 6] = 10.0 / 60.0
        _, v_cap = model.infer_mcts(sp, gf_captured, ph, lp, score_utility_weight=0.15)
        self.assertAlmostEqual(float(v_even[0]), float(v_cap[0]), places=5)

    def test_search_move_preserves_custom_ply0_state(self) -> None:
        from capture_gomoku.engine import search_move

        st = CaptureGomokuState(7, 15, 15)
        st.board[24] = BLACK
        st.on_board_black = 1
        st.empty_count = 48
        st.reserve_black = 14
        st.to_play = WHITE
        self.assertEqual(st.ply, 0)

        def uniform_eval(sp, gf, ph, lp):
            b = len(sp)
            return np.zeros((b, 7 * 7 + NUM_LINE_ACTIONS), dtype=np.float32), np.zeros((b,), dtype=np.float32)

        action, _, _ = search_move(st, uniform_eval, num_sims=12, parallel_leaves=1, seed=3)
        self.assertNotEqual(action, 24)
        self.assertIn(action, st.legal_actions())

    def test_single_size_batch_no_padding_waste(self) -> None:
        from capture_gomoku.train import ReplayBuffer

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            for idx, n in enumerate((7, 15), start=1):
                m = 64
                np.savez(
                    rdir / f"iter_{idx:04d}_n{n:02d}.npz",
                    n=np.int32(n),
                    spatial=np.zeros((m, 14, n, n), dtype=np.float16),
                    global_feats=np.zeros((m, 24), dtype=np.float32),
                    policies=np.zeros((m, n * n + NUM_LINE_ACTIONS), dtype=np.float16),
                    values=np.zeros((m,), dtype=np.float32),
                    aux_targets=np.zeros((m, 3), dtype=np.float32),
                    last_place_idx=np.full((m,), -1, dtype=np.int32),
                    phases=np.zeros((m,), dtype=np.int32),
                    train_policy=np.ones((m,), dtype=np.uint8),
                )
            buf = ReplayBuffer(max_samples=10_000, min_window=1_000)
            buf.load_from_dir(rdir)
            rng = np.random.default_rng(0)
            seen_sizes = set()
            for _ in range(12):
                batch = buf.sample_batch(batch_size=32, rng=rng, augment_d4=False)
                self.assertEqual(float(batch["board_mask"].min()), 1.0)
                seen_sizes.add(int(batch["spatial"].shape[2]))
            self.assertEqual(seen_sizes, {7, 15})

    def test_opp_policy_and_spatial_ownership_targets(self) -> None:
        n = 7

        def uniform_eval(sp, gf, ph, lp):
            b = len(sp)
            return np.zeros((b, n * n + NUM_LINE_ACTIONS), dtype=np.float32), np.zeros((b,), dtype=np.float32)

        res = run_selfplay_bucket(
            n=n, init_rb_list=[12], init_rw_list=[12], eval_fn=uniform_eval,
            num_concurrent=1, full_sims=12, fast_sims=8, parallel_leaves=1,
            seed=11, max_plies=40,
        )
        m = int(res["num_samples"])
        self.assertGreater(m, 5)
        self.assertEqual(res["opp_move_idx"].shape, (m,))
        self.assertEqual(res["ownership"].shape, (m, n, n))
        valid_opp = res["opp_move_idx"][res["opp_move_idx"] >= 0]
        self.assertGreater(len(valid_opp), 0)
        self.assertTrue(np.all(valid_opp < n * n))
        self.assertTrue(np.all(np.isin(res["ownership"], [-1, 0, 1])))

    def test_python_fallback_selfplay_ownership_and_opp(self) -> None:
        from unittest import mock
        import capture_gomoku.engine as eng

        n = 7

        def uniform_eval(sp, gf, ph, lp):
            b = len(sp)
            return np.zeros((b, n * n + NUM_LINE_ACTIONS), dtype=np.float32), np.zeros((b,), dtype=np.float32)

        with mock.patch.object(eng, "HAS_CPP_ENGINE", False):
            res = eng.run_selfplay_bucket(
                n=n, init_rb_list=[12], init_rw_list=[12], eval_fn=uniform_eval,
                num_concurrent=1, full_sims=8, fast_sims=6, parallel_leaves=1,
                seed=23, max_plies=20,
            )
        m = int(res["num_samples"])
        self.assertGreater(m, 3)
        self.assertEqual(res["ownership"].shape, (m, n, n))
        self.assertEqual(res["ownership"].dtype, np.int8)
        self.assertTrue(np.all(np.isin(res["ownership"], [-1, 0, 1])))
        self.assertEqual(res["opp_move_idx"].shape, (m,))

    def test_cpp_search_move_nonzero_ply(self) -> None:
        from capture_gomoku.engine import search_move

        st = CaptureGomokuState(7, 15, 15)
        st.step(24)
        st.step(25)
        self.assertEqual(st.ply, 2)

        def uniform_eval(sp, gf, ph, lp):
            b = len(sp)
            return np.zeros((b, 7 * 7 + NUM_LINE_ACTIONS), dtype=np.float32), np.zeros((b,), dtype=np.float32)

        action, root_val, pi = search_move(st, uniform_eval, num_sims=16, parallel_leaves=4, seed=5)
        self.assertIn(action, st.legal_actions())
        self.assertTrue(-1.0 <= root_val <= 1.0)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=4)

    def test_replay_buffer_resume_no_double_count(self) -> None:
        from capture_gomoku.train import ReplayBuffer

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            n = 7
            m = 1_000
            for idx in range(1, 5):
                np.savez(
                    rdir / f"iter_{idx:04d}_n07.npz",
                    n=np.int32(n),
                    spatial=np.zeros((m, 14, n, n), dtype=np.float16),
                    global_feats=np.zeros((m, 24), dtype=np.float32),
                    policies=np.zeros((m, n * n + NUM_LINE_ACTIONS), dtype=np.float16),
                    values=np.zeros((m,), dtype=np.float32),
                    aux_targets=np.zeros((m, 3), dtype=np.float32),
                    last_place_idx=np.full((m,), -1, dtype=np.int32),
                    phases=np.zeros((m,), dtype=np.int32),
                    train_policy=np.ones((m,), dtype=np.uint8),
                )
            buf = ReplayBuffer(max_samples=100_000, min_window=2_000, initial_seen_samples=50_000)
            buf.load_from_dir(rdir)
            self.assertEqual(buf.total_seen_samples, 50_000)

    def test_internal_node_fpu_sign_cpp_and_py(self) -> None:
        from capture_gomoku.engine import PySearchTree, search_move

        n = 7
        center = 24
        best_def = 25
        action_size = n * n + NUM_LINE_ACTIONS

        def eval_fn(sp, gf, ph, lp):
            b = len(sp)
            logits = np.full((b, action_size), -20.0, dtype=np.float32)
            vals = np.zeros((b,), dtype=np.float32)
            for i in range(b):
                stones = int(np.round(sp[i, 0].sum() + sp[i, 1].sum()))
                if stones == 0:
                    logits[i, center] = 10.0
                    vals[i] = 0.0
                elif stones == 1:
                    logits[i, best_def] = 10.0
                    vals[i] = -0.8
                else:
                    opp_grid = sp[i, 1]
                    r_d, c_d = divmod(best_def, n)
                    vals[i] = 0.4 if opp_grid[r_d, c_d] > 0.5 else 0.9
                    logits[i, 0] = 0.0
            return logits, vals

        st = CaptureGomokuState(n, 15, 15)
        a_cpp, v_cpp, _ = search_move(st, eval_fn, num_sims=40, parallel_leaves=1, add_noise=False, seed=0)
        self.assertEqual(a_cpp, center)
        self.assertLess(v_cpp, 0.52, f"C++ root value inflated by FPU sign bug: {v_cpp}")

        py_tree = PySearchTree(st, np.random.default_rng(0))
        a_py, v_py, _ = py_tree.run(eval_fn, num_sims=40, add_noise=False, temperature=0.0)
        self.assertEqual(a_py, center)
        self.assertLess(v_py, 0.52, f"Python root value inflated by FPU sign bug: {v_py}")

    def test_fp16_rmsnorm_and_global_pool_no_overflow(self) -> None:
        from capture_gomoku.model import MaskedRMSNorm2d, masked_global_pool

        norm = MaskedRMSNorm2d(16).half()
        x = torch.full((2, 16, 15, 15), 500.0, dtype=torch.float16)
        mask = torch.ones((2, 1, 15, 15), dtype=torch.float16)
        y = norm(x, mask)
        self.assertTrue(torch.isfinite(y).all())
        p_out = masked_global_pool(x, mask)
        self.assertTrue(torch.isfinite(p_out).all())

    def test_end_to_end_smoke_cpu(self) -> None:
        model = CaptureGomokuNet("tiny").eval()
        eval_fn = make_batched_nn_eval(model, torch.device("cpu"), use_amp=False)
        sp_res = run_selfplay_bucket(
            n=7, init_rb_list=[12], init_rw_list=[12], eval_fn=eval_fn,
            num_concurrent=1, full_sims=12, fast_sims=4, parallel_leaves=1, seed=1
        )
        if sp_res["num_samples"] > 0:
            self.assertEqual(sp_res["aux_targets"].shape[1], 3)
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = run_pipeline(
                drive_dir=Path(tmp),
                run_name="unit_smoke",
                preset="tiny",
                mode="smoke",
                max_iters=1,
                device_str="cpu",
                allowed_sizes=[7],
                games_per_iter=4,
                train_steps_per_iter=4,
            )
            self.assertTrue(metrics_path.exists())
            lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["iteration"], 1)
            self.assertEqual(rec["stage"], "smoke")
            self.assertIn("elo_estimate", rec)
            self.assertIn("term_counts", rec)
            self.assertIn("avg_captures", rec)
            self.assertGreater(rec["sp_samples"], 0)
            run_dir = metrics_path.parent
            self.assertTrue((run_dir / "anchors.json").exists())
            for fn in ("summary.json", "metrics.json", "opening_komi.json", "games.json", "komi_stats.json"):
                self.assertTrue((run_dir / "dashboard_data" / fn).exists())
            summary_obj = json.loads((run_dir / "dashboard_data" / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("aux_loss", summary_obj)

    def test_annotate_replay_predictions_and_resume_metrics_dedup(self) -> None:
        from capture_gomoku.selfplay import annotate_replay_predictions

        model = CaptureGomokuNet("tiny").eval()
        eval_fn = make_batched_nn_eval(model, torch.device("cpu"), use_amp=False)
        res = run_selfplay_bucket(
            n=7, init_rb_list=[12], init_rw_list=[12], eval_fn=eval_fn,
            num_concurrent=1, full_sims=8, fast_sims=6, parallel_leaves=1, seed=5, max_plies=16,
        )
        replays = [dict(r) for r in res["sample_replays"]]
        self.assertGreater(len(replays), 0)
        annotate_replay_predictions(model, torch.device("cpu"), replays, use_amp=False)
        for rep in replays:
            self.assertEqual(len(rep["pred_diff"]), len(rep["moves"]))
            self.assertEqual(len(rep["pred_rem"]), len(rep["moves"]))
            self.assertTrue(all(isinstance(x, int) for x in rep["pred_diff"]))
            self.assertTrue(all(isinstance(x, int) and x >= 0 for x in rep["pred_rem"]))

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            # First run iter 1, then inject an orphan iter 2 row (as if crash happened before latest.pt save)
            run_pipeline(
                drive_dir=tpath, run_name="dedup_test", preset="tiny", mode="smoke",
                max_iters=1, device_str="cpu", allowed_sizes=[7], games_per_iter=2, train_steps_per_iter=2,
            )
            mpath = tpath / "runs" / "dedup_test" / "metrics.jsonl"
            orphan = json.loads(mpath.read_text(encoding="utf-8").splitlines()[0])
            orphan["iteration"] = 2
            with mpath.open("a", encoding="utf-8") as f:
                f.write(json.dumps(orphan) + "\n")
            run_pipeline(
                drive_dir=tpath, run_name="dedup_test", preset="tiny", mode="smoke",
                max_iters=2, device_str="cpu", allowed_sizes=[7], games_per_iter=2, train_steps_per_iter=2,
            )
            iters = [json.loads(l)["iteration"] for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(iters, [1, 2])

    def test_github_sync_uploading_fallback_and_atomic_commit(self) -> None:
        from unittest import mock
        from capture_gomoku import github_sync as gs

        # 1. download_asset should fall back to <asset>.uploading when rename was interrupted
        release = {"assets": [{"id": 999, "name": "latest.pt.uploading"}]}

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b"checkpoint-bytes"

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "latest.pt"
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp()) as m_open:
                ok = gs.download_asset("owner/repo", release, "latest.pt", dest, "tok")
            self.assertTrue(ok)
            self.assertEqual(dest.read_bytes(), b"checkpoint-bytes")
            self.assertIn("/assets/999", m_open.call_args[0][0].full_url)

            # 2. _push_files_to_branch_atomic should bundle multiple files into 1 commit + 1 ref PATCH
            f1 = Path(tmp) / "a.json"
            f2 = Path(tmp) / "b.json"
            f1.write_text('{"a": 1}', encoding="utf-8")
            f2.write_text('{"b": 2}', encoding="utf-8")
            calls = []

            def fake_api(url, token, method="GET", json_body=None, raw_bytes=None, content_type=None, timeout=120):
                calls.append((method, url))
                if method == "GET" and "/git/ref/heads/" in url:
                    return 200, json.dumps({"object": {"sha": "head123"}}).encode()
                if method == "POST" and "/git/blobs" in url:
                    return 201, json.dumps({"sha": f"blob_{len(calls)}"}).encode()
                if method == "GET" and "/git/commits/head123" in url:
                    return 200, json.dumps({"tree": {"sha": "tree000"}}).encode()
                if method == "POST" and "/git/trees" in url:
                    self.assertEqual(len(json_body["tree"]), 2)
                    return 201, json.dumps({"sha": "tree111"}).encode()
                if method == "POST" and "/git/commits" in url:
                    return 201, json.dumps({"sha": "commit222"}).encode()
                if method == "PATCH" and "/git/refs/heads/" in url:
                    return 200, b"{}"
                raise AssertionError(f"Unexpected API call: {method} {url}")

            with mock.patch.object(gs, "_api_request", side_effect=fake_api):
                gs._push_files_to_branch_atomic(
                    "owner/repo", "gh-pages", [("data/a.json", f1), ("data/b.json", f2)], "tok", "batch update"
                )
            commit_posts = [c for c in calls if c[0] == "POST" and "/git/commits" in c[1]]
            ref_patches = [c for c in calls if c[0] == "PATCH" and "/git/refs/heads/" in c[1]]
            self.assertEqual(len(commit_posts), 1)
            self.assertEqual(len(ref_patches), 1)

            # 3. sync_upload_run prunes stale anchor_iter_*.pt and anchor_iter_*.pt.uploading
            # (When anchor_iter_0005.pt is absent from .sync_state.json, upload_asset replaces old id=12 with id=99.)
            run_dir = Path(tmp) / "run_x"
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "dashboard_data").mkdir(parents=True)
            anc5_path = run_dir / "checkpoints" / "anchor_iter_0005.pt"
            anc5_path.write_bytes(b"anc5")
            st5 = anc5_path.stat()
            (run_dir / ".sync_state.json").write_text(
                json.dumps({"anchor_iter_0005.pt": [int(st5.st_mtime_ns), int(st5.st_size)]})
            )
            (run_dir / "anchors.json").write_text(json.dumps([{"iteration": 5, "elo": 500.0, "file": "anchor_iter_0005.pt"}]))
            deleted_ids = []
            fake_release = {
                "id": 1,
                "assets": [
                    {"id": 10, "name": "anchor_iter_0000.pt"},
                    {"id": 11, "name": "anchor_iter_0000.pt.uploading"},
                    {"id": 12, "name": "anchor_iter_0005.pt"},
                ],
            }

            def fake_sync_api(url, token, method="GET", json_body=None, raw_bytes=None, content_type=None, timeout=120):
                if method == "GET" and "/releases/tags/" in url:
                    return 200, json.dumps(fake_release).encode()
                if method == "DELETE" and "/releases/assets/" in url:
                    deleted_ids.append(int(url.rsplit("/", 1)[-1]))
                    return 204, b""
                if method == "POST" and "/assets?name=" in url:
                    return 201, json.dumps({"id": 99}).encode()
                if method == "PATCH" and "/releases/assets/" in url:
                    return 200, b"{}"
                return 200, b"{}"

            with mock.patch.object(gs, "_api_request", side_effect=fake_sync_api):
                gs.sync_upload_run("owner/repo", "x", run_dir, "tok")
            self.assertIn(10, deleted_ids)
            self.assertIn(11, deleted_ids)
            self.assertNotIn(12, deleted_ids)

    def test_replay_buffer_corrupted_npz_max_iter_and_overwrite_reload(self) -> None:
        from capture_gomoku.train import ReplayBuffer

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            n = 7

            def write_shard(fname: str, m: int) -> None:
                np.savez(
                    rdir / fname,
                    n=np.int32(n),
                    spatial=np.zeros((m, 14, n, n), dtype=np.float16),
                    global_feats=np.zeros((m, 24), dtype=np.float32),
                    policies=np.zeros((m, n * n + NUM_LINE_ACTIONS), dtype=np.float16),
                    values=np.zeros((m,), dtype=np.float32),
                    aux_targets=np.zeros((m, 3), dtype=np.float32),
                    last_place_idx=np.full((m,), -1, dtype=np.int32),
                    phases=np.zeros((m,), dtype=np.int32),
                    train_policy=np.ones((m,), dtype=np.uint8),
                )

            write_shard("iter_0001_n07.npz", 10)
            write_shard("iter_0002_n07.npz", 12)
            # Corrupted half-written shard must be skipped cleanly
            (rdir / "iter_0003_n07.npz").write_bytes(b"corrupted-partial-zip")

            buf = ReplayBuffer(max_samples=1000, min_window=100)
            # Preload with max_iter=1 should skip iter_0002 and corrupted iter_0003
            buf.load_from_dir(rdir, max_iter=1)
            self.assertEqual(buf.total_samples, 10)

            # Overwriting iter_0002 with new size must be loaded on subsequent call (and corrupted iter_0003 skipped)
            write_shard("iter_0002_n07.npz", 15)
            buf.load_from_dir(rdir)
            self.assertEqual(buf.total_samples, 25)

    def test_cycle_groups_hamilton_weights_and_infer_skips_train_aux(self) -> None:
        from capture_gomoku.selfplay import _build_cycle_groups
        from capture_gomoku.pipeline import _stage_defaults
        s1_w = _stage_defaults('stage1')['size_weights']
        cfg2 = _stage_defaults('stage2')
        s2_w = cfg2['size_weights']

        # Stage 1 (7, 9, 11 with weights 2.5, 2.5, 2.0): 7 and 9 must have identical long-run frequency
        s1_counts = {7: 0, 9: 0, 11: 0}
        for c in range(6):
            for grp in _build_cycle_groups([7, 9, 11], s1_w, 2, c):
                for sz in grp:
                    s1_counts[sz] += 1
        self.assertEqual(s1_counts[7], s1_counts[9])
        tot1 = sum(s1_counts.values())
        self.assertAlmostEqual(s1_counts[7] / tot1, 2.5 / 7.0, delta=0.03)
        self.assertAlmostEqual(s1_counts[11] / tot1, 2.0 / 7.0, delta=0.03)

        # _build_cycle_groups respects weights when max <= 0.5
        s2_counts = {7: 0, 9: 0, 11: 0, 13: 0, 15: 0}
        for c in range(10):
            for grp in _build_cycle_groups([7, 9, 11, 13, 15], s1_w, 2, c):
                for sz in grp:
                    s2_counts[sz] += 1
        tot2 = sum(s2_counts.values())
        self.assertAlmostEqual(s2_counts[7] / tot2, 0.25, delta=0.03)
        self.assertAlmostEqual(s2_counts[11] / tot2, 0.20, delta=0.03)

        # Stage 2 dominant-size branch (15x15 = 55%): exact 88/160 = 55% of games on 15x15
        secondary_sizes = set()
        total_15 = 0
        total_all = 0
        for it in range(1, 9):
            buckets = sample_game_configs(
                num_games=int(cfg2["games_per_iter"]),
                seed=100 + it,
                allowed_sizes=list(cfg2["allowed_sizes"]),
                sizes_per_iter=int(cfg2["sizes_per_iter"]),
                size_weights=s2_w,
                iteration=it,
            )
            self.assertEqual(len(buckets), 2)
            self.assertEqual(len(buckets.get(15, [])), 88)
            others = [s for s in buckets if s != 15]
            self.assertEqual(len(others), 1)
            self.assertEqual(len(buckets[others[0]]), 72)
            secondary_sizes.add(others[0])
            total_15 += len(buckets[15])
            total_all += sum(len(v) for v in buckets.values())
        self.assertEqual(secondary_sizes, {7, 9, 11, 13})
        self.assertEqual(total_15 * 20, total_all * 11)

        # Model forward(include_train_aux=False) omits train-only heads
        model = CaptureGomokuNet("tiny").eval()
        sp = torch.zeros((2, 14, 7, 7), dtype=torch.float32)
        gf = torch.zeros((2, 24), dtype=torch.float32)
        out_inf = model(sp, gf, include_train_aux=False)
        self.assertNotIn("opp_place_logits", out_inf)
        self.assertNotIn("spatial_aux", out_inf)

    def test_out_of_sample_validation_and_masked_value_loss(self) -> None:
        from capture_gomoku.train import ReplayBuffer, eval_validation_shards, train_steps

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            n = 7
            m = 64
            shard = rdir / "iter_0001_n07.npz"
            np.savez(
                shard,
                n=np.int32(n),
                spatial=np.zeros((m, 14, n, n), dtype=np.float16),
                global_feats=np.zeros((m, 24), dtype=np.float32),
                policies=np.full((m, n * n + NUM_LINE_ACTIONS), 1.0 / (n * n + NUM_LINE_ACTIONS), dtype=np.float16),
                values=np.where(np.arange(m) % 2 == 0, 1.0, -1.0).astype(np.float32),
                aux_targets=np.zeros((m, 3), dtype=np.float32),
                last_place_idx=np.full((m,), -1, dtype=np.int32),
                phases=np.zeros((m,), dtype=np.int32),
                train_policy=np.where(np.arange(m) % 3 == 0, 1, 0).astype(np.uint8),
                opp_move_idx=np.full((m,), -1, dtype=np.int32),
                ownership=np.zeros((m, n, n), dtype=np.int8),
            )
            model = CaptureGomokuNet("tiny").eval()
            val_stats = eval_validation_shards(
                model, [str(shard)], torch.device("cpu"), batch_size=16, max_batches=4, seed=7
            )
            self.assertIn("val_loss", val_stats)
            self.assertIn("val_value_loss", val_stats)
            self.assertIn("val_policy_loss", val_stats)
            self.assertIn("val_value_acc", val_stats)
            for v in val_stats.values():
                self.assertTrue(np.isfinite(v))

            # train_steps handles both mixed and all-zero train_policy masks cleanly
            buf = ReplayBuffer(max_samples=1000, min_window=100)
            buf.load_from_dir(rdir)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            ema = CaptureGomokuNet("tiny")
            tr, _ = train_steps(model, ema, opt, buf, torch.device("cpu"), num_steps=2, batch_size=8, seed=1)
            self.assertTrue(np.isfinite(tr["train_loss"]))
            self.assertTrue(np.isfinite(tr["value_loss"]))

            with tempfile.TemporaryDirectory() as tmp2:
                mpath = run_pipeline(
                    drive_dir=Path(tmp2),
                    run_name="val_log_test",
                    preset="tiny",
                    mode="smoke",
                    max_iters=1,
                    device_str="cpu",
                    allowed_sizes=[7],
                    games_per_iter=2,
                    train_steps_per_iter=2,
                )
                rec = json.loads(mpath.read_text(encoding="utf-8").splitlines()[0])
                self.assertIn("val_value_loss", rec)
                self.assertIn("val_policy_loss", rec)
                self.assertIn("val_value_acc", rec)
                summ = json.loads((mpath.parent / "dashboard_data" / "summary.json").read_text(encoding="utf-8"))
                self.assertIn("val_value_loss", summ)
                self.assertIn("val_policy_loss", summ)

    def test_warm_start_init_from_path_and_skip_stage1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. Create a source checkpoint with distinct weights
            src_model = CaptureGomokuNet("tiny")
            with torch.no_grad():
                for p in src_model.parameters():
                    p.fill_(0.123)
            src_path = tdir / "source_ckpt.pt"
            torch.save({"model": src_model.state_dict(), "iteration": 99}, src_path)

            # 2. Warm-start new run from src_path with reset_value_head=True
            run_name = "warm_test"
            mpath = run_pipeline(
                drive_dir=tdir,
                run_name=run_name,
                preset="tiny",
                mode="smoke",
                max_iters=1,
                device_str="cpu",
                allowed_sizes=[7],
                games_per_iter=2,
                train_steps_per_iter=1,
                init_from_path=str(src_path),
                reset_value_head=True,
            )
            rec = json.loads(mpath.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rec["iteration"], 1)
            ckpt = torch.load(mpath.parent / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["iteration"], 1)
            # Non-value_head weights should stay close to 0.123 (1 tiny training step), while value_head was reset away from 0.123
            stem_w = ckpt["model"]["spatial_stem.weight"]
            self.assertTrue(torch.allclose(stem_w, torch.full_like(stem_w, 0.123), atol=0.05))
            vh_w = ckpt["model"]["value_head.0.weight"]
            self.assertGreater(float((vh_w - 0.123).abs().max()), 0.01)

            # 3. Subsequent resume must NOT re-load source weights
            with torch.no_grad():
                for p in src_model.parameters():
                    p.fill_(-0.777)
            torch.save({"model": src_model.state_dict(), "iteration": 100}, src_path)
            mpath2 = run_pipeline(
                drive_dir=tdir,
                run_name=run_name,
                preset="tiny",
                mode="smoke",
                max_iters=2,
                device_str="cpu",
                allowed_sizes=[7],
                games_per_iter=2,
                train_steps_per_iter=1,
                init_from_path=str(src_path),
            )
            iters = [json.loads(l)["iteration"] for l in mpath2.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(iters, [1, 2])
            ckpt2 = torch.load(mpath2.parent / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertGreater(float(ckpt2["model"]["spatial_stem.weight"].mean()), -0.5)

    def test_anchor_not_promoted_on_noisy_dip(self) -> None:
        from unittest import mock
        from capture_gomoku import pipeline as pl

        with tempfile.TemporaryDirectory() as tmp:
            # First iter runs normally to initialize anchors/best
            tdir = Path(tmp)
            mpath = run_pipeline(
                drive_dir=tdir,
                run_name="anchor_test",
                preset="tiny",
                mode="smoke",
                max_iters=1,
                device_str="cpu",
                allowed_sizes=[7],
                games_per_iter=2,
                train_steps_per_iter=1,
            )
            anchors_before = json.loads((mpath.parent / "anchors.json").read_text(encoding="utf-8"))

            # Next iter: promoted_best=True (vs_best=0.70) but vs_anchor=0.52 (< 0.62) -> must NOT advance anchor
            calls = []

            def fake_eval_vs_model(model_a, model_b, *args, **kwargs):
                calls.append(1)
                score = 0.70 if len(calls) % 2 == 1 else 0.52
                return {"a_wins": int(round(score * 40)), "b_wins": int(round((1.0 - score) * 40)), "draws": 0, "win_score": score, "per_config": {}}

            with mock.patch.object(pl, "eval_vs_model", side_effect=fake_eval_vs_model):
                mpath_after = run_pipeline(
                    drive_dir=tdir,
                    run_name="anchor_test",
                    preset="tiny",
                    mode="smoke",
                    max_iters=2,
                    device_str="cpu",
                    allowed_sizes=[7],
                    games_per_iter=2,
                    train_steps_per_iter=1,
                )
            anchors_after = json.loads((mpath_after.parent / "anchors.json").read_text(encoding="utf-8"))
            self.assertEqual(len(anchors_after), len(anchors_before))
            rec2 = json.loads(mpath_after.read_text(encoding="utf-8").splitlines()[1])
            self.assertTrue(rec2.get("promoted_best"))

    def test_finetune_defaults_and_lr_schedule(self) -> None:
        from capture_gomoku.pipeline import _compute_lr, _stage_defaults

        self.assertEqual(resolve_active_stage("finetune", 212, cu_used=108.0, max_cu=120.0), "finetune")
        cfg = _stage_defaults("finetune")
        self.assertEqual(cfg["full_sims"], 512)
        self.assertEqual(cfg["fast_sims"], 112)
        self.assertEqual(cfg["lr"], 5e-5)
        self.assertEqual(cfg["max_buffer_samples"], 360_000)
        self.assertEqual(cfg["games_per_iter"], 112)
        self.assertAlmostEqual(_compute_lr(212, 400, 5e-5, "finetune", cu_progress=0.0), 5e-5, places=9)
        self.assertAlmostEqual(_compute_lr(212, 400, 5e-5, "finetune", cu_progress=0.5), 3.125e-5, places=9)
        self.assertAlmostEqual(_compute_lr(212, 400, 5e-5, "finetune", cu_progress=1.0), 1.25e-5, places=9)

    def test_finetune_reset_to_best_idempotent(self) -> None:
        from unittest import mock
        from capture_gomoku import pipeline as pl

        orig_defaults = pl._stage_defaults

        def fast_defaults(stage: str):
            cfg = dict(orig_defaults(stage))
            if stage in ("smoke", "finetune"):
                cfg.update({
                    "full_sims": 6,
                    "fast_sims": 4,
                    "num_concurrent": 1,
                    "parallel_leaves": 1,
                    "batch_size": 8,
                    "eval_every": 999,
                })
            return cfg

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            run_name = "finetune_reset_test"
            with (
                mock.patch.object(pl, "_stage_defaults", side_effect=fast_defaults),
                mock.patch.object(
                    pl,
                    "eval_vs_heuristic",
                    return_value={"nn_wins": 6, "heur_wins": 0, "draws": 0, "win_score": 1.0, "per_config": {}},
                ),
                mock.patch.object(
                    pl,
                    "eval_vs_model",
                    return_value={"a_wins": 7, "b_wins": 4, "draws": 1, "win_score": 0.625, "per_config": {}},
                ),
                mock.patch.object(pl, "evaluate_opening_komi", return_value=[]),
            ):
                mpath = run_pipeline(
                    drive_dir=tdir,
                    run_name=run_name,
                    preset="tiny",
                    mode="smoke",
                    max_iters=1,
                    device_str="cpu",
                    allowed_sizes=[7],
                    games_per_iter=2,
                    train_steps_per_iter=1,
                )
                run_dir = mpath.parent
                ckpt_dir = run_dir / "checkpoints"
                latest_path = ckpt_dir / "latest.pt"
                best_path = ckpt_dir / "best.pt"
                budget_path = run_dir / "budget.json"

                budget = json.loads(budget_path.read_text(encoding="utf-8"))
                budget["cu_used"] = 10.0
                budget_path.write_text(json.dumps(budget, indent=2), encoding="utf-8")

                best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
                for v in best_ckpt["model"].values():
                    if torch.is_floating_point(v):
                        v.fill_(0.05)
                torch.save(best_ckpt, best_path)

                latest_ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
                for key in ("model", "ema_model"):
                    for v in latest_ckpt[key].values():
                        if torch.is_floating_point(v):
                            v.fill_(-0.50)
                torch.save(latest_ckpt, latest_path)

                mpath2 = run_pipeline(
                    drive_dir=tdir,
                    run_name=run_name,
                    preset="tiny",
                    mode="finetune",
                    reset_to_best=True,
                    max_iters=2,
                    max_cu=20.0,
                    cu_per_hour=1.0,
                    device_str="cpu",
                    allowed_sizes=[7],
                    games_per_iter=2,
                    train_steps_per_iter=1,
                )
                budget2 = json.loads(budget_path.read_text(encoding="utf-8"))
                self.assertEqual(budget2.get("finetune_start_cu"), 10.0)
                self.assertEqual(budget2.get("finetune_reset_iter"), 2)
                rows2 = [json.loads(line) for line in mpath2.read_text(encoding="utf-8").splitlines() if line.strip()]
                rec2 = rows2[-1]
                self.assertEqual(rec2["iteration"], 2)
                self.assertEqual(rec2["stage"], "finetune")
                self.assertAlmostEqual(rec2["lr"], 5e-5, places=6)
                latest_after2 = torch.load(latest_path, map_location="cpu", weights_only=False)
                vals2 = [v.float().mean().item() for v in latest_after2["model"].values() if torch.is_floating_point(v)]
                self.assertGreater(sum(vals2) / len(vals2), -0.1)

                best_ckpt["model"] = {
                    k: (v.fill_(0.90) if torch.is_floating_point(v) else v) for k, v in best_ckpt["model"].items()
                }
                torch.save(best_ckpt, best_path)

                budget2["cu_used"] = 15.0
                budget_path.write_text(json.dumps(budget2, indent=2), encoding="utf-8")

                mpath3 = run_pipeline(
                    drive_dir=tdir,
                    run_name=run_name,
                    preset="tiny",
                    mode="finetune",
                    reset_to_best=True,
                    max_iters=3,
                    max_cu=20.0,
                    cu_per_hour=1.0,
                    device_str="cpu",
                    allowed_sizes=[7],
                    games_per_iter=2,
                    train_steps_per_iter=1,
                )
                budget3 = json.loads(budget_path.read_text(encoding="utf-8"))
                self.assertEqual(budget3.get("finetune_start_cu"), 10.0)
                rows3 = [json.loads(line) for line in mpath3.read_text(encoding="utf-8").splitlines() if line.strip()]
                rec3 = rows3[-1]
                self.assertEqual(rec3["iteration"], 3)
                self.assertLess(rec3["lr"], rec2["lr"])
                latest_after3 = torch.load(latest_path, map_location="cpu", weights_only=False)
                vals3 = [v.float().mean().item() for v in latest_after3["model"].values() if torch.is_floating_point(v)]
                self.assertLess(sum(vals3) / len(vals3), 0.4)


@unittest.skipUnless(HAS_CPP_ENGINE, "C++ extension _capture_gomoku_cpp not built")
class TestCppParity(unittest.TestCase):
    def test_200_random_games_parity(self) -> None:
        from capture_gomoku import _capture_gomoku_cpp as cpp  # type: ignore

        rng = np.random.default_rng(2026)
        for g in range(200):
            n = int(rng.integers(7, 16))
            rb = int(rng.integers(10, 61))
            rw = int(rng.integers(10, 61))
            py_s = CaptureGomokuState(n, rb, rw)
            cpp_s = cpp.CppGame(n, rb, rw)

            while not py_s.done and py_s.ply < 400:
                py_legal = py_s.legal_actions()
                cpp_legal = cpp_s.legal_actions()
                self.assertEqual(py_legal, cpp_legal)
                self.assertEqual(py_s.to_play, cpp_s.to_play)
                self.assertEqual(py_s.phase, cpp_s.phase)
                self.assertEqual(py_s.reserve_black, cpp_s.reserve_black)
                self.assertEqual(py_s.reserve_white, cpp_s.reserve_white)
                self.assertEqual(py_s.on_board_black, cpp_s.on_board_black)
                self.assertEqual(py_s.on_board_white, cpp_s.on_board_white)
                self.assertEqual(py_s.empty_count, cpp_s.empty_count)
                self.assertEqual(py_s.last_place_idx, cpp_s.last_place_idx)

                if py_s.ply % 7 == 0 or py_s.phase != PHASE_PLACE:
                    py_sp, py_gf = py_s.encode_features()
                    cpp_sp, cpp_gf = cpp_s.encode_features()
                    np.testing.assert_allclose(py_sp, cpp_sp, atol=1e-5)
                    np.testing.assert_allclose(py_gf, cpp_gf, atol=1e-5)

                if not py_legal:
                    break
                a = int(rng.choice(py_legal))
                py_s.step(a)
                cpp_s.step(a)

            self.assertEqual(py_s.done, cpp_s.done)
            self.assertEqual(py_s.winner, cpp_s.winner)
            self.assertEqual(py_s.term_reason, cpp_s.term_reason)
            self.assertEqual(py_s.total_captures, cpp_s.total_captures)
            self.assertEqual(py_s.max_chain, cpp_s.max_chain)
            self.assertEqual(py_s.board, cpp_s.board)

    def test_cpp_d4_symmetry_roundtrip(self) -> None:
        from capture_gomoku import _capture_gomoku_cpp as cpp  # type: ignore

        n = 11
        py_s = CaptureGomokuState(n, 25, 25)
        cpp_s = cpp.CppGame(n, 25, 25)
        for m in [5 * n + 5, 0 * n + 0, 5 * n + 6, 1 * n + 0, 5 * n + 7]:
            py_s.step(m)
            cpp_s.step(m)

        base_sp, base_gf = py_s.encode_features()
        logits = np.arange(n * n + NUM_LINE_ACTIONS, dtype=np.float32) * 0.1
        for sym in range(8):
            cpp_sp, cpp_gf, cpp_lp = cpp_s.encode_features_d4(sym)
            py_sp_t = d4_transform_array(base_sp, sym)
            np.testing.assert_allclose(cpp_sp, py_sp_t, atol=1e-5)
            np.testing.assert_allclose(cpp_gf, base_gf, atol=1e-5)
            r0, c0 = divmod(py_s.last_place_idx, n)
            r1, c1 = d4_transform_coord(r0, c0, n, sym)
            self.assertEqual(cpp_lp, r1 * n + c1)

            # Transforming logits forward with Python D4 then unpermuting in C++ must recover original logits
            logits_fwd = d4_transform_policy(logits, n, sym)
            logits_back = cpp.unpermute_logits_d4(sym, n, logits_fwd)
            np.testing.assert_allclose(logits_back, logits, atol=1e-5)

    def test_cpp_advance_root_value_sign(self) -> None:
        n = 7

        def player_bias_eval(sp, gf, ph, lp):
            b = sp.shape[0]
            # gf[:, 15] == 1.0 iff BLACK is to play, 0.0 iff WHITE is to play
            vals = np.where(gf[:, 15] > 0.5, 0.8, -0.8).astype(np.float32)
            logits = np.zeros((b, n * n + NUM_LINE_ACTIONS), dtype=np.float32)
            return logits, vals

        res = run_selfplay_bucket(
            n=n,
            init_rb_list=[25],
            init_rw_list=[25],
            eval_fn=player_bias_eval,
            num_concurrent=1,
            full_sims=24,
            fast_sims=12,
            full_prob=0.5,
            parallel_leaves=2,
            seed=1234,
        )
        # First 10 plies cannot reach any 5-in-a-row capture or game end; gf[:, 15] identifies to_play.
        # short_term_q = aux_targets[idx, 2] compares root_q at (idx + 10) converted to idx's perspective.
        # With 10 alternating plies ahead, to_play matches, so root_q at idx+10 must keep the exact sign (+0.8 B / -0.8 W).
        gf = res["global_feats"]
        aux = res["aux_targets"]
        self.assertGreaterEqual(res["num_samples"], 22)
        for idx in range(10):
            short_q = float(aux[idx, 2])
            if gf[idx, 15] > 0.5:
                self.assertGreater(short_q, 0.6, f"Black sample {idx} got corrupted root_q={short_q}")
            else:
                self.assertLess(short_q, -0.6, f"White sample {idx} got corrupted root_q={short_q}")

    def test_pick_action_high_visits_low_temp_no_overflow(self) -> None:
        from capture_gomoku.engine import PySearchTree, search_move

        n = 7
        action_size = n * n + NUM_LINE_ACTIONS

        def peaked_eval(sp, gf, ph, lp):
            b = len(sp)
            logits = np.full((b, action_size), -10.0, dtype=np.float32)
            logits[:, 24] = 10.0
            vals = np.zeros((b,), dtype=np.float32)
            return logits, vals

        st = CaptureGomokuState(n, 20, 20)
        # Low temperature 0.02 (exponent 50) with 200 visits would overflow float32 (200**50 > 1e115)
        a_cpp, _, _ = search_move(st, peaked_eval, num_sims=200, parallel_leaves=4, add_noise=False, temperature=0.02, seed=7)
        self.assertEqual(a_cpp, 24)

        py_tree = PySearchTree(st, np.random.default_rng(7))
        a_py, _, _ = py_tree.run(peaked_eval, num_sims=200, add_noise=False, temperature=0.02)
        self.assertEqual(a_py, 24)

    def test_parallel_leaves_deduplicates_unexpanded_leaf(self) -> None:
        from capture_gomoku.engine import search_move

        # Construct a state where after Black's move 4 (completing 5-in-a-row),
        # PHASE_REMOVE has only 1 White stone on the board (1 legal move inside the tree).
        n = 7
        st = CaptureGomokuState(n, 20, 20)
        # Black plays (0,0),(0,1),(0,2),(0,3); White plays (6,6),(6,5),(6,4),(6,3) -> wait, only 1 White stone needed
        # Place 4 Black stones and 1 White stone by stepping manually? Easier: just use normal game where
        # one move has overwhelming prior so parallel_leaves=4 would collide on the same unexpanded child.
        action_size = n * n + NUM_LINE_ACTIONS
        eval_calls = []

        def tracking_eval(sp, gf, ph, lp):
            b = len(sp)
            eval_calls.append(b)
            # Check no duplicate board states inside the same batch
            if b > 1:
                flat = sp.reshape(b, -1)
                uniq = np.unique(flat, axis=0)
                self.assertEqual(len(uniq), b, "Duplicate unexpanded leaf evaluated in same parallel_leaves batch")
            logits = np.full((b, action_size), -30.0, dtype=np.float32)
            logits[:, 24] = 30.0
            vals = np.zeros((b,), dtype=np.float32)
            return logits, vals

        a, _, _ = search_move(st, tracking_eval, num_sims=24, parallel_leaves=4, add_noise=False, temperature=0.0, seed=11)
        self.assertEqual(a, 24)
        self.assertGreater(sum(eval_calls), 0)


if __name__ == "__main__":
    unittest.main()
