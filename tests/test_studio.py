"""Tests for CaptureGomoku local Studio (ModelRegistry, LiveMCTSEngine, aiohttp/WebSocket server)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from aiohttp.test_utils import AioHTTPTestCase, unittest_run_loop

from capture_gomoku.analyzer import (
    LiveMCTSEngine,
    ModelRegistry,
    action_label,
    state_from_dict,
    state_to_dict,
)
from capture_gomoku.game_py import (
    BLACK,
    EMPTY,
    PHASE_CHOOSE_LINE,
    PHASE_PLACE,
    PHASE_REMOVE,
    WHITE,
    CaptureGomokuState,
)
from capture_gomoku.studio_server import MODELS_DIR, create_app


class TestStudioEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = ModelRegistry(MODELS_DIR, cache_size=2)

    def test_manifest_has_10_models(self) -> None:
        self.assertEqual(len(self.registry.manifest), 10)
        ids = [m["id"] for m in self.registry.manifest]
        self.assertEqual(ids, [f"lv{i:02d}" for i in range(1, 11)])
        elos = [m["elo"] for m in self.registry.manifest]
        self.assertEqual(elos, sorted(elos))

    def test_load_v2_and_v4_checkpoints(self) -> None:
        _, meta1 = self.registry.get_model("lv01")
        self.assertFalse(meta1["has_ownership"])
        self.assertFalse(meta1["has_opp_policy"])
        _, meta10 = self.registry.get_model("lv10")
        self.assertTrue(meta10["has_ownership"])
        self.assertTrue(meta10["has_opp_policy"])

    def test_mcts_live_ponder_place_remove_choose_line_and_subtree_reuse(self) -> None:
        engine = LiveMCTSEngine(self.registry, batch_size=4)
        st = CaptureGomokuState(7, 15, 15)
        engine.set_position(st, "lv10")
        self.assertEqual(engine.root.visits, 0)
        self.assertTrue(engine.root.expanded)
        for _ in range(8):
            engine.step_batch(4)
        snap = engine.snapshot(top_k=10)
        self.assertEqual(snap["visits"], engine.root.visits)
        self.assertGreater(snap["visits"], 10)
        self.assertTrue(snap["has_ownership"])
        self.assertTrue(snap["has_opp_policy"])
        self.assertTrue(len(snap["candidates"]) > 0)
        self.assertTrue(len(snap["candidates"][0]["pv"]) > 0)
        best_act = snap["candidates"][0]["action"]

        # Subtree reuse: step to best_act should reuse child if expanded
        st2 = st.clone()
        st2.step(best_act)
        engine.set_position(st2, "lv10")
        self.assertIsNotNone(engine.root)
        # Continue stepping on st2
        engine.step_batch(4)
        snap2 = engine.snapshot(top_k=5)
        self.assertGreater(snap2["visits"], 1)

        # Test REMOVE phase & CHOOSE_LINE phase state round-trip
        st_rm = CaptureGomokuState(9, 20, 20)
        for i in range(4):
            st_rm.step(4 * 9 + i)  # B
            st_rm.step(0 * 9 + i)  # W
        st_rm.step(4 * 9 + 4)  # B makes 5 -> PHASE_REMOVE
        self.assertEqual(st_rm.phase, PHASE_REMOVE)
        d_rm = state_to_dict(st_rm)
        st_rm2 = state_from_dict(d_rm)
        self.assertEqual(st_rm2.phase, PHASE_REMOVE)
        engine.set_position(st_rm2, "lv10")
        engine.step_batch(4)
        snap_rm = engine.snapshot(top_k=5)
        self.assertGreater(len(snap_rm["candidates"]), 0)
        self.assertTrue(snap_rm["candidates"][0]["label"].startswith("移除 "))

        # CHOOSE_LINE (6-in-a-row bridge)
        st_cl = CaptureGomokuState(9, 20, 20)
        pts_b = [(4, 0), (4, 1), (4, 2), (4, 4), (4, 5)]
        pts_w = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
        for (br, bc), (wr, wc) in zip(pts_b, pts_w):
            st_cl.step(br * 9 + bc)
            st_cl.step(wr * 9 + wc)
        st_cl.step(4 * 9 + 3)
        self.assertEqual(st_cl.phase, PHASE_CHOOSE_LINE)
        st_cl2 = state_from_dict(state_to_dict(st_cl))
        engine.set_position(st_cl2, "lv10")
        engine.step_batch(4)
        snap_cl = engine.snapshot(top_k=5)
        self.assertTrue(len(snap_cl["candidates"]) >= 2)
        self.assertIsNotNone(snap_cl["candidates"][0]["line_coords"])

    def test_choose_move_and_compare_and_analyze_game(self) -> None:
        engine = LiveMCTSEngine(self.registry, batch_size=4)
        st = CaptureGomokuState(7, 15, 15)
        mv = engine.choose_move(st, "lv10", num_sims=12)
        self.assertIn(mv["action"], st.legal_actions())
        h_mv = engine.choose_move(st, "heuristic", num_sims=1)
        self.assertIn(h_mv["action"], st.legal_actions())
        raw_mv = engine.choose_move(st, "lv10", num_sims=1)
        self.assertIn(raw_mv["action"], st.legal_actions())

        prog = []
        rows = engine.compare_all_models(st, sims_per_model=6, progress_cb=lambda d, t, r: prog.append(d))
        self.assertEqual(len(rows), 10)
        self.assertEqual(prog[-1], 10)

        # Analyze 2-move mini game
        m1 = mv["action"]
        st2 = st.clone()
        st2.step(m1)
        m2 = engine.choose_move(st2, "lv10", num_sims=8)["action"]
        plies = engine.analyze_full_game("lv10", 7, 15, 15, [m1, m2], sims_per_move=6)
        self.assertEqual(len(plies), 3)
        self.assertIn("win_black", plies[0])
        self.assertIn("blunder_level", plies[0])

    def test_subtree_reuse_unvisited_and_visited_preserves_to_play_and_takes_cap5(self) -> None:
        # 1. Unvisited corner move after pondering must NOT corrupt root.to_play
        engine = LiveMCTSEngine(self.registry, batch_size=8)
        st0 = CaptureGomokuState(15, 40, 40)
        engine.set_position(st0, "lv10")
        for _ in range(4):
            engine.step_batch(8)
        st1 = st0.clone()
        st1.step(210)  # A15 (unvisited during ponder)
        engine.set_position(st1, "lv10")
        self.assertEqual(engine.root.to_play, WHITE)
        self.assertEqual(engine.root.to_play, engine.root.state.to_play)
        self.assertIsNone(engine.root.parent)

        # 2. Visited subtree reuse must negate value_sum when to_play changes
        for _ in range(8):
            engine.step_batch(8)
        snap_before = engine.snapshot(top_k=5)
        self.assertGreater(len(snap_before["candidates"]), 0)
        best_c = snap_before["candidates"][0]
        self.assertLess(best_c["winrate_loss"], 0.05)
        self.assertLess(abs(best_c["winrate_black"] - snap_before["mcts_win_black"]), 0.15)
        st2 = st1.clone()
        st2.step(best_c["action"])
        engine.set_position(st2, "lv10")
        self.assertEqual(engine.root.to_play, st2.to_play)
        self.assertIsNone(engine.root.parent)
        snap_after = engine.snapshot(top_k=5)
        self.assertLess(abs(snap_after["mcts_win_black"] - best_c["winrate_black"]), 0.25)

        # 3. After pondering on Black's turn + unvisited Black move, White with rw=1 and 4-in-a-row must CAP5
        st_cap = CaptureGomokuState(9, 20, 20)
        # Black plays (0,0..0,3) on top edge; White builds (4,0..4,3) leaving (4,4) as CAP5
        b_pts = [(0, 0), (0, 1), (0, 2), (0, 3)]
        w_pts = [(4, 0), (4, 1), (4, 2), (4, 3)]
        for (br, bc), (wr, wc) in zip(b_pts, w_pts):
            st_cap.step(br * 9 + bc)
            st_cap.step(wr * 9 + wc)
        st_cap.reserve_white = 1  # non-CAP5 move leaves rw=0 (suicide)
        engine.set_position(st_cap, "lv10")
        for _ in range(2):
            engine.step_batch(8)
        st_cap_after_b = st_cap.clone()
        st_cap_after_b.step(8 * 9 + 8)  # unvisited corner move I9 by Black
        mv = engine.choose_move(st_cap_after_b, "lv10", num_sims=32)
        self.assertEqual(engine.root.to_play, WHITE)
        self.assertEqual(mv["action"], 4 * 9 + 4)


class TestStudioServer(AioHTTPTestCase):
    async def get_application(self):
        return create_app(MODELS_DIR, cache_size=2)

    @unittest_run_loop
    async def test_http_endpoints(self) -> None:
        resp = await self.client.get("/")
        self.assertEqual(resp.status, 200)
        html = await resp.text()
        self.assertIn("CaptureGomoku Studio", html)

        resp_m = await self.client.get("/api/models")
        self.assertEqual(resp_m.status, 200)
        data = await resp_m.json()
        self.assertEqual(len(data["models"]), 10)
        self.assertGreaterEqual(len(data["presets"]), 12)  # human + heuristic + 10 models

        resp_r = await self.client.get("/api/replays")
        self.assertEqual(resp_r.status, 200)
        rdata = await resp_r.json()
        self.assertIn("replays", rdata)

    @unittest_run_loop
    async def test_websocket_ponder_and_ai_move(self) -> None:
        ws = await self.client.ws_connect("/ws")
        st = CaptureGomokuState(7, 15, 15)
        await ws.send_json({
            "type": "ponder_start",
            "model_id": "lv10",
            "state": state_to_dict(st),
            "max_visits": 25,
            "score_utility_weight": 0.15,
        })
        got_update = False
        for _ in range(8):
            msg = await ws.receive_json(timeout=15.0)
            if msg.get("type") == "ponder_update":
                got_update = True
                if msg.get("visits", 0) >= 5:
                    break
        self.assertTrue(got_update)

        await ws.send_json({
            "type": "ai_move",
            "req_id": 99,
            "model_id": "lv02",
            "state": state_to_dict(st),
            "num_sims": 8,
            "temperature": 0.0,
            "score_utility_weight": 0.15,
        })
        got_ai = None
        for _ in range(10):
            msg = await ws.receive_json(timeout=15.0)
            if msg.get("type") == "ai_move_result" and msg.get("req_id") == 99:
                got_ai = msg["result"]
                break
        self.assertIsNotNone(got_ai)
        self.assertIn(got_ai["action"], st.legal_actions())
        await ws.close()


if __name__ == "__main__":
    unittest.main()
