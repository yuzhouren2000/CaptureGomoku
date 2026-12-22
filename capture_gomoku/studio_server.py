"""Local LizzieYzy-style CaptureGomoku Analysis & Play Studio server (aiohttp + WebSocket)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from aiohttp import WSMsgType, web

from .analyzer import LiveMCTSEngine, ModelRegistry, _states_equal, state_from_dict

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
UI_DIR = Path(__file__).resolve().parent / "studio_ui"
REPLAYS_PATH = ROOT_DIR / "docs" / "data" / "games.json"


class StudioApp:
    def __init__(self, models_dir: Path = MODELS_DIR, cache_size: int = 4) -> None:
        self.registry = ModelRegistry(models_dir, cache_size=cache_size)
        self.engine = LiveMCTSEngine(self.registry, batch_size=8)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self._load_replays()

    def _load_replays(self) -> None:
        self.replays: List[Dict[str, Any]] = []
        if REPLAYS_PATH.exists():
            try:
                raw = json.loads(REPLAYS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self.replays = raw
            except Exception:
                self.replays = []

    def list_models(self) -> Dict[str, Any]:
        return {
            "models": self.registry.manifest,
            "presets": [
                {"id": "human", "name": "人类 (Human)"},
                {"id": "heuristic", "name": "启发式规则 (Heuristic)"},
                *[
                    {"id": m["id"], "name": m["name"], "level": m["level"], "elo": m["elo"]}
                    for m in self.registry.manifest
                ],
            ],
        }

    def list_replays(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for i, g in enumerate(self.replays):
            n = g.get("n", 15)
            rb = g.get("rb", 40)
            rw = g.get("rw", 40)
            winner = g.get("winner", 0)
            w_lbl = "黑胜" if winner == 1 else ("白胜" if winner == -1 else "和局")
            moves = g.get("moves", [])
            out.append(
                {
                    "index": i,
                    "label": f"#{i + 1} · {n}×{n} · {rb}v{rw} · {w_lbl} · {len(moves)}手",
                    "n": n,
                    "rb": rb,
                    "rw": rw,
                    "winner": winner,
                    "moves": moves,
                    "analysis": g.get("analysis"),
                }
            )
        return out

    def create_app(self) -> web.Application:
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app[STUDIO_KEY] = self
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/api/models", self._handle_models)
        app.router.add_get("/api/replays", self._handle_replays)
        app.router.add_get("/ws", self._handle_ws)
        app.router.add_static("/static", UI_DIR)
        return app

    async def _handle_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(UI_DIR / "index.html")

    async def _handle_models(self, request: web.Request) -> web.Response:
        return web.json_response(self.list_models())

    async def _handle_replays(self, request: web.Request) -> web.Response:
        return web.json_response({"replays": self.list_replays()})

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        studio: StudioApp = request.app[STUDIO_KEY]
        loop = asyncio.get_running_loop()

        ponder_task: Optional[asyncio.Task] = None
        ponder_active = False
        ponder_token = 0
        ponder_id: Any = None
        ponder_max_visits = 3000
        ponder_model = "lv10"
        ponder_suw = 0.15
        cancel_event: Optional[threading.Event] = None
        last_send_ts = 0.0
        pending_lock = asyncio.Lock()

        async def safe_send(payload: Dict[str, Any]) -> None:
            if ws.closed:
                return
            try:
                await ws.send_str(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

        async def stop_ponder() -> None:
            nonlocal ponder_task, ponder_active, ponder_token
            ponder_active = False
            ponder_token += 1
            if ponder_task is not None and not ponder_task.done():
                ponder_task.cancel()
                try:
                    await ponder_task
                except asyncio.CancelledError:
                    pass
            ponder_task = None

        async def ponder_loop(my_token: int, my_ponder_id: Any) -> None:
            nonlocal last_send_ts
            try:
                while ponder_active and my_token == ponder_token and not ws.closed:
                    if studio.engine.root is None or studio.engine.root.state is None or studio.engine.root.state.done:
                        break
                    visits = studio.engine.root.visits
                    if visits >= ponder_max_visits:
                        snap = studio.engine.snapshot(top_k=15)
                        snap["type"] = "ponder_update"
                        snap["ponder_id"] = my_ponder_id
                        snap["max_visits"] = ponder_max_visits
                        await safe_send(snap)
                        break
                    await loop.run_in_executor(studio.pool, studio.engine.step_batch, 8)
                    if not ponder_active or my_token != ponder_token:
                        break
                    now = time.perf_counter()
                    if studio.engine.root.visits <= 2 or (now - last_send_ts) >= 0.20:
                        last_send_ts = now
                        snap = studio.engine.snapshot(top_k=15)
                        snap["type"] = "ponder_update"
                        snap["ponder_id"] = my_ponder_id
                        snap["max_visits"] = ponder_max_visits
                        await safe_send(snap)
                # Final snapshot only if not superseded/stopped
                if ponder_active and my_token == ponder_token and studio.engine.root is not None and studio.engine.root.state is not None:
                    snap = studio.engine.snapshot(top_k=15)
                    snap["type"] = "ponder_update"
                    snap["ponder_id"] = my_ponder_id
                    snap["max_visits"] = ponder_max_visits
                    await safe_send(snap)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                await safe_send({"type": "error", "message": f"ponder error: {exc}"})

        async def start_ponder(model_id: str, state_dict: Dict[str, Any], max_visits: int, suw: float, my_ponder_id: Any) -> None:
            nonlocal ponder_task, ponder_active, ponder_token, ponder_id, ponder_max_visits, ponder_model, ponder_suw
            await stop_ponder()
            my_token = ponder_token
            ponder_id = my_ponder_id
            ponder_max_visits = max(1, int(max_visits))
            ponder_model = str(model_id)
            ponder_suw = float(suw)
            st = state_from_dict(state_dict)
            await loop.run_in_executor(studio.pool, studio.engine.set_position, st, ponder_model, ponder_suw)
            if my_token != ponder_token:
                return
            # Push immediate initial snapshot (raw NN + root diagnostics)
            init_snap = studio.engine.snapshot(top_k=15)
            init_snap["type"] = "ponder_update"
            init_snap["ponder_id"] = my_ponder_id
            init_snap["max_visits"] = ponder_max_visits
            await safe_send(init_snap)
            if not st.done and ponder_max_visits > 1 and my_token == ponder_token:
                ponder_active = True
                ponder_task = asyncio.create_task(ponder_loop(my_token, my_ponder_id))

        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except Exception:
                    continue
                mtype = data.get("type")

                if mtype == "ponder_start":
                    try:
                        await start_ponder(
                            data.get("model_id", "lv10"),
                            data["state"],
                            int(data.get("max_visits", 3000)),
                            float(data.get("score_utility_weight", 0.15)),
                            data.get("ponder_id"),
                        )
                    except Exception as exc:
                        await safe_send({"type": "error", "message": f"ponder_start error: {exc}"})

                elif mtype == "ponder_stop":
                    await stop_ponder()

                elif mtype == "ai_move":
                    req_id = data.get("req_id")
                    try:
                        model_id = str(data.get("model_id", "lv10"))
                        num_sims = max(1, int(data.get("num_sims", 128)))
                        temp = float(data.get("temperature", 0.0))
                        suw = float(data.get("score_utility_weight", 0.15))
                        seed = int(data.get("seed", 42))
                        st = state_from_dict(data["state"])

                        # Stop ponder loop to prevent racing engine.root; set_position still reuses tree if model & state match
                        reusable = (
                            studio.engine.model_id == model_id
                            and studio.engine.root is not None
                            and studio.engine.root.state is not None
                            and _states_equal(studio.engine.root.state, st)
                            and studio.engine.root.visits >= max(1, num_sims - 8)
                        )
                        await stop_ponder()
                        async with pending_lock:
                            res = await loop.run_in_executor(
                                studio.pool,
                                lambda: studio.engine.choose_move(
                                    st,
                                    model_id,
                                    num_sims=num_sims,
                                    temperature=temp,
                                    score_utility_weight=suw,
                                    seed=seed,
                                ),
                            )
                        res["reused_tree"] = bool(reusable)
                        await safe_send({"type": "ai_move_result", "req_id": req_id, "result": res})
                    except Exception as exc:
                        await safe_send({"type": "ai_move_result", "req_id": req_id, "result": {"error": str(exc)}})

                elif mtype == "compare_models":
                    req_id = data.get("req_id")
                    try:
                        sims_per_model = max(1, int(data.get("sims_per_model", 24)))
                        st = state_from_dict(data["state"])
                        await stop_ponder()
                        if cancel_event is not None:
                            cancel_event.set()
                        cancel_event = threading.Event()
                        ev = cancel_event

                        def _prog(done_i: int, total_i: int, row: Dict[str, Any]) -> None:
                            asyncio.run_coroutine_threadsafe(
                                safe_send({"type": "compare_progress", "req_id": req_id, "done": done_i, "total": total_i, "row": row}),
                                loop,
                            )

                        async with pending_lock:
                            rows = await loop.run_in_executor(
                                studio.pool,
                                lambda: studio.engine.compare_all_models(st, sims_per_model=sims_per_model, progress_cb=_prog, cancel_flag=ev),
                            )
                        await safe_send({"type": "compare_done", "req_id": req_id, "rows": rows, "cancelled": ev.is_set()})
                    except Exception as exc:
                        await safe_send({"type": "error", "message": f"compare_models error: {exc}"})
                        await safe_send({"type": "compare_done", "req_id": req_id, "rows": [], "cancelled": True})

                elif mtype == "analyze_game":
                    req_id = data.get("req_id")
                    try:
                        model_id = str(data.get("model_id", "lv10"))
                        n = max(5, min(19, int(data.get("n", 15))))
                        rb = max(1, min(225, int(data.get("rb", 40))))
                        rw = max(1, min(225, int(data.get("rw", 40))))
                        moves = [int(x) for x in data.get("moves", [])]
                        sims_per_move = max(1, int(data.get("sims_per_move", 64)))
                        await stop_ponder()
                        if cancel_event is not None:
                            cancel_event.set()
                        cancel_event = threading.Event()
                        ev = cancel_event

                        def _gprog(done_i: int, total_i: int, entry: Dict[str, Any]) -> None:
                            asyncio.run_coroutine_threadsafe(
                                safe_send({"type": "analyze_game_progress", "req_id": req_id, "done": done_i, "total": total_i, "entry": entry}),
                                loop,
                            )

                        async with pending_lock:
                            plies = await loop.run_in_executor(
                                studio.pool,
                                lambda: studio.engine.analyze_full_game(
                                    model_id, n, rb, rw, moves, sims_per_move=sims_per_move, progress_cb=_gprog, cancel_flag=ev
                                ),
                            )
                        await safe_send({"type": "analyze_game_done", "req_id": req_id, "plies": plies, "cancelled": ev.is_set()})
                    except Exception as exc:
                        await safe_send({"type": "error", "message": f"analyze_game error: {exc}"})
                        await safe_send({"type": "analyze_game_done", "req_id": req_id, "plies": [], "cancelled": True})

                elif mtype == "cancel_job":
                    if cancel_event is not None:
                        cancel_event.set()

                elif mtype == "ping":
                    await safe_send({"type": "pong", "ts": time.time()})
        finally:
            await stop_ponder()
        return ws


STUDIO_KEY = web.AppKey("studio", StudioApp)


def create_app(models_dir: Path = MODELS_DIR, cache_size: int = 4) -> web.Application:
    studio = StudioApp(models_dir=models_dir, cache_size=cache_size)
    return studio.create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="CaptureGomoku Analysis & Play Studio Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--models-dir", type=str, default=str(MODELS_DIR))
    parser.add_argument("--cache-size", type=int, default=4)
    args = parser.parse_args()
    app = create_app(Path(args.models_dir), cache_size=args.cache_size)
    print(f"CaptureGomoku Studio starting on http://{args.host}:{args.port}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
