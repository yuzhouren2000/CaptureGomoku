"""Live MCTS analysis engine, model registry, and state serialization for CaptureGomoku Studio."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .game_py import (
    AXES,
    BLACK,
    EMPTY,
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    NUM_SPATIAL_CHANNELS,
    PHASE_CHOOSE_LINE,
    PHASE_PLACE,
    PHASE_REMOVE,
    TERM_BOARD_FULL,
    TERM_MAX_PLIES,
    TERM_NONE,
    TERM_RESERVE_EXHAUSTED,
    TERM_WIPED_OUT,
    WHITE,
    CaptureGomokuState,
    HeuristicPlayer,
)
from .model import CaptureGomokuNet

COLS = "ABCDEFGHIJKLMNOPQRS"


def coord_label(r: int, c: int) -> str:
    return f"{COLS[c]}{r + 1}"


def line_coords_for(action: int, n: int, phase: int, last_place_idx: int) -> Optional[List[Tuple[int, int]]]:
    if phase != PHASE_CHOOSE_LINE:
        return None
    nn = n * n
    line_idx = action - nn
    if not (0 <= line_idx < NUM_LINE_ACTIONS) or last_place_idx < 0:
        return None
    axis = line_idx // 5
    offset = line_idx % 5
    dr, dc = AXES[axis]
    r0, c0 = divmod(last_place_idx, n)
    coords: List[Tuple[int, int]] = []
    for k in range(5):
        rr = r0 + (k - offset) * dr
        cc = c0 + (k - offset) * dc
        coords.append((rr, cc))
    return coords


def action_label(action: int, n: int, phase: int, last_place_idx: int) -> str:
    nn = n * n
    if phase == PHASE_CHOOSE_LINE and action >= nn:
        coords = line_coords_for(action, n, phase, last_place_idx)
        if coords:
            a = coord_label(*coords[0])
            b = coord_label(*coords[-1])
            return f"选线 {a}-{b}"
        return f"选线#{action - nn}"
    r, c = divmod(action, n)
    base = coord_label(r, c)
    if phase == PHASE_REMOVE:
        return f"移除 {base}"
    return base


def state_to_dict(st: CaptureGomokuState) -> Dict[str, Any]:
    return {
        "n": int(st.n),
        "init_rb": int(st.init_reserve_black),
        "init_rw": int(st.init_reserve_white),
        "board": list(st.board),
        "to_play": int(st.to_play),
        "phase": int(st.phase),
        "reserve_black": int(st.reserve_black),
        "reserve_white": int(st.reserve_white),
        "on_board_black": int(st.on_board_black),
        "on_board_white": int(st.on_board_white),
        "empty_count": int(st.empty_count),
        "last_place_idx": int(st.last_place_idx),
        "candidate_lines_mask": int(st.candidate_lines_mask),
        "is_bonus_move": bool(st.is_bonus_move),
        "chain_length": int(st.chain_length),
        "total_captures": int(st.total_captures),
        "max_chain": int(st.max_chain),
        "ply": int(st.ply),
        "done": bool(st.done),
        "winner": int(st.winner),
        "term_reason": int(st.term_reason),
    }


def state_from_dict(d: Dict[str, Any]) -> CaptureGomokuState:
    n = max(5, min(19, int(d["n"])))
    rb = max(1, min(225, int(d.get("init_rb", 40))))
    rw = max(1, min(225, int(d.get("init_rw", rb))))
    st = CaptureGomokuState(n, rb, rw)
    board = [int(x) for x in d["board"]]
    if len(board) != n * n:
        raise ValueError(f"Expected board length {n * n}, got {len(board)}")
    st.board = board
    st.to_play = int(d.get("to_play", BLACK))
    st.phase = int(d.get("phase", PHASE_PLACE))
    st.reserve_black = int(d.get("reserve_black", st.init_reserve_black))
    st.reserve_white = int(d.get("reserve_white", st.init_reserve_white))
    st.on_board_black = int(d["on_board_black"]) if "on_board_black" in d and d["on_board_black"] is not None else st.board.count(BLACK)
    st.on_board_white = int(d["on_board_white"]) if "on_board_white" in d and d["on_board_white"] is not None else st.board.count(WHITE)
    st.empty_count = int(d["empty_count"]) if "empty_count" in d and d["empty_count"] is not None else st.board.count(EMPTY)
    st.last_place_idx = int(d.get("last_place_idx", -1))
    st.candidate_lines_mask = int(d.get("candidate_lines_mask", 0))
    st.is_bonus_move = bool(d.get("is_bonus_move", False))
    st.chain_length = int(d.get("chain_length", 0))
    st.total_captures = int(d.get("total_captures", 0))
    st.max_chain = int(d.get("max_chain", 0))
    st.ply = int(d.get("ply", 0))
    st.done = bool(d.get("done", False))
    st.winner = int(d.get("winner", EMPTY))
    st.term_reason = int(d.get("term_reason", TERM_NONE))
    return st


def _states_equal(a: CaptureGomokuState, b: CaptureGomokuState) -> bool:
    return (
        a.n == b.n
        and a.init_reserve_black == b.init_reserve_black
        and a.init_reserve_white == b.init_reserve_white
        and a.board == b.board
        and a.to_play == b.to_play
        and a.phase == b.phase
        and a.reserve_black == b.reserve_black
        and a.reserve_white == b.reserve_white
        and a.last_place_idx == b.last_place_idx
        and a.candidate_lines_mask == b.candidate_lines_mask
        and a.is_bonus_move == b.is_bonus_move
        and a.chain_length == b.chain_length
        and a.done == b.done
        and a.winner == b.winner
    )


class ModelRegistry:
    """Thread-safe LRU loader for the 10-model ladder in models/manifest.json."""

    def __init__(self, models_dir: Path, cache_size: int = 4) -> None:
        self.models_dir = Path(models_dir)
        self.cache_size = max(1, int(cache_size))
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, Tuple[CaptureGomokuNet, Dict[str, Any]]]" = OrderedDict()
        manifest_path = self.models_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing models manifest: {manifest_path}")
        self.manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.by_id: Dict[str, Dict[str, Any]] = {m["id"]: m for m in self.manifest}

    def get_model(self, model_id: str) -> Tuple[CaptureGomokuNet, Dict[str, Any]]:
        with self._lock:
            if model_id in self._cache:
                self._cache.move_to_end(model_id)
                return self._cache[model_id]
        meta = self.by_id.get(model_id)
        if meta is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        path = self.models_dir / meta["file"]
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema_model", ckpt.get("model")) if isinstance(ckpt, dict) else ckpt
        net = CaptureGomokuNet("main")
        net.load_state_dict(sd, strict=False)
        net.eval()
        has_own = "spatial_aux_head.0.weight" in sd
        has_opp = "opp_place_head.0.weight" in sd
        meta_full = dict(meta)
        meta_full["has_ownership"] = bool(meta.get("has_ownership", has_own))
        meta_full["has_opp_policy"] = bool(meta.get("has_opp_policy", has_opp))
        with self._lock:
            self._cache[model_id] = (net, meta_full)
            self._cache.move_to_end(model_id)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return net, meta_full

    @torch.inference_mode()
    def eval_batch_full(
        self,
        model_id: str,
        spatial: np.ndarray,
        global_feats: np.ndarray,
        phases: np.ndarray,
        last_place_idx: np.ndarray,
        score_utility_weight: float = 0.15,
    ) -> Dict[str, np.ndarray]:
        """Single-pass batched evaluation returning MCTS logits/values plus full raw diagnostics."""
        net, meta = self.get_model(model_id)
        b, _, h, w = spatial.shape
        hw = h * w
        sp_t = torch.from_numpy(np.ascontiguousarray(spatial, dtype=np.float32))
        gf_t = torch.from_numpy(np.ascontiguousarray(global_feats, dtype=np.float32))
        lp_t = torch.from_numpy(np.ascontiguousarray(last_place_idx, dtype=np.int64))

        out = net.forward(sp_t, gf_t, board_mask=None, last_place_idx=lp_t, include_train_aux=True)

        ph_t = torch.from_numpy(np.ascontiguousarray(phases, dtype=np.int64))
        policy = torch.full((b, hw + NUM_LINE_ACTIONS), -1e4, dtype=torch.float32)
        is_place = (ph_t == PHASE_PLACE).unsqueeze(-1)
        is_remove = (ph_t == PHASE_REMOVE).unsqueeze(-1)
        is_line = (ph_t == PHASE_CHOOSE_LINE).unsqueeze(-1)
        policy[:, :hw] = torch.where(is_place, out["place_logits"].float(), torch.where(is_remove, out["remove_logits"].float(), policy[:, :hw]))
        policy[:, hw:] = torch.where(is_line, out["line_logits"].float(), policy[:, hw:])

        win_prob_cur = torch.sigmoid(out["value_logit"].float())
        win_val = 2.0 * win_prob_cur - 1.0
        aux_pred = out["aux_pred"].float()
        pred_diff_cur = aux_pred[:, 0] * 20.0
        pred_rem_cur = torch.expm1(aux_pred[:, 1].clamp(min=0.0, max=1.5) * 5.0).clamp(min=0.0)
        if score_utility_weight > 0.0:
            score_util = torch.tanh(pred_diff_cur / 20.0 / 0.75)
            values = ((1.0 - score_utility_weight) * win_val + score_utility_weight * score_util).clamp(-1.0, 1.0)
        else:
            values = win_val

        res: Dict[str, np.ndarray] = {
            "policy": policy.numpy().astype(np.float32, copy=False),
            "values": values.numpy().astype(np.float32, copy=False),
            "win_prob_cur": win_prob_cur.numpy().astype(np.float32, copy=False),
            "pred_diff_cur": pred_diff_cur.numpy().astype(np.float32, copy=False),
            "pred_rem_cur": pred_rem_cur.numpy().astype(np.float32, copy=False),
        }
        if meta.get("has_ownership", False) and "spatial_aux" in out:
            res["ownership_cur"] = torch.tanh(out["spatial_aux"].float()).numpy().astype(np.float32, copy=False)
        if meta.get("has_opp_policy", False) and "opp_place_logits" in out:
            res["opp_logits"] = out["opp_place_logits"].float().numpy().astype(np.float32, copy=False)
        return res


class _Node:
    __slots__ = (
        "parent",
        "action",
        "to_play",
        "prior",
        "visits",
        "value_sum",
        "vloss",
        "expanded",
        "is_terminal",
        "terminal_val",
        "children",
        "state",
        "raw_win_cur",
        "eval_val_cur",
        "pred_diff_cur",
        "pred_rem",
        "raw_policy",
        "ownership_cur",
        "opp_probs",
        "action_cache",
        "legal_cache",
    )

    def __init__(
        self,
        parent: Optional["_Node"],
        action: int,
        to_play: int,
        prior: float,
        state: Optional[CaptureGomokuState] = None,
    ) -> None:
        self.parent = parent
        self.action = action
        self.to_play = to_play
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.vloss = 0
        self.expanded = False
        self.is_terminal = False
        self.terminal_val = 0.0
        self.children: List[_Node] = []
        self.state = state
        self.raw_win_cur: float = 0.5
        self.eval_val_cur: float = 0.0
        self.pred_diff_cur: float = 0.0
        self.pred_rem: float = 0.0
        self.raw_policy: Optional[np.ndarray] = None
        self.ownership_cur: Optional[np.ndarray] = None
        self.opp_probs: Optional[np.ndarray] = None
        self.action_cache: Optional[np.ndarray] = None
        self.legal_cache: Optional[List[int]] = None

    def ensure_state(self) -> CaptureGomokuState:
        if self.state is not None:
            return self.state
        assert self.parent is not None
        st = self.parent.ensure_state().clone()
        st.step(self.action)
        self.state = st
        self.to_play = st.to_play
        self.is_terminal = st.done
        if st.done:
            self.terminal_val = 0.0 if st.winner == EMPTY else (1.0 if st.winner == st.to_play else -1.0)
        return st


class LiveMCTSEngine:
    """Fast batched PUCT MCTS engine with tree reuse, PV extraction, and full diagnostics."""

    def __init__(self, registry: ModelRegistry, batch_size: int = 8) -> None:
        self.registry = registry
        self.batch_size = max(1, int(batch_size))
        self.model_id: Optional[str] = None
        self.score_utility_weight: float = 0.15
        self.root: Optional[_Node] = None
        self._model_eval_fn: Optional[Callable[..., Dict[str, np.ndarray]]] = None
        self._eval_count = 0
        self._eval_start_time = time.perf_counter()

    def _eval_fn(self) -> Callable[..., Dict[str, np.ndarray]]:
        if self._model_eval_fn is None:
            mid = self.model_id
            assert mid is not None
            reg = self.registry
            suw = self.score_utility_weight

            def _run(sp: np.ndarray, gf: np.ndarray, ph: np.ndarray, lp: np.ndarray) -> Dict[str, np.ndarray]:
                return reg.eval_batch_full(mid, sp, gf, ph, lp, score_utility_weight=suw)

            self._model_eval_fn = _run
        return self._model_eval_fn

    def _evaluate_nodes(self, nodes: List[_Node]) -> None:
        if not nodes:
            return
        eval_fn = self._eval_fn()
        sp_list: List[np.ndarray] = []
        gf_list: List[np.ndarray] = []
        ph_list: List[int] = []
        lp_list: List[int] = []
        states: List[CaptureGomokuState] = []
        for nd in nodes:
            st = nd.ensure_state()
            if st.done:
                nd.expanded = True
                nd.is_terminal = True
                nd.terminal_val = 0.0 if st.winner == EMPTY else (1.0 if st.winner == st.to_play else -1.0)
                continue
            sp, gf = st.encode_features()
            sp_list.append(sp)
            gf_list.append(gf)
            ph_list.append(int(st.phase))
            lp_list.append(int(st.last_place_idx))
            states.append(st)
        if not sp_list:
            return
        res = eval_fn(
            np.stack(sp_list, axis=0),
            np.stack(gf_list, axis=0),
            np.array(ph_list, dtype=np.int64),
            np.array(lp_list, dtype=np.int64),
        )
        self._eval_count += len(sp_list)
        policies = res["policy"]
        values = res["values"]
        win_probs = res["win_prob_cur"]
        pred_diffs = res["pred_diff_cur"]
        pred_rems = res["pred_rem_cur"]
        ownerships = res.get("ownership_cur")
        opp_logits = res.get("opp_logits")

        eval_idx = 0
        for nd in nodes:
            if nd.is_terminal:
                continue
            st = nd.state
            assert st is not None
            logits = policies[eval_idx]
            val = float(values[eval_idx])
            nd.raw_win_cur = float(win_probs[eval_idx])
            nd.eval_val_cur = val
            nd.pred_diff_cur = float(pred_diffs[eval_idx])
            nd.pred_rem = float(pred_rems[eval_idx])
            nd.raw_policy = logits.copy()
            if ownerships is not None:
                nd.ownership_cur = ownerships[eval_idx].copy()
            else:
                nd.ownership_cur = None
            if opp_logits is not None:
                n = st.n
                nn = n * n
                ol = opp_logits[eval_idx]
                emp = np.array([1.0 if st.board[i] == EMPTY else 0.0 for i in range(nn)], dtype=np.float32)
                masked = np.where(emp > 0.5, ol[:nn], -1e9)
                mx = float(np.max(masked))
                ex = np.where(emp > 0.5, np.exp(masked - mx), 0.0)
                s = float(np.sum(ex))
                nd.opp_probs = (ex / s if s > 0 else np.zeros_like(ex)).astype(np.float32)
            else:
                nd.opp_probs = None

            legal = st.legal_actions()
            nd.legal_cache = legal
            if legal:
                leg_logits = logits[legal]
                leg_logits = leg_logits - np.max(leg_logits)
                probs = np.exp(leg_logits)
                ps = float(np.sum(probs))
                probs = probs / ps if ps > 0 else np.full(len(legal), 1.0 / len(legal), dtype=np.float32)
                nd.children = [_Node(nd, a, st.to_play, float(p)) for a, p in zip(legal, probs)]
            nd.expanded = True
            eval_idx += 1

    def set_position(
        self,
        state: CaptureGomokuState,
        model_id: str,
        score_utility_weight: float = 0.15,
    ) -> None:
        if (
            self.model_id == model_id
            and abs(self.score_utility_weight - score_utility_weight) < 1e-6
            and self.root is not None
            and self.root.state is not None
        ):
            if _states_equal(self.root.state, state):
                return
            # Only reuse an expanded, visited child whose state is already materialized and matches
            old_to_play = self.root.to_play
            for ch in self.root.children:
                if (
                    ch.expanded
                    and ch.visits > 0
                    and ch.state is not None
                    and _states_equal(ch.state, state)
                ):
                    ch.parent = None
                    ch.prior = 1.0
                    ch.to_play = ch.state.to_play
                    ch.is_terminal = ch.state.done
                    if ch.state.done:
                        ch.terminal_val = 0.0 if ch.state.winner == EMPTY else (1.0 if ch.state.winner == ch.state.to_play else -1.0)
                    if old_to_play != ch.to_play:
                        ch.value_sum = -ch.value_sum
                    # Clear any residual virtual loss in reused subtree
                    stack = [ch]
                    while stack:
                        nd_clr = stack.pop()
                        nd_clr.vloss = 0
                        stack.extend(nd_clr.children)
                    self.root = ch
                    return
        self.model_id = model_id
        self.score_utility_weight = float(score_utility_weight)
        self._model_eval_fn = None
        self._eval_count = 0
        self._eval_start_time = time.perf_counter()
        root = _Node(None, -1, state.to_play, 1.0, state.clone())
        self.root = root
        if not state.done:
            try:
                self._evaluate_nodes([root])
            except Exception:
                self.model_id = None
                self.root = None
                raise

    def _select_leaf(self, c_puct: float = 1.5, fpu_reduction: float = 0.25) -> List[_Node]:
        assert self.root is not None
        cur = self.root
        path = [cur]
        while cur.expanded and not cur.is_terminal and cur.children:
            parent_q = 0.0
            if cur.visits > 0:
                parent_q = cur.value_sum / cur.visits
                if cur.parent is not None and cur.to_play != cur.parent.to_play:
                    parent_q = -parent_q
            visited_mass = 0.0
            for ch in cur.children:
                if ch.visits + ch.vloss > 0:
                    visited_mass += ch.prior
            fpu_val = max(-1.0, parent_q - fpu_reduction * math.sqrt(max(0.0, visited_mass)))
            eff_c = c_puct * (1.0 + 0.35 * math.log((float(cur.visits) + 196.0 + 1.0) / 196.0))
            sqrt_n = math.sqrt(max(1, cur.visits + sum(ch.vloss for ch in cur.children)))
            best_ch = cur.children[0]
            best_score = -1e18
            for ch in cur.children:
                vc = ch.visits + ch.vloss
                if vc == 0:
                    q = fpu_val
                else:
                    q = (ch.value_sum - float(ch.vloss)) / float(vc)
                u = eff_c * ch.prior * sqrt_n / (1.0 + float(vc))
                score = q + u
                if score > best_score:
                    best_score = score
                    best_ch = ch
            best_ch.vloss += 1
            cur = best_ch
            path.append(cur)
        return path

    def step_batch(self, batch_size: Optional[int] = None, c_puct: float = 1.5, fpu_reduction: float = 0.25) -> int:
        if self.root is None or self.root.state is None or self.root.state.done:
            return 0
        bs = int(batch_size or self.batch_size)
        paths: List[List[_Node]] = []
        leaves: List[_Node] = []
        seen_ids = set()
        for _ in range(bs):
            path = self._select_leaf(c_puct=c_puct, fpu_reduction=fpu_reduction)
            leaf = path[-1]
            if id(leaf) in seen_ids and not leaf.expanded:
                for nd in path[1:]:
                    if nd.vloss > 0:
                        nd.vloss -= 1
                break
            paths.append(path)
            if id(leaf) not in seen_ids:
                seen_ids.add(id(leaf))
                leaves.append(leaf)

        unexpanded = [nd for nd in leaves if not nd.expanded]
        if unexpanded:
            self._evaluate_nodes(unexpanded)

        for path in paths:
            leaf = path[-1]
            leaf_val = leaf.terminal_val if leaf.is_terminal else leaf.eval_val_cur
            # Clear virtual loss along path and backup same-player-aware values
            v_node = leaf_val
            for i in range(len(path) - 1, 0, -1):
                nid = path[i]
                pid = path[i - 1]
                if nid.vloss > 0:
                    nid.vloss -= 1
                v_for_parent = v_node if nid.to_play == pid.to_play else -v_node
                nid.visits += 1
                nid.value_sum += v_for_parent
                v_node = v_for_parent
            path[0].visits += 1
            path[0].value_sum += v_node
        return len(leaves)

    def _extract_pv(self, node: _Node, max_len: int = 10) -> Tuple[List[int], List[str]]:
        pv: List[int] = []
        pv_labels: List[str] = []
        cur = node
        st = cur.state.clone() if cur.state is not None else None
        if st is None:
            return pv, pv_labels
        for _ in range(max_len):
            if not cur.children:
                break
            best_ch = max(cur.children, key=lambda c: (c.visits, c.prior))
            pv.append(best_ch.action)
            pv_labels.append(action_label(best_ch.action, st.n, st.phase, st.last_place_idx))
            if st.done:
                break
            st.step(best_ch.action)
            if best_ch.state is None and not st.done:
                # Keep simulating label coordinates even if child isn't expanded yet
                pass
            cur = best_ch
        return pv, pv_labels

    def snapshot(self, top_k: int = 15, pv_max_len: int = 10, include_heatmaps: bool = True) -> Dict[str, Any]:
        assert self.root is not None and self.root.state is not None
        root = self.root
        st = root.state
        n = st.n
        nn = n * n
        elapsed = max(1e-6, time.perf_counter() - self._eval_start_time)
        evals_per_sec = round(self._eval_count / elapsed, 1) if self._eval_count > 0 else 0.0

        # Convert raw root diagnostics to Black's perspective
        if st.done:
            term_wb = 1.0 if st.winner == BLACK else (0.0 if st.winner == WHITE else 0.5)
            root_win_black = term_wb
            root_val_black = 2.0 * term_wb - 1.0
            root_diff_black = float(st.reserve_black - st.reserve_white)
            root_q_cur = 0.0 if st.winner == EMPTY else (1.0 if st.winner == st.to_play else -1.0)
        else:
            root_win_black = root.raw_win_cur if st.to_play == BLACK else 1.0 - root.raw_win_cur
            root_diff_black = root.pred_diff_cur * float(st.to_play)
            root_val = root.value_sum / root.visits if root.visits > 0 else (2.0 * root.raw_win_cur - 1.0)
            root_val_black = root_val if st.to_play == BLACK else -root_val
            root_q_cur = root_val  # node value_sum is in node.to_play perspective

        # Root value in current-player perspective (for move winrate_loss calculation)
        root_visits = root.visits

        # Root priors from raw policy
        raw_policy_grid: Optional[List[List[float]]] = None
        raw_line_policy: Optional[List[float]] = None
        if root.raw_policy is not None:
            rp = root.raw_policy
            if st.phase == PHASE_CHOOSE_LINE and nn < len(rp):
                raw_line_policy = [round(float(x), 4) for x in rp[nn : nn + NUM_LINE_ACTIONS]]
            else:
                sub = rp[:nn] if len(rp) >= nn else np.full(nn, -1e4, dtype=np.float32)
                sub = sub.reshape(n, n)
                mx = float(np.max(sub))
                ex = np.exp(sub - mx)
                s = float(np.sum(ex))
                prob_grid = (ex / s) if s > 0 else np.zeros_like(sub)
                raw_policy_grid = [[round(float(prob_grid[r, c]), 4) for c in range(n)] for r in range(n)]

        ownership_grid: Optional[List[List[float]]] = None
        if include_heatmaps and root.ownership_cur is not None:
            own_b = root.ownership_cur * float(st.to_play)
            ownership_grid = [[round(float(own_b[r, c]), 3) for c in range(n)] for r in range(n)]

        opp_grid: Optional[List[List[float]]] = None
        if include_heatmaps and root.opp_probs is not None:
            og = root.opp_probs.reshape(n, n)
            opp_grid = [[round(float(og[r, c]), 4) for c in range(n)] for r in range(n)]

        # Only expose visited (visits > 0) candidates once search has started;
        # when root_visits == 0 (e.g. pure-policy num_sims=1), keep prior-ranked moves
        pool = [ch for ch in root.children if ch.visits > 0] if root_visits > 0 else root.children
        children = sorted(pool, key=lambda ch: (ch.visits, ch.prior), reverse=True)
        candidates: List[Dict[str, Any]] = []
        for ch in children[:top_k]:
            vc = ch.visits
            # ch.value_sum is accumulated in parent (st.to_play) perspective during backprop
            mover_val = (ch.value_sum / vc) if vc > 0 else (2.0 * root.raw_win_cur - 1.0)
            mover_winrate = 0.5 * (mover_val + 1.0)
            # Black perspective winrate: if st.to_play == BLACK, mover == Black; else mover == White
            winrate_black = mover_winrate if st.to_play == BLACK else (1.0 - mover_winrate)
            winrate_loss = max(0.0, root_q_cur - mover_val) * 0.5 if vc > 0 else 0.0
            prior = ch.prior
            # LCBlend: 0.5*prior + 0.5*visit_share
            visit_share = (vc / max(1, root_visits)) if vc > 0 else 0.0
            lcb = 0.5 * prior + 0.5 * visit_share
            pv, pv_labels = self._extract_pv(ch, max_len=pv_max_len)
            pred_diff_black = ch.pred_diff_cur * float(ch.to_play)
            coords = line_coords_for(ch.action, n, st.phase, st.last_place_idx) if st.phase == PHASE_CHOOSE_LINE else None
            r, c = divmod(ch.action, n) if ch.action < nn else (-1, -1)
            candidates.append(
                {
                    "action": int(ch.action),
                    "label": action_label(ch.action, n, st.phase, st.last_place_idx),
                    "r": r,
                    "c": c,
                    "line_coords": [[rr, cc] for rr, cc in coords] if coords else None,
                    "visits": int(vc),
                    "visit_share": round(float(visit_share), 4),
                    "winrate_cur": round(float(mover_winrate), 4),
                    "winrate_black": round(float(winrate_black), 4),
                    "winrate_loss": round(float(winrate_loss), 4),
                    "prior": round(float(prior), 4),
                    "lcb": round(float(lcb), 4),
                    "score_diff_black": round(float(pred_diff_black), 2),
                    "pv": [int(a) for a in pv],
                    "pv_labels": pv_labels,
                }
            )

        # Main PV from root
        main_pv, main_pv_labels = self._extract_pv(root, max_len=pv_max_len)
        if not main_pv and candidates:
            main_pv = candidates[0]["pv"]
            main_pv_labels = candidates[0]["pv_labels"]

        return {
            "model_id": self.model_id,
            "to_play": int(st.to_play),
            "n": int(n),
            "phase": int(st.phase),
            "done": bool(st.done),
            "visits": int(root.visits),
            "raw_win_black": round(float(root_win_black), 4),
            "mcts_win_black": round(float(0.5 * (root_val_black + 1.0)), 4),
            "pred_diff_black": round(float(root_diff_black), 2),
            "pred_rem": round(float(root.pred_rem), 1),
            "evals_per_sec": evals_per_sec,
            "candidates": candidates,
            "main_pv": [int(a) for a in main_pv],
            "main_pv_labels": main_pv_labels,
            "raw_policy": raw_policy_grid,
            "raw_line_policy": raw_line_policy,
            "ownership": ownership_grid,
            "opp_policy": opp_grid,
            "has_ownership": bool(ownership_grid is not None),
            "has_opp_policy": bool(opp_grid is not None),
        }

    def choose_move(
        self,
        state: CaptureGomokuState,
        model_id: str,
        num_sims: int = 128,
        temperature: float = 0.0,
        score_utility_weight: float = 0.15,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if state.done:
            return {"error": "Game is already finished"}
        if model_id == "heuristic":
            heur = HeuristicPlayer(seed=seed)
            act = heur.select_action(state)
            return {
                "action": int(act),
                "label": action_label(act, state.n, state.phase, state.last_place_idx),
                "winrate_black": 0.5,
                "score_diff_black": 0.0,
                "visits": 1,
                "top_candidates": [],
            }

        if model_id not in self.registry.by_id:
            raise KeyError(f"Unknown model_id: {model_id}")

        if num_sims <= 1:
            self.set_position(state, model_id, score_utility_weight=score_utility_weight)
            snap = self.snapshot(top_k=5)
            if snap["candidates"]:
                cand = snap["candidates"][0]
                act = cand["action"]
            else:
                act = state.legal_actions()[0]
            return {
                "action": int(act),
                "label": action_label(act, state.n, state.phase, state.last_place_idx),
                "winrate_black": snap["raw_win_black"],
                "score_diff_black": snap["pred_diff_black"],
                "visits": 1,
                "top_candidates": snap["candidates"],
            }

        self.set_position(state, model_id, score_utility_weight=score_utility_weight)
        while self.root is not None and not self.root.state.done and self.root.visits < int(num_sims):
            self.step_batch(batch_size=self.batch_size)
        snap = self.snapshot(top_k=10)
        if not snap["candidates"]:
            act = state.legal_actions()[0]
            return {
                "action": int(act),
                "label": action_label(act, state.n, state.phase, state.last_place_idx),
                "winrate_black": snap["raw_win_black"],
                "score_diff_black": snap["pred_diff_black"],
                "visits": snap["visits"],
                "top_candidates": [],
            }
        cands = snap["candidates"]
        if temperature > 1e-3 and len(cands) > 1 and not state.done:
            visits = np.array([c["visits"] for c in cands], dtype=np.float64)
            total = float(visits.sum())
            if total > 0:
                probs = visits / total
                rng = np.random.default_rng(seed)
                pick = int(rng.choice(len(cands), p=probs))
                chosen = cands[pick]
            else:
                chosen = cands[0]
        else:
            chosen = cands[0]
        return {
            "action": int(chosen["action"]),
            "label": chosen["label"],
            "winrate_black": snap["mcts_win_black"],
            "score_diff_black": snap["pred_diff_black"],
            "visits": snap["visits"],
            "top_candidates": cands[:5],
        }

    def compare_all_models(
        self,
        state: CaptureGomokuState,
        sims_per_model: int = 24,
        progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
        cancel_flag: Optional[threading.Event] = None,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        models = self.registry.manifest
        total = len(models)
        for idx, meta in enumerate(models):
            if cancel_flag is not None and cancel_flag.is_set():
                break
            mid = meta["id"]
            if state.done:
                raw_wb = 1.0 if state.winner == BLACK else (0.0 if state.winner == WHITE else 0.5)
                rows.append(
                    {
                        "id": mid,
                        "level": meta["level"],
                        "name": meta["name"],
                        "short_name": meta["short_name"],
                        "elo": meta["elo"],
                        "run": meta["run"],
                        "iter": meta["iter"],
                        "raw_win_black": raw_wb,
                        "mcts_win_black": raw_wb,
                        "pred_diff_black": float(state.reserve_black - state.reserve_white),
                        "top_move": "-",
                        "top_action": -1,
                        "top_visits": 0,
                        "top_winrate": None,
                        "top3": [],
                    }
                )
                if progress_cb is not None:
                    progress_cb(idx + 1, total, rows[-1])
                continue
            # Fresh search per model
            self.model_id = None
            self.set_position(state, mid)
            while self.root is not None and not self.root.state.done and self.root.visits < int(sims_per_model):
                if cancel_flag is not None and cancel_flag.is_set():
                    break
                self.step_batch(batch_size=self.batch_size)
            snap = self.snapshot(top_k=3, include_heatmaps=False)
            top1 = snap["candidates"][0] if snap["candidates"] else None
            row = {
                "id": mid,
                "level": meta["level"],
                "name": meta["name"],
                "short_name": meta["short_name"],
                "elo": meta["elo"],
                "run": meta["run"],
                "iter": meta["iter"],
                "raw_win_black": snap["raw_win_black"],
                "mcts_win_black": snap["mcts_win_black"],
                "pred_diff_black": snap["pred_diff_black"],
                "top_move": top1["label"] if top1 else "-",
                "top_action": top1["action"] if top1 else -1,
                "top_visits": top1["visits"] if top1 else 0,
                "top_winrate": top1["winrate_black"] if top1 else None,
                "top3": [
                    {"label": c["label"], "winrate_black": c["winrate_black"], "visits": c["visits"]}
                    for c in snap["candidates"][:3]
                ],
            }
            rows.append(row)
            if progress_cb is not None:
                progress_cb(idx + 1, total, row)
        return rows

    def analyze_full_game(
        self,
        model_id: str,
        n: int,
        rb: int,
        rw: int,
        moves: List[int],
        sims_per_move: int = 64,
        progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
        cancel_flag: Optional[threading.Event] = None,
    ) -> List[Dict[str, Any]]:
        st = CaptureGomokuState(n, rb, rw)
        total = len(moves) + 1
        plies: List[Dict[str, Any]] = []
        prev_mover_wr: Optional[float] = None
        prev_mover: Optional[int] = None

        for ply in range(total):
            if cancel_flag is not None and cancel_flag.is_set():
                break
            mover = st.to_play
            if not st.done:
                self.model_id = None
                self.set_position(st, model_id)
                while self.root is not None and not self.root.state.done and self.root.visits < int(sims_per_move):
                    if cancel_flag is not None and cancel_flag.is_set():
                        break
                    self.step_batch(batch_size=self.batch_size)
                if cancel_flag is not None and cancel_flag.is_set():
                    break
                snap = self.snapshot(top_k=3, include_heatmaps=False)
                win_black = snap["mcts_win_black"]
                raw_win_black = snap["raw_win_black"]
                pred_diff_black = snap["pred_diff_black"]
                cands = [
                    {
                        "action": c["action"],
                        "label": c["label"],
                        "visits": c["visits"],
                        "winrate_black": c["winrate_black"],
                        "winrate_loss": c["winrate_loss"],
                    }
                    for c in snap["candidates"][:3]
                ]
                best_cand = snap["candidates"][0] if snap["candidates"] else None
            else:
                term_wb = 1.0 if st.winner == BLACK else (0.0 if st.winner == WHITE else 0.5)
                win_black = term_wb
                raw_win_black = term_wb
                pred_diff_black = float(st.reserve_black - st.reserve_white)
                cands = []
                best_cand = None

            played_action = int(moves[ply]) if ply < len(moves) else None
            played_label = action_label(played_action, n, st.phase, st.last_place_idx) if played_action is not None else None
            entry: Dict[str, Any] = {
                "ply": ply,
                "to_play": int(mover),
                "phase": int(st.phase),
                "win_black": round(float(win_black), 4),
                "raw_win_black": round(float(raw_win_black), 4),
                "pred_diff_black": round(float(pred_diff_black), 2),
                "played_action": played_action,
                "played_label": played_label,
                "best_action": best_cand["action"] if best_cand else None,
                "best_label": best_cand["label"] if best_cand else None,
                "best_win_black": best_cand["winrate_black"] if best_cand else None,
                "candidates": cands,
                "winrate_drop": 0.0,
                "blunder_level": "none",
            }
            if prev_mover_wr is not None and prev_mover is not None:
                cur_mover_wr = win_black if prev_mover == BLACK else (1.0 - win_black)
                drop = max(0.0, prev_mover_wr - cur_mover_wr)
                drop_r = round(float(drop), 4)
                lvl = "blunder" if drop >= 0.12 else ("mistake" if drop >= 0.05 else ("inaccuracy" if drop >= 0.025 else "none"))
                if ply - 1 >= 0 and plies:
                    plies[ply - 1]["winrate_drop"] = drop_r
                    plies[ply - 1]["blunder_level"] = lvl
            plies.append(entry)
            prev_mover_wr = win_black if mover == BLACK else (1.0 - win_black)
            prev_mover = mover

            if progress_cb is not None:
                progress_cb(ply + 1, total, entry)
            if ply < len(moves) and not st.done:
                try:
                    st.step(int(moves[ply]))
                except Exception:
                    break
        return plies
