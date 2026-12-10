"""Unified MCTS & batched NN evaluator interface (C++17 extension with pure-Python fallback)."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch

from .game_py import (
    BLACK,
    EMPTY,
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    NUM_SPATIAL_CHANNELS,
    CaptureGomokuState,
)

try:
    from . import _capture_gomoku_cpp as _cpp  # type: ignore

    HAS_CPP_ENGINE = True
except ImportError:
    _cpp = None
    HAS_CPP_ENGINE = False

EvalFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]


def make_batched_nn_eval(
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> EvalFn:
    """Create a batched NN evaluation callable for C++/Python MCTS."""
    model.eval()
    amp_dtype = torch.float32
    amp_enabled = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if use_amp and device.type == "cuda":
        amp_enabled = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def eval_fn(
        spatial_np: np.ndarray,
        global_np: np.ndarray,
        phases_np: np.ndarray,
        last_place_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            sp = torch.from_numpy(np.ascontiguousarray(spatial_np)).to(device=device, dtype=torch.float32)
            gf = torch.from_numpy(np.ascontiguousarray(global_np)).to(device=device, dtype=torch.float32)
            ph = torch.from_numpy(np.ascontiguousarray(phases_np)).to(device=device, dtype=torch.long)
            lp = torch.from_numpy(np.ascontiguousarray(last_place_np)).to(device=device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, values = model.infer_mcts(sp, gf, ph, lp)
            return (
                np.ascontiguousarray(logits.detach().cpu().numpy(), dtype=np.float32),
                np.ascontiguousarray(values.detach().cpu().numpy(), dtype=np.float32),
            )

    return eval_fn


def _to_cpp_game(state: CaptureGomokuState):
    """Convert Python CaptureGomokuState to CppGame if needed (for single-state search)."""
    assert _cpp is not None
    # Replay or construct? If root is fresh, direct init; otherwise fast fallback uses PySearchTree if ply > 0
    g = _cpp.CppGame(state.n, state.init_reserve_black, state.init_reserve_white)
    return g


class _PyNode:
    __slots__ = (
        "parent",
        "action",
        "to_play",
        "prior",
        "visits",
        "value_sum",
        "expanded",
        "is_terminal",
        "terminal_val",
        "children",
        "state",
    )

    def __init__(
        self,
        parent: Optional["_PyNode"],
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
        self.expanded = False
        self.is_terminal = False
        self.terminal_val = 0.0
        self.children: List[_PyNode] = []
        self.state = state


class PySearchTree:
    """Pure-Python MCTS tree matching cpp/mcts.hpp semantics (including same-player backup)."""

    def __init__(self, root_state: CaptureGomokuState, rng: np.random.Generator) -> None:
        self.rng = rng
        self.root = _PyNode(None, -1, root_state.to_play, 1.0, root_state.clone())
        if root_state.done:
            self.root.is_terminal = True
            self.root.terminal_val = (
                0.0 if root_state.winner == EMPTY else (1.0 if root_state.winner == root_state.to_play else -1.0)
            )

    def _ensure_state(self, node: _PyNode) -> CaptureGomokuState:
        if node.state is not None:
            return node.state
        assert node.parent is not None
        st = self._ensure_state(node.parent).clone()
        st.step(node.action)
        node.state = st
        node.to_play = st.to_play
        node.is_terminal = st.done
        if st.done:
            node.terminal_val = (
                0.0 if st.winner == EMPTY else (1.0 if st.winner == st.to_play else -1.0)
            )
        return st

    def _select_child(self, node: _PyNode, c_puct: float, fpu_reduction: float) -> _PyNode:
        sqrt_n = math.sqrt(max(1, node.visits))
        parent_q = (node.value_sum / node.visits) if node.visits > 0 else 0.0
        visited_mass = sum(ch.prior for ch in node.children if ch.visits > 0)
        fpu_val = parent_q - fpu_reduction * math.sqrt(max(0.0, visited_mass))

        best_ch = node.children[0]
        best_score = -1e18
        for ch in node.children:
            q = fpu_val if ch.visits == 0 else (ch.value_sum / ch.visits)
            u = c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
            score = q + u
            if score > best_score:
                best_score = score
                best_ch = ch
        return best_ch

    def _backprop(self, path: List[_PyNode], leaf_val: float) -> None:
        v_node = leaf_val
        for i in range(len(path) - 1, 0, -1):
            nid = path[i]
            pid = path[i - 1]
            v_for_parent = v_node if nid.to_play == pid.to_play else -v_node
            nid.visits += 1
            nid.value_sum += v_for_parent
            v_node = v_for_parent
        path[0].visits += 1
        path[0].value_sum += v_node

    def run(
        self,
        eval_fn: EvalFn,
        num_sims: int,
        c_puct: float = 1.5,
        fpu_reduction: float = 0.25,
        add_noise: bool = False,
        dirichlet_alpha_scale: float = 10.0,
        dirichlet_eps: float = 0.25,
        temperature: float = 0.0,
    ) -> Tuple[int, float, np.ndarray]:
        root_state = self.root.state
        assert root_state is not None
        action_size = root_state.action_size

        for _ in range(num_sims):
            cur = self.root
            path = [cur]
            while cur.expanded and not cur.is_terminal and cur.children:
                cur = self._select_child(cur, c_puct, fpu_reduction)
                path.append(cur)

            st = self._ensure_state(cur)
            if st.done:
                self._backprop(path, cur.terminal_val)
                continue

            sp, gf = st.encode_features()
            logits_b, vals_b = eval_fn(
                sp[None, ...],
                gf[None, ...],
                np.array([st.phase], dtype=np.int32),
                np.array([st.last_place_idx], dtype=np.int32),
            )
            logits = logits_b[0]
            val = float(vals_b[0])

            legal = st.legal_actions()
            if legal:
                leg_logits = logits[legal]
                leg_logits = leg_logits - np.max(leg_logits)
                probs = np.exp(leg_logits)
                s = float(np.sum(probs))
                probs = probs / s if s > 0.0 else np.full(len(legal), 1.0 / len(legal), dtype=np.float32)

                if add_noise and cur is self.root and len(legal) > 1 and dirichlet_eps > 0.0:
                    alpha = min(0.3, dirichlet_alpha_scale / float(len(legal)))
                    noise = self.rng.dirichlet(np.full(len(legal), alpha))
                    probs = (1.0 - dirichlet_eps) * probs + dirichlet_eps * noise

                cur.children = [
                    _PyNode(cur, a, st.to_play, float(p))
                    for a, p in zip(legal, probs)
                ]
            cur.expanded = True
            self._backprop(path, val)

        pi = np.zeros(action_size, dtype=np.float32)
        if self.root.children:
            visits = np.array([ch.visits for ch in self.root.children], dtype=np.float32)
            vsum = float(np.sum(visits))
            if vsum > 0:
                for ch, v in zip(self.root.children, visits):
                    pi[ch.action] = v / vsum
            else:
                for ch in self.root.children:
                    pi[ch.action] = ch.prior

            if temperature <= 1e-3 or len(self.root.children) == 1:
                best_idx = int(np.argmax(visits))
                action = self.root.children[best_idx].action
            else:
                scaled = np.power(visits, 1.0 / temperature)
                ssum = float(np.sum(scaled))
                if ssum <= 0:
                    action = self.root.children[0].action
                else:
                    probs = scaled / ssum
                    idx = int(self.rng.choice(len(self.root.children), p=probs))
                    action = self.root.children[idx].action
        else:
            action = -1

        root_val = (self.root.value_sum / self.root.visits) if self.root.visits > 0 else 0.0
        return action, float(root_val), pi


def search_move(
    state: CaptureGomokuState,
    eval_fn: EvalFn,
    num_sims: int = 100,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.25,
    parallel_leaves: int = 4,
    add_noise: bool = False,
    dirichlet_alpha_scale: float = 10.0,
    dirichlet_eps: float = 0.25,
    temperature: float = 0.0,
    seed: int = 42,
) -> Tuple[int, float, np.ndarray]:
    """Run MCTS on a single state (uses C++ when state is fresh or pure Python otherwise)."""
    if HAS_CPP_ENGINE and state.ply == 0:
        cg_state = _cpp.CppGame(state.n, state.init_reserve_black, state.init_reserve_white)
        return _cpp.run_single_mcts(
            cg_state,
            eval_fn,
            num_sims=num_sims,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            parallel_leaves=parallel_leaves,
            add_noise=add_noise,
            dirichlet_alpha_scale=dirichlet_alpha_scale,
            dirichlet_eps=dirichlet_eps,
            temperature=temperature,
            seed=int(seed),
        )
    tree = PySearchTree(state, np.random.default_rng(seed))
    return tree.run(
        eval_fn=eval_fn,
        num_sims=num_sims,
        c_puct=c_puct,
        fpu_reduction=fpu_reduction,
        add_noise=add_noise,
        dirichlet_alpha_scale=dirichlet_alpha_scale,
        dirichlet_eps=dirichlet_eps,
        temperature=temperature,
    )


def run_selfplay_bucket(
    n: int,
    init_rb_list: List[int],
    init_rw_list: List[int],
    eval_fn: EvalFn,
    num_concurrent: int = 64,
    full_sims: int = 200,
    fast_sims: int = 40,
    full_prob: float = 0.25,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.25,
    dirichlet_alpha_scale: float = 10.0,
    dirichlet_eps: float = 0.25,
    temp_moves: int = 20,
    late_temp: float = 0.15,
    parallel_leaves: int = 2,
    max_plies: int = 600,
    seed: int = 42,
) -> Dict[str, object]:
    """Run a bucket of games with board size `n`, using C++ batched MCTS when available."""
    if HAS_CPP_ENGINE:
        return _cpp.run_batched_selfplay(
            n=n,
            init_rb_list=init_rb_list,
            init_rw_list=init_rw_list,
            eval_fn=eval_fn,
            num_concurrent=num_concurrent,
            full_sims=full_sims,
            fast_sims=fast_sims,
            full_prob=full_prob,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            dirichlet_alpha_scale=dirichlet_alpha_scale,
            dirichlet_eps=dirichlet_eps,
            temp_moves=temp_moves,
            late_temp=late_temp,
            parallel_leaves=parallel_leaves,
            max_plies=max_plies,
            seed=int(seed),
        )

    # Pure-Python fallback (used on local CPU smoke tests when C++ extension is absent)
    rng = np.random.default_rng(seed)
    action_size = n * n + NUM_LINE_ACTIONS
    sp_list, gf_list, pi_list, val_list, aux_list, lp_list, ph_list, tp_list = (
        [], [], [], [], [], [], [], []
    )
    total_games = 0
    total_nn_evals = 0
    black_wins = 0
    white_wins = 0
    draws = 0
    total_plies = 0

    def counting_eval(sp, gf, ph, lp):
        nonlocal total_nn_evals
        total_nn_evals += sp.shape[0]
        return eval_fn(sp, gf, ph, lp)

    for rb, rw in zip(init_rb_list, init_rw_list):
        state = CaptureGomokuState(n, rb, rw)
        ep_samples = []
        while not state.done and state.ply < max_plies:
            legal = state.legal_actions()
            if not legal:
                state.done = True
                state.winner = -state.to_play
                break
            if len(legal) == 1:
                state.step(legal[0])
                continue
            is_full = float(rng.random()) < full_prob
            sims = full_sims if is_full else fast_sims
            temp = 1.0 if state.ply < temp_moves else late_temp
            tree = PySearchTree(state, rng)
            action, _, pi = tree.run(
                eval_fn=counting_eval,
                num_sims=sims,
                c_puct=c_puct,
                fpu_reduction=fpu_reduction,
                add_noise=is_full,
                dirichlet_alpha_scale=dirichlet_alpha_scale,
                dirichlet_eps=dirichlet_eps,
                temperature=temp,
            )
            sp, gf = state.encode_features()
            ep_samples.append((sp, gf, pi, state.to_play, state.ply, state.last_place_idx, state.phase, 1 if is_full else 0))
            state.step(action)

        winner = state.winner if state.done else EMPTY
        b_tot = state.total_stones(BLACK)
        w_tot = state.total_stones(-BLACK)
        t_plies = state.ply
        total_games += 1
        total_plies += t_plies
        if winner == BLACK:
            black_wins += 1
        elif winner == -BLACK:
            white_wins += 1
        else:
            draws += 1

        for sp, gf, pi, to_play, ply, lp, ph, tp in ep_samples:
            val = 0.0 if winner == EMPTY else (1.0 if winner == to_play else -1.0)
            diff = (b_tot - w_tot) if to_play == BLACK else (w_tot - b_tot)
            aux0 = float(diff) / 20.0
            aux1 = math.log1p(max(0, t_plies - ply)) / 5.0
            sp_list.append(sp)
            gf_list.append(gf)
            pi_list.append(pi)
            val_list.append(val)
            aux_list.append([aux0, aux1])
            lp_list.append(lp)
            ph_list.append(ph)
            tp_list.append(tp)

    m = len(val_list)
    if m == 0:
        return {
            "spatial": np.zeros((0, NUM_SPATIAL_CHANNELS, n, n), dtype=np.float32),
            "global_feats": np.zeros((0, NUM_GLOBAL_FEATURES), dtype=np.float32),
            "policies": np.zeros((0, action_size), dtype=np.float32),
            "values": np.zeros((0,), dtype=np.float32),
            "aux_targets": np.zeros((0, 2), dtype=np.float32),
            "last_place_idx": np.zeros((0,), dtype=np.int32),
            "phases": np.zeros((0,), dtype=np.int32),
            "train_policy": np.zeros((0,), dtype=np.uint8),
            "total_games": total_games,
            "num_samples": 0,
            "total_nn_evals": total_nn_evals,
            "black_wins": black_wins,
            "white_wins": white_wins,
            "draws": draws,
            "avg_plies": total_plies / max(1, total_games),
        }

    return {
        "spatial": np.stack(sp_list).astype(np.float32),
        "global_feats": np.stack(gf_list).astype(np.float32),
        "policies": np.stack(pi_list).astype(np.float32),
        "values": np.array(val_list, dtype=np.float32),
        "aux_targets": np.array(aux_list, dtype=np.float32),
        "last_place_idx": np.array(lp_list, dtype=np.int32),
        "phases": np.array(ph_list, dtype=np.int32),
        "train_policy": np.array(tp_list, dtype=np.uint8),
        "total_games": total_games,
        "num_samples": m,
        "total_nn_evals": total_nn_evals,
        "black_wins": black_wins,
        "white_wins": white_wins,
        "draws": draws,
        "avg_plies": total_plies / max(1, total_games),
    }


def run_nn_match(
    n: int,
    init_rb_list: List[int],
    init_rw_list: List[int],
    player_a_is_black: List[bool],
    eval_fn_a: EvalFn,
    eval_fn_b: EvalFn,
    num_sims: int = 80,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.25,
    parallel_leaves: int = 4,
    opening_temp_moves: int = 4,
    opening_temp: float = 0.25,
    max_plies: int = 600,
    seed: int = 42,
) -> Dict[str, object]:
    """Run paired evaluation match between two NN models."""
    if HAS_CPP_ENGINE:
        return _cpp.run_eval_match(
            n=n,
            init_rb_list=init_rb_list,
            init_rw_list=init_rw_list,
            player_a_is_black=[1 if x else 0 for x in player_a_is_black],
            eval_fn_a=eval_fn_a,
            eval_fn_b=eval_fn_b,
            num_sims=num_sims,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            parallel_leaves=parallel_leaves,
            opening_temp_moves=opening_temp_moves,
            opening_temp=opening_temp,
            max_plies=max_plies,
            seed=int(seed),
        )

    rng = np.random.default_rng(seed)
    a_wins = 0
    b_wins = 0
    draws = 0
    total_plies = 0
    total_nn_evals = 0

    for rb, rw, a_black in zip(init_rb_list, init_rw_list, player_a_is_black):
        st = CaptureGomokuState(n, rb, rw)
        while not st.done and st.ply < max_plies:
            legal = st.legal_actions()
            if not legal:
                st.done = True
                st.winner = -st.to_play
                break
            if len(legal) == 1:
                st.step(legal[0])
                continue
            is_a_turn = (st.to_play == BLACK) == a_black
            fn = eval_fn_a if is_a_turn else eval_fn_b

            def c_eval(sp, gf, ph, lp, _fn=fn):
                nonlocal total_nn_evals
                total_nn_evals += sp.shape[0]
                return _fn(sp, gf, ph, lp)

            temp = opening_temp if st.ply < opening_temp_moves else 0.0
            tree = PySearchTree(st, rng)
            action, _, _ = tree.run(
                eval_fn=c_eval,
                num_sims=num_sims,
                c_puct=c_puct,
                fpu_reduction=fpu_reduction,
                add_noise=False,
                temperature=temp,
            )
            st.step(action)

        total_plies += st.ply
        w = st.winner if st.done else EMPTY
        if w == EMPTY:
            draws += 1
        elif (w == BLACK) == a_black:
            a_wins += 1
        else:
            b_wins += 1

    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "avg_plies": total_plies / max(1, len(init_rb_list)),
        "total_nn_evals": total_nn_evals,
    }
