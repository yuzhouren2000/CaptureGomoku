"""Unified MCTS & batched/async NN evaluator interface (C++17 OpenMP extension + Python fallback)."""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch

from .game_py import (
    BLACK,
    EMPTY,
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    NUM_SPATIAL_CHANNELS,
    TERM_MAX_PLIES,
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
LaunchFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Any,
]
FinishFn = Callable[[Any], Tuple[np.ndarray, np.ndarray]]

_BATCH_BUCKETS = (16, 32, 64, 96, 128, 192, 256, 384, 512)


def get_optimal_amp_dtype(device: torch.device) -> torch.dtype:
    """Use BF16 only on Ampere+ (SM >= 8.0); use native FP16 on Turing/older (e.g. T4 SM 7.5)."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _next_bucket(b: int) -> int:
    for bk in _BATCH_BUCKETS:
        if b <= bk:
            return bk
    return ((b + 63) // 64) * 64


def _build_infer_runner(
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
    compile_mode: str = "none",
):
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    infer_dtype = get_optimal_amp_dtype(device) if use_amp else torch.float32
    amp_enabled = bool(use_amp and device.type == "cuda" and infer_dtype in (torch.float16, torch.bfloat16))
    # Keep weights in FP32 and rely on torch.amp.autocast so inference matches training numerics
    # and avoids pure-FP16 overflow in SwiGLU / deep residual sums on T4 (SM 7.5).
    infer_model = copy.deepcopy(model).to(device=device, dtype=torch.float32).eval()

    forward_fn = infer_model.infer_mcts
    use_cg_mark = False
    if compile_mode and compile_mode != "none" and device.type == "cuda":
        try:
            forward_fn = torch.compile(infer_model.infer_mcts, mode=compile_mode, dynamic=False)
            use_cg_mark = (compile_mode == "reduce-overhead")
        except Exception as e:
            print(f"[engine] torch.compile(mode={compile_mode}) fallback to eager: {e}")
            forward_fn = infer_model.infer_mcts
            use_cg_mark = False

    pad_batches = (compile_mode in ("default", "reduce-overhead")) and (device.type == "cuda")
    return infer_dtype, amp_enabled, forward_fn, use_cg_mark, pad_batches


def make_async_nn_eval(
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
    compile_mode: str = "none",
    score_utility_weight: float = 0.15,
) -> Tuple[EvalFn, Optional[LaunchFn], Optional[FinishFn]]:
    """Create both synchronous `eval_fn` and non-blocking `(launch_fn, finish_fn)` for double-buffering."""
    infer_dtype, amp_enabled, forward_fn, use_cg_mark, pad_batches = _build_infer_runner(
        model, device, use_amp=use_amp, compile_mode=compile_mode
    )

    def _run_gpu(
        sp_np: np.ndarray,
        gf_np: np.ndarray,
        ph_np: np.ndarray,
        lp_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        b = int(sp_np.shape[0])
        target_b = _next_bucket(b) if pad_batches else b
        n = int(sp_np.shape[2])

        sp_t = torch.from_numpy(np.ascontiguousarray(sp_np))
        gf_t = torch.from_numpy(np.ascontiguousarray(gf_np))
        ph_t = torch.from_numpy(np.ascontiguousarray(ph_np))
        lp_t = torch.from_numpy(np.ascontiguousarray(lp_np))

        sp_t = sp_t.to(device=device, dtype=torch.float32)
        gf_t = gf_t.to(device=device, dtype=torch.float32)
        ph_t = ph_t.to(device=device, dtype=torch.long)
        lp_t = lp_t.to(device=device, dtype=torch.long)

        if target_b > b:
            pad_n = target_b - b
            sp_in = torch.cat([sp_t, torch.zeros((pad_n, NUM_SPATIAL_CHANNELS, n, n), device=device, dtype=torch.float32)], dim=0)
            gf_in = torch.cat([gf_t, torch.zeros((pad_n, NUM_GLOBAL_FEATURES), device=device, dtype=torch.float32)], dim=0)
            ph_in = torch.cat([ph_t, torch.zeros((pad_n,), device=device, dtype=torch.long)], dim=0)
            lp_in = torch.cat([lp_t, torch.full((pad_n,), -1, device=device, dtype=torch.long)], dim=0)
        else:
            sp_in, gf_in, ph_in, lp_in = sp_t, gf_t, ph_t, lp_t

        if use_cg_mark and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        with torch.amp.autocast(device_type=device.type, dtype=infer_dtype, enabled=amp_enabled):
            logits, values = forward_fn(sp_in, gf_in, ph_in, lp_in, score_utility_weight=score_utility_weight)
        if use_cg_mark:
            logits = logits[:b].clone()
            values = values[:b].clone()
        else:
            logits = logits[:b]
            values = values[:b]
        return logits, values, b

    def launch_fn(
        sp_np: np.ndarray,
        gf_np: np.ndarray,
        ph_np: np.ndarray,
        lp_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        with torch.inference_mode():
            return _run_gpu(sp_np, gf_np, ph_np, lp_np)

    def finish_fn(handle: Tuple[torch.Tensor, torch.Tensor, int]) -> Tuple[np.ndarray, np.ndarray]:
        logits, values, _ = handle
        return (
            np.ascontiguousarray(logits.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(values.detach().cpu().numpy(), dtype=np.float32),
        )

    def eval_fn(
        sp_np: np.ndarray,
        gf_np: np.ndarray,
        ph_np: np.ndarray,
        lp_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            return finish_fn(_run_gpu(sp_np, gf_np, ph_np, lp_np))

    if device.type == "cuda":
        return eval_fn, launch_fn, finish_fn
    return eval_fn, None, None


def make_batched_nn_eval(
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
    compile_mode: str = "none",
    score_utility_weight: float = 0.15,
) -> EvalFn:
    """Create a batched NN evaluation callable for C++/Python MCTS."""
    eval_fn, _, _ = make_async_nn_eval(
        model,
        device,
        use_amp=use_amp,
        compile_mode=compile_mode,
        score_utility_weight=score_utility_weight,
    )
    return eval_fn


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


def prune_policy_from_visits(
    visits: np.ndarray,
    q_vals: np.ndarray,
    priors: np.ndarray,
    c_puct: float = 1.5,
) -> np.ndarray:
    """KataGo Policy Target Pruning: strip forced-playout / Dirichlet exploration visits."""
    k = len(visits)
    if k == 0:
        return np.zeros((0,), dtype=np.float32)
    root_n = float(np.sum(visits))
    if root_n <= 4.0:
        s = float(np.sum(visits))
        return (visits / s).astype(np.float32) if s > 0 else priors.astype(np.float32)

    best_idx = int(np.argmax(visits))
    if visits[best_idx] <= 0:
        return priors.astype(np.float32)

    sqrt_n = math.sqrt(root_n)
    q_best = float(q_vals[best_idx])
    eff_c_puct = c_puct * (1.0 + 0.35 * math.log((root_n + 196.0 + 1.0) / 196.0))
    target_puct = q_best + eff_c_puct * float(priors[best_idx]) * sqrt_n / (1.0 + float(visits[best_idx]))

    weights = np.zeros(k, dtype=np.float32)
    weights[best_idx] = float(visits[best_idx])

    for i in range(k):
        if i == best_idx or visits[i] <= 0:
            continue
        q_c = float(q_vals[i])
        n_forced_max = int(math.floor(math.sqrt(2.0 * float(priors[i]) * root_n)))
        n_target = int(visits[i])
        if q_c < target_puct:
            denom = eff_c_puct * float(priors[i]) * sqrt_n / max(1e-5, target_puct - q_c)
            n_target = int(math.ceil(denom - 1.0))
        min_keep = max(0, int(visits[i]) - n_forced_max)
        pruned = min(int(visits[i]), max(min_keep, n_target))
        if pruned <= 1 and q_c < q_best and visits[best_idx] > 1:
            pruned = 0
        weights[i] = float(pruned)

    wsum = float(np.sum(weights))
    if wsum <= 0:
        out = np.zeros(k, dtype=np.float32)
        out[best_idx] = 1.0
        return out
    return (weights / wsum).astype(np.float32)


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
        parent_q = 0.0
        if node.visits > 0:
            parent_q = node.value_sum / node.visits
            if node.parent is not None and node.to_play != node.parent.to_play:
                parent_q = -parent_q
        visited_mass = sum(ch.prior for ch in node.children if ch.visits > 0)
        fpu_val = max(-1.0, parent_q - fpu_reduction * math.sqrt(max(0.0, visited_mass)))

        eff_c_puct = c_puct * (1.0 + 0.35 * math.log((float(node.visits) + 196.0 + 1.0) / 196.0))
        best_ch = node.children[0]
        best_score = -1e18
        for ch in node.children:
            q = fpu_val if ch.visits == 0 else (ch.value_sum / ch.visits)
            u = eff_c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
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
            visits = np.array([ch.visits for ch in self.root.children], dtype=np.float64)
            vsum = float(np.sum(visits))
            if vsum > 0:
                for ch, v in zip(self.root.children, visits):
                    pi[ch.action] = float(v / vsum)
            else:
                for ch in self.root.children:
                    pi[ch.action] = ch.prior

            if temperature <= 1e-3 or len(self.root.children) == 1:
                best_idx = int(np.argmax(visits))
                action = self.root.children[best_idx].action
            else:
                max_v = float(np.max(visits))
                if max_v <= 0.0:
                    action = self.root.children[0].action
                else:
                    scaled = np.where(visits > 0.0, np.power(visits / max_v, 1.0 / float(temperature)), 0.0)
                    ssum = float(np.sum(scaled))
                    if ssum <= 0.0 or not np.isfinite(ssum):
                        action = self.root.children[int(np.argmax(visits))].action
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
    """Run MCTS on a single state (uses C++ for any state when compiled, pure Python otherwise)."""
    if HAS_CPP_ENGINE:
        cg_state = _cpp.CppGame.from_state(
            state.n,
            state.init_reserve_black,
            state.init_reserve_white,
            state.board,
            state.to_play,
            state.phase,
            state.reserve_black,
            state.reserve_white,
            state.on_board_black,
            state.on_board_white,
            state.empty_count,
            state.last_place_idx,
            int(state.candidate_lines_mask),
            bool(state.is_bonus_move),
            state.chain_length,
            state.total_captures,
            state.max_chain,
            state.ply,
            bool(state.done),
            state.winner,
            state.term_reason,
        )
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
    num_concurrent: int = 96,
    full_sims: int = 200,
    fast_sims: int = 40,
    full_prob: float = 0.25,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.25,
    dirichlet_alpha_scale: float = 10.0,
    dirichlet_eps: float = 0.25,
    temp_moves: int = 20,
    late_temp: float = 0.15,
    parallel_leaves: int = 4,
    max_plies: int = 600,
    seed: int = 42,
    launch_fn: Optional[LaunchFn] = None,
    finish_fn: Optional[FinishFn] = None,
    use_d4_eval: bool = True,
    use_subtree_reuse: bool = True,
    use_forced_playouts: bool = True,
) -> Dict[str, object]:
    """Run a bucket of games with board size `n`, using C++ double-buffered batched MCTS when available."""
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
            launch_fn=launch_fn,
            finish_fn=finish_fn,
            use_d4_eval=use_d4_eval,
            use_subtree_reuse=use_subtree_reuse,
            use_forced_playouts=use_forced_playouts,
        )

    rng = np.random.default_rng(seed)
    action_size = n * n + NUM_LINE_ACTIONS
    sp_list, gf_list, pi_list, val_list, aux_list, lp_list, ph_list, tp_list = (
        [], [], [], [], [], [], [], []
    )
    opp_list: List[int] = []
    own_list: List[np.ndarray] = []
    total_games = 0
    total_nn_evals = 0
    black_wins = 0
    white_wins = 0
    draws = 0
    total_plies = 0
    game_summaries: List[Dict[str, object]] = []
    sample_replays: List[Dict[str, object]] = []

    def counting_eval(sp, gf, ph, lp):
        nonlocal total_nn_evals
        total_nn_evals += sp.shape[0]
        return eval_fn(sp, gf, ph, lp)

    def win_rate_from_q(q: float) -> int:
        return int(np.clip((1.0 + q) * 500.0, 0.0, 1000.0) + 0.5)

    for rb, rw in zip(init_rb_list, init_rw_list):
        state = CaptureGomokuState(n, rb, rw)
        ep_samples = []
        ep_moves: List[int] = []
        ep_analysis = []
        while not state.done and state.ply < max_plies:
            legal = state.legal_actions()
            if not legal:
                state.done = True
                state.winner = -state.to_play
                break
            if len(legal) == 1:
                ep_moves.append(int(legal[0]))
                ep_analysis.append(None)
                state.step(legal[0])
                continue
            is_full = float(rng.random()) < full_prob
            sims = full_sims if is_full else fast_sims
            temp = 1.0 if state.ply < temp_moves else late_temp
            tree = PySearchTree(state, rng)
            action, root_q, pi = tree.run(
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
            board_snap = state.board.copy()
            ep_samples.append((sp, gf, pi, state.to_play, state.ply, state.last_place_idx, state.phase, root_q, 1 if is_full else 0, int(action), board_snap))
            candidates = sorted((ch for ch in tree.root.children if ch.visits > 0),
                                key=lambda ch: (-ch.visits, ch.action))[:3]
            ep_analysis.append((win_rate_from_q(root_q * state.to_play), [
                (ch.action, ch.visits, win_rate_from_q(ch.value_sum / ch.visits)) for ch in candidates
            ], win_rate_from_q(root_q)) if tree.root.visits > 0 else None)
            ep_moves.append(int(action))
            state.step(action)

        winner = state.winner if state.done else EMPTY
        term_reason = state.term_reason if state.done else TERM_MAX_PLIES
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

        gsum = {
            "n": n,
            "rb": rb,
            "rw": rw,
            "winner": int(winner),
            "plies": int(t_plies),
            "term_reason": int(term_reason),
            "captures": int(state.total_captures),
            "max_chain": int(state.max_chain),
        }
        game_summaries.append(gsum)
        if len(sample_replays) < 4:
            rep = dict(gsum)
            rep["moves"] = ep_moves
            rep["analysis"] = ep_analysis
            sample_replays.append(rep)

        ep_len = len(ep_samples)
        z_black = 0.0 if winner == EMPTY else (1.0 if winner == BLACK else -1.0)
        td_black = [z_black] * ep_len
        g_next = z_black
        for i_s in range(ep_len - 1, -1, -1):
            _, _, _, s_to_play, _, _, _, s_rq, s_tp, _, _ = ep_samples[i_s]
            td_black[i_s] = g_next
            q_black = max(-1.0, min(1.0, float(s_rq))) * float(s_to_play)
            lam = 0.85 if s_tp != 0 else 0.96
            g_next = (1.0 - lam) * q_black + lam * g_next
        nn = n * n
        for i_s, (sp, gf, pi, to_play, ply, lp, ph, rq, tp, act_taken, _) in enumerate(ep_samples):
            val = 0.0 if winner == EMPTY else (1.0 if winner == to_play else -1.0)
            diff = (b_tot - w_tot) if to_play == BLACK else (w_tot - b_tot)
            aux0 = float(diff) / 20.0
            aux1 = math.log1p(max(0, t_plies - ply)) / 5.0
            short_q = max(-1.0, min(1.0, float(td_black[i_s] * float(to_play))))

            opp_mv = -1
            for j_s in range(i_s + 1, ep_len):
                j_tp, j_ph, j_act = ep_samples[j_s][3], ep_samples[j_s][6], ep_samples[j_s][9]
                if j_tp != to_play and j_ph == 0 and 0 <= j_act < nn:
                    opp_mv = int(j_act)
                    break
            fut_idx = i_s + 16
            fut_board = ep_samples[fut_idx][10] if fut_idx < ep_len else state.board
            own_grid = np.asarray(fut_board, dtype=np.int8).reshape(n, n) * np.int8(to_play)

            sp_list.append(sp)
            gf_list.append(gf)
            pi_list.append(pi)
            val_list.append(val)
            aux_list.append([aux0, aux1, short_q])
            lp_list.append(lp)
            ph_list.append(ph)
            tp_list.append(tp)
            opp_list.append(opp_mv)
            own_list.append(own_grid)

    m = len(val_list)
    if m == 0:
        return {
            "spatial": np.zeros((0, NUM_SPATIAL_CHANNELS, n, n), dtype=np.float32),
            "global_feats": np.zeros((0, NUM_GLOBAL_FEATURES), dtype=np.float32),
            "policies": np.zeros((0, action_size), dtype=np.float32),
            "values": np.zeros((0,), dtype=np.float32),
            "aux_targets": np.zeros((0, 3), dtype=np.float32),
            "last_place_idx": np.zeros((0,), dtype=np.int32),
            "phases": np.zeros((0,), dtype=np.int32),
            "train_policy": np.zeros((0,), dtype=np.uint8),
            "opp_move_idx": np.zeros((0,), dtype=np.int32),
            "ownership": np.zeros((0, n, n), dtype=np.int8),
            "total_games": total_games,
            "num_samples": 0,
            "total_nn_evals": total_nn_evals,
            "black_wins": black_wins,
            "white_wins": white_wins,
            "draws": draws,
            "avg_plies": total_plies / max(1, total_games),
            "game_summaries": game_summaries,
            "sample_replays": sample_replays,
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
        "opp_move_idx": np.array(opp_list, dtype=np.int32),
        "ownership": np.stack(own_list).astype(np.int8),
        "total_games": total_games,
        "num_samples": m,
        "total_nn_evals": total_nn_evals,
        "black_wins": black_wins,
        "white_wins": white_wins,
        "draws": draws,
        "avg_plies": total_plies / max(1, total_games),
        "game_summaries": game_summaries,
        "sample_replays": sample_replays,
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
