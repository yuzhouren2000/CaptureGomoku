"""Pure-Python reference implementation of CaptureGomoku rules, features, D4 symmetries, and heuristic baseline."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple
import numpy as np

BLACK = 1
WHITE = -1
EMPTY = 0

PHASE_PLACE = 0
PHASE_CHOOSE_LINE = 1
PHASE_REMOVE = 2

TERM_NONE = 0
TERM_WIPED_OUT = 1
TERM_RESERVE_EXHAUSTED = 2
TERM_BOARD_FULL = 3
TERM_MAX_PLIES = 4

NUM_SPATIAL_CHANNELS = 14
NUM_GLOBAL_FEATURES = 24
NUM_LINE_ACTIONS = 20  # 4 axes * 5 offsets

AXES: Tuple[Tuple[int, int], ...] = (
    (0, 1),   # 0: horizontal
    (1, 0),   # 1: vertical
    (1, 1),   # 2: main diagonal
    (1, -1),  # 3: anti-diagonal
)


def _compute_line_d4_perm() -> Tuple[Tuple[int, ...], ...]:
    """Compute exact 20-way CHOOSE_LINE permutation for all 8 D4 transforms.

    Transform `t` (`0..7`) applies:
      1. If `t >= 4`: horizontal flip `(r, c) -> (r, N-1-c)`, i.e. `(dr, dc) -> (dr, -dc)`.
      2. `rot = t % 4` times 90-deg CCW `np.rot90(..., k=rot)`: `(dr, dc) -> (-dc, dr)`.
    """
    perms: List[Tuple[int, ...]] = []
    for t in range(8):
        flip = t >= 4
        rot = t % 4
        perm = [0] * NUM_LINE_ACTIONS
        for idx in range(NUM_LINE_ACTIONS):
            axis = idx // 5
            offset = idx % 5
            dr, dc = AXES[axis]
            if flip:
                dc = -dc
            for _ in range(rot):
                dr, dc = -dc, dr
            new_axis = -1
            new_offset = offset
            for a_idx, (adr, adc) in enumerate(AXES):
                if dr == adr and dc == adc:
                    new_axis = a_idx
                    new_offset = offset
                    break
                if dr == -adr and dc == -adc:
                    new_axis = a_idx
                    new_offset = 4 - offset
                    break
            assert new_axis >= 0
            perm[idx] = new_axis * 5 + new_offset
        perms.append(tuple(perm))
    return tuple(perms)


LINE_D4_PERM: Tuple[Tuple[int, ...], ...] = _compute_line_d4_perm()


def d4_transform_coord(r: int, c: int, n: int, t: int) -> Tuple[int, int]:
    """Transform (r, c) on an n x n board by D4 transform t in 0..7."""
    if t >= 4:
        c = n - 1 - c
    rot = t % 4
    for _ in range(rot):
        r, c = n - 1 - c, r
    return r, c


def d4_transform_array(arr: np.ndarray, t: int) -> np.ndarray:
    """Transform trailing 2D dimensions (..., H, W) by D4 transform t in 0..7."""
    out = arr
    if t >= 4:
        out = out[..., ::-1]
    rot = t % 4
    if rot:
        out = np.rot90(out, k=rot, axes=(-2, -1))
    return np.ascontiguousarray(out)


def d4_transform_policy(policy: np.ndarray, n: int, t: int) -> np.ndarray:
    """Transform unified policy vector of shape (n*n + 20,) by D4 transform t."""
    nn = n * n
    spatial = d4_transform_array(policy[:nn].reshape(n, n), t).reshape(nn)
    line = np.zeros(NUM_LINE_ACTIONS, dtype=policy.dtype)
    perm = LINE_D4_PERM[t]
    for old_idx in range(NUM_LINE_ACTIONS):
        line[perm[old_idx]] = policy[nn + old_idx]
    return np.concatenate([spatial, line], axis=0)


class CaptureGomokuState:
    """Exact state machine for CaptureGomoku."""

    __slots__ = (
        "n",
        "init_reserve_black",
        "init_reserve_white",
        "board",
        "to_play",
        "phase",
        "reserve_black",
        "reserve_white",
        "on_board_black",
        "on_board_white",
        "empty_count",
        "last_place_idx",
        "candidate_lines_mask",
        "is_bonus_move",
        "chain_length",
        "total_captures",
        "max_chain",
        "ply",
        "done",
        "winner",
        "term_reason",
    )

    def __init__(
        self,
        n: int = 15,
        init_reserve_black: int = 30,
        init_reserve_white: Optional[int] = None,
    ) -> None:
        if init_reserve_white is None:
            init_reserve_white = init_reserve_black
        if not (5 <= n <= 19):
            raise ValueError(f"Board size n must be in [5, 19], got {n}")
        if init_reserve_black < 1 or init_reserve_white < 1:
            raise ValueError("Initial reserves must be >= 1")

        self.n = int(n)
        self.init_reserve_black = int(init_reserve_black)
        self.init_reserve_white = int(init_reserve_white)
        self.board = [EMPTY] * (self.n * self.n)
        self.to_play = BLACK
        self.phase = PHASE_PLACE
        self.reserve_black = self.init_reserve_black
        self.reserve_white = self.init_reserve_white
        self.on_board_black = 0
        self.on_board_white = 0
        self.empty_count = self.n * self.n
        self.last_place_idx = -1
        self.candidate_lines_mask = 0
        self.is_bonus_move = False
        self.chain_length = 0
        self.total_captures = 0
        self.max_chain = 0
        self.ply = 0
        self.done = False
        self.winner = EMPTY
        self.term_reason = TERM_NONE

    def clone(self) -> "CaptureGomokuState":
        s = CaptureGomokuState.__new__(CaptureGomokuState)
        s.n = self.n
        s.init_reserve_black = self.init_reserve_black
        s.init_reserve_white = self.init_reserve_white
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.phase = self.phase
        s.reserve_black = self.reserve_black
        s.reserve_white = self.reserve_white
        s.on_board_black = self.on_board_black
        s.on_board_white = self.on_board_white
        s.empty_count = self.empty_count
        s.last_place_idx = self.last_place_idx
        s.candidate_lines_mask = self.candidate_lines_mask
        s.is_bonus_move = self.is_bonus_move
        s.chain_length = self.chain_length
        s.total_captures = self.total_captures
        s.max_chain = self.max_chain
        s.ply = self.ply
        s.done = self.done
        s.winner = self.winner
        s.term_reason = self.term_reason
        return s

    @property
    def action_size(self) -> int:
        return self.n * self.n + NUM_LINE_ACTIONS

    def _get_reserve(self, player: int) -> int:
        return self.reserve_black if player == BLACK else self.reserve_white

    def _set_reserve(self, player: int, val: int) -> None:
        if player == BLACK:
            self.reserve_black = val
        else:
            self.reserve_white = val

    def _get_on_board(self, player: int) -> int:
        return self.on_board_black if player == BLACK else self.on_board_white

    def _set_on_board(self, player: int, val: int) -> None:
        if player == BLACK:
            self.on_board_black = val
        else:
            self.on_board_white = val

    def _count_dir(self, r: int, c: int, dr: int, dc: int, color: int) -> int:
        n = self.n
        board = self.board
        cnt = 0
        rr = r + dr
        cc = c + dc
        while 0 <= rr < n and 0 <= cc < n and board[rr * n + cc] == color:
            cnt += 1
            rr += dr
            cc += dc
        return cnt

    def _resolve_line(self, line_idx: int) -> None:
        n = self.n
        me = self.to_play
        opp = -me
        axis = line_idx // 5
        offset = line_idx % 5
        dr, dc = AXES[axis]
        r0, c0 = divmod(self.last_place_idx, n)

        for k in range(5):
            rr = r0 + (k - offset) * dr
            cc = c0 + (k - offset) * dc
            pos = rr * n + cc
            if self.board[pos] != me:
                raise RuntimeError(f"Invalid line stone at ({rr}, {cc}) for player {me}")
            self.board[pos] = EMPTY

        self._set_on_board(me, self._get_on_board(me) - 5)
        self._set_reserve(me, self._get_reserve(me) + 5)
        self.empty_count += 5
        self.candidate_lines_mask = 0
        self.total_captures += 1

        if self._get_on_board(opp) > 0:
            self.phase = PHASE_REMOVE
        else:
            opp_res = self._get_reserve(opp)
            if opp_res > 0:
                self._set_reserve(opp, opp_res - 1)
            if self._get_on_board(opp) + self._get_reserve(opp) == 0:
                self.done = True
                self.winner = me
                self.term_reason = TERM_WIPED_OUT
            else:
                self.phase = PHASE_PLACE
                self.is_bonus_move = True
                self.chain_length += 1
                if self.chain_length > self.max_chain:
                    self.max_chain = self.chain_length

    def legal_actions(self) -> List[int]:
        if self.done:
            return []
        nn = self.n * self.n
        if self.phase == PHASE_PLACE:
            if self._get_reserve(self.to_play) <= 0:
                return []
            return [i for i, v in enumerate(self.board) if v == EMPTY]
        if self.phase == PHASE_CHOOSE_LINE:
            mask = self.candidate_lines_mask
            return [nn + idx for idx in range(NUM_LINE_ACTIONS) if (mask >> idx) & 1]
        if self.phase == PHASE_REMOVE:
            opp = -self.to_play
            return [i for i, v in enumerate(self.board) if v == opp]
        return []

    def legal_mask(self) -> np.ndarray:
        nn = self.n * self.n
        mask = np.zeros(nn + NUM_LINE_ACTIONS, dtype=np.float32)
        if self.done:
            return mask
        if self.phase == PHASE_PLACE:
            if self._get_reserve(self.to_play) > 0:
                for i, v in enumerate(self.board):
                    if v == EMPTY:
                        mask[i] = 1.0
        elif self.phase == PHASE_CHOOSE_LINE:
            cmask = self.candidate_lines_mask
            for idx in range(NUM_LINE_ACTIONS):
                if (cmask >> idx) & 1:
                    mask[nn + idx] = 1.0
        elif self.phase == PHASE_REMOVE:
            opp = -self.to_play
            for i, v in enumerate(self.board):
                if v == opp:
                    mask[i] = 1.0
        return mask

    def step(self, action: int) -> None:
        if self.done:
            raise ValueError("Cannot step a finished game")
        nn = self.n * self.n
        me = self.to_play
        opp = -me
        self.ply += 1

        if self.phase == PHASE_PLACE:
            if not (0 <= action < nn):
                raise ValueError(f"Invalid PLACE action {action}")
            if self.board[action] != EMPTY:
                raise ValueError(f"Cell {action} is not empty")
            if self._get_reserve(me) <= 0:
                raise ValueError("No reserve stones left to place")

            self.board[action] = me
            self._set_reserve(me, self._get_reserve(me) - 1)
            self._set_on_board(me, self._get_on_board(me) + 1)
            self.empty_count -= 1
            self.last_place_idx = action

            r, c = divmod(action, self.n)
            cmask = 0
            for axis, (dr, dc) in enumerate(AXES):
                neg = self._count_dir(r, c, -dr, -dc, me)
                pos = self._count_dir(r, c, dr, dc, me)
                if neg + 1 + pos >= 5:
                    lo = max(0, 4 - pos)
                    hi = min(4, neg)
                    for offset in range(lo, hi + 1):
                        cmask |= 1 << (axis * 5 + offset)

            if cmask == 0:
                self.candidate_lines_mask = 0
                self.to_play = opp
                self.phase = PHASE_PLACE
                self.is_bonus_move = False
                self.chain_length = 0
                if self._get_reserve(opp) + self._get_on_board(opp) == 0:
                    self.done = True
                    self.winner = me
                    self.term_reason = TERM_WIPED_OUT
                elif self.empty_count == 0:
                    self.done = True
                    self.term_reason = TERM_BOARD_FULL
                    if self.reserve_black > self.reserve_white:
                        self.winner = BLACK
                    elif self.reserve_white > self.reserve_black:
                        self.winner = WHITE
                    else:
                        self.winner = EMPTY
                elif self._get_reserve(opp) == 0:
                    self.done = True
                    self.winner = me
                    self.term_reason = TERM_RESERVE_EXHAUSTED
            else:
                self.candidate_lines_mask = cmask
                if cmask.bit_count() == 1:
                    line_idx = cmask.bit_length() - 1
                    self._resolve_line(line_idx)
                else:
                    self.phase = PHASE_CHOOSE_LINE
            return

        if self.phase == PHASE_CHOOSE_LINE:
            line_idx = action - nn
            if not (0 <= line_idx < NUM_LINE_ACTIONS):
                raise ValueError(f"Invalid CHOOSE_LINE action {action}")
            if not ((self.candidate_lines_mask >> line_idx) & 1):
                raise ValueError(f"Line {line_idx} is not a candidate")
            self._resolve_line(line_idx)
            return

        if self.phase == PHASE_REMOVE:
            if not (0 <= action < nn):
                raise ValueError(f"Invalid REMOVE action {action}")
            if self.board[action] != opp:
                raise ValueError(f"Cell {action} does not contain an opponent stone")
            self.board[action] = EMPTY
            self._set_on_board(opp, self._get_on_board(opp) - 1)
            self.empty_count += 1
            if self._get_on_board(opp) + self._get_reserve(opp) == 0:
                self.done = True
                self.winner = me
                self.term_reason = TERM_WIPED_OUT
            else:
                self.phase = PHASE_PLACE
                self.is_bonus_move = True
                self.chain_length += 1
                if self.chain_length > self.max_chain:
                    self.max_chain = self.chain_length
            return

        raise RuntimeError(f"Unknown phase {self.phase}")

    def total_stones(self, player: int) -> int:
        return self._get_reserve(player) + self._get_on_board(player)

    def encode_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Encode 14 isotropic spatial planes (14, N, N) and 22 global features (22,)."""
        n = self.n
        me = self.to_play
        opp = -me
        spatial = np.zeros((NUM_SPATIAL_CHANNELS, n, n), dtype=np.float32)

        board = self.board
        for r in range(n):
            row_off = r * n
            for c in range(n):
                v = board[row_off + c]
                if v == me:
                    spatial[0, r, c] = 1.0
                elif v == opp:
                    spatial[1, r, c] = 1.0
                else:
                    spatial[2, r, c] = 1.0

                spatial[13, r, c] = 1.0

                if v == EMPTY:
                    my_max_add = 0
                    opp_max_add = 0
                    my_forks = 0
                    opp_forks = 0
                    for dr, dc in AXES:
                        m_neg = self._count_dir(r, c, -dr, -dc, me)
                        m_pos = self._count_dir(r, c, dr, dc, me)
                        m_add = m_neg + m_pos
                        if m_add > my_max_add:
                            my_max_add = m_add
                        if m_add >= 3:
                            my_forks += 1

                        o_neg = self._count_dir(r, c, -dr, -dc, opp)
                        o_pos = self._count_dir(r, c, dr, dc, opp)
                        o_add = o_neg + o_pos
                        if o_add > opp_max_add:
                            opp_max_add = o_add
                        if o_add >= 3:
                            opp_forks += 1

                    if my_max_add >= 4:
                        spatial[5, r, c] = 1.0
                    if opp_max_add >= 4:
                        spatial[6, r, c] = 1.0
                    spatial[9, r, c] = min(4, my_max_add) / 4.0
                    spatial[10, r, c] = min(4, opp_max_add) / 4.0
                    spatial[11, r, c] = my_forks / 4.0
                    spatial[12, r, c] = opp_forks / 4.0
                else:
                    max_run = 1
                    for dr, dc in AXES:
                        run = 1 + self._count_dir(r, c, -dr, -dc, v) + self._count_dir(r, c, dr, dc, v)
                        if run > max_run:
                            max_run = run
                    norm_run = min(5, max_run) / 5.0
                    if v == me:
                        spatial[7, r, c] = norm_run
                    else:
                        spatial[8, r, c] = norm_run

        if self.last_place_idx >= 0:
            lr, lc = divmod(self.last_place_idx, n)
            spatial[3, lr, lc] = 1.0

        # Channel 4: legal spatial indicators
        if not self.done:
            if self.phase == PHASE_PLACE:
                if self._get_reserve(me) > 0:
                    spatial[4] = spatial[2]
            elif self.phase == PHASE_REMOVE:
                spatial[4] = spatial[1]
            elif self.phase == PHASE_CHOOSE_LINE and self.last_place_idx >= 0:
                r0, c0 = divmod(self.last_place_idx, n)
                cmask = self.candidate_lines_mask
                for line_idx in range(NUM_LINE_ACTIONS):
                    if (cmask >> line_idx) & 1:
                        axis = line_idx // 5
                        offset = line_idx % 5
                        dr, dc = AXES[axis]
                        for k in range(5):
                            rr = r0 + (k - offset) * dr
                            cc = c0 + (k - offset) * dc
                            spatial[4, rr, cc] = 1.0

        my_res = float(self._get_reserve(me))
        opp_res = float(self._get_reserve(opp))
        my_on = float(self._get_on_board(me))
        opp_on = float(self._get_on_board(opp))
        my_tot = my_res + my_on
        opp_tot = opp_res + opp_on

        gf = np.zeros(NUM_GLOBAL_FEATURES, dtype=np.float32)
        gf[0] = my_res / 60.0
        gf[1] = opp_res / 60.0
        gf[2] = my_on / 60.0
        gf[3] = opp_on / 60.0
        gf[4] = my_tot / 60.0
        gf[5] = opp_tot / 60.0
        gf[6] = (my_tot - opp_tot) / 60.0
        gf[7] = (my_res - opp_res) / 60.0
        gf[8] = self.empty_count / float(n * n)
        gf[9] = n / 19.0
        gf[10] = 1.0 if self.phase == PHASE_PLACE else 0.0
        gf[11] = 1.0 if self.phase == PHASE_CHOOSE_LINE else 0.0
        gf[12] = 1.0 if self.phase == PHASE_REMOVE else 0.0
        gf[13] = 1.0 if self.is_bonus_move else 0.0
        gf[14] = min(10, self.chain_length) / 10.0
        gf[15] = 1.0 if me == BLACK else 0.0
        gf[16] = 1.0 if my_res <= 1.0 else 0.0
        gf[17] = 1.0 if my_res <= 5.0 else 0.0
        gf[18] = 1.0 if opp_res <= 1.0 else 0.0
        gf[19] = 1.0 if opp_res <= 5.0 else 0.0
        gf[20] = 1.0 if opp_on == 0.0 else 0.0
        gf[21] = (self.init_reserve_black + self.init_reserve_white) / 120.0
        gf[22] = max(-2.0, min(2.0, (my_res - opp_res) / 5.0))
        gf[23] = max(-2.0, min(2.0, (my_tot - opp_tot) / 5.0))
        return spatial, gf


class HeuristicPlayer:
    """Tactical heuristic baseline for CaptureGomoku evaluation."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: CaptureGomokuState) -> int:
        legal = state.legal_actions()
        if not legal:
            raise RuntimeError("No legal actions")
        if len(legal) == 1:
            return legal[0]

        n = state.n
        me = state.to_play
        opp = -me
        nn = n * n

        if state.phase == PHASE_CHOOSE_LINE:
            # Prefer line that disrupts opponent potential or preserves our longest remaining line
            best_a = legal[0]
            best_score = -1e9
            for a in legal:
                sim = state.clone()
                sim.step(a)
                # Score resulting board for `me`
                sc = 0.0
                if sim.done and sim.winner == me:
                    return a
                for r in range(n):
                    for c in range(n):
                        if sim.board[r * n + c] == me:
                            for dr, dc in AXES:
                                run = 1 + sim._count_dir(r, c, -dr, -dc, me) + sim._count_dir(r, c, dr, dc, me)
                                sc += run * run
                sc += float(self.rng.uniform(0, 1e-3))
                if sc > best_score:
                    best_score = sc
                    best_a = a
            return best_a

        if state.phase == PHASE_REMOVE:
            # Remove the opponent stone contributing to strongest opponent threats / centrality
            best_a = legal[0]
            best_score = -1e9
            mid = 0.5 * (n - 1)
            for a in legal:
                r, c = divmod(a, n)
                score = 0.0
                for dr, dc in AXES:
                    neg = state._count_dir(r, c, -dr, -dc, opp)
                    pos = state._count_dir(r, c, dr, dc, opp)
                    run = 1 + neg + pos
                    # Check open ends
                    r1, c1 = r - (neg + 1) * dr, c - (neg + 1) * dc
                    r2, c2 = r + (pos + 1) * dr, c + (pos + 1) * dc
                    open_ends = 0
                    if 0 <= r1 < n and 0 <= c1 < n and state.board[r1 * n + c1] == EMPTY:
                        open_ends += 1
                    if 0 <= r2 < n and 0 <= c2 < n and state.board[r2 * n + c2] == EMPTY:
                        open_ends += 1
                    score += (run ** 3) * (1.0 + 0.6 * open_ends)
                dist = abs(r - mid) + abs(c - mid)
                score -= 0.05 * dist
                score += float(self.rng.uniform(0, 1e-3))
                if score > best_score:
                    best_score = score
                    best_a = a
            return best_a

        # PHASE_PLACE
        best_a = legal[0]
        best_score = -1e9
        mid = 0.5 * (n - 1)
        opp_res = state._get_reserve(opp)
        my_res = state._get_reserve(me)

        for a in legal:
            r, c = divmod(a, n)
            my_best = 0
            opp_best = 0
            my_score = 0.0
            opp_score = 0.0

            for dr, dc in AXES:
                m_neg = state._count_dir(r, c, -dr, -dc, me)
                m_pos = state._count_dir(r, c, dr, dc, me)
                m_run = 1 + m_neg + m_pos
                if m_run > my_best:
                    my_best = m_run

                # Check openness for me
                mr1, mc1 = r - (m_neg + 1) * dr, c - (m_neg + 1) * dc
                mr2, mc2 = r + (m_pos + 1) * dr, c + (m_pos + 1) * dc
                m_open = 0
                if 0 <= mr1 < n and 0 <= mc1 < n and state.board[mr1 * n + mc1] == EMPTY:
                    m_open += 1
                if 0 <= mr2 < n and 0 <= mc2 < n and state.board[mr2 * n + mc2] == EMPTY:
                    m_open += 1
                if m_run >= 5:
                    my_score += 10000.0
                elif m_open > 0:
                    my_score += (m_run ** 3) * (0.5 + 0.5 * m_open)

                o_neg = state._count_dir(r, c, -dr, -dc, opp)
                o_pos = state._count_dir(r, c, dr, dc, opp)
                o_run = 1 + o_neg + o_pos
                if o_run > opp_best:
                    opp_best = o_run
                if o_run >= 5 and opp_res > 0:
                    opp_score += 4000.0
                else:
                    or1, oc1 = r - (o_neg + 1) * dr, c - (o_neg + 1) * dc
                    or2, oc2 = r + (o_pos + 1) * dr, c + (o_pos + 1) * dc
                    o_open = 0
                    if 0 <= or1 < n and 0 <= oc1 < n and state.board[or1 * n + oc1] == EMPTY:
                        o_open += 1
                    if 0 <= or2 < n and 0 <= oc2 < n and state.board[or2 * n + oc2] == EMPTY:
                        o_open += 1
                    if o_open > 0:
                        opp_score += (o_run ** 2.8) * (0.4 + 0.5 * o_open)

            # Bonus urgency if low reserve
            urgency = 1.5 if my_res <= 3 else 1.0
            total = urgency * my_score + 0.9 * opp_score
            # Center preference
            total -= 0.2 * (abs(r - mid) + abs(c - mid))
            # Neighbor bonus for compact play
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n and state.board[rr * n + cc] != EMPTY:
                        total += 0.5
            total += float(self.rng.uniform(0, 1e-3))
            if total > best_score:
                best_score = total
                best_a = a
        return best_a
