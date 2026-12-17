"""Strength evaluation against heuristic baseline, best checkpoint, and opening komi probe."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch

from .engine import make_batched_nn_eval, run_nn_match, search_move
from .game_py import BLACK, EMPTY, WHITE, CaptureGomokuState, HeuristicPlayer
from .selfplay import scale_sims_for_board_size


EVAL_CONFIGS: List[Tuple[int, int, int]] = [
    (9, 20, 20),
    (11, 25, 25),
    (13, 32, 32),
    (15, 36, 36),
    (15, 40, 40),
]

KOMI_PROBE_CONFIGS: List[Tuple[int, int, int]] = [
    (7, 15, 15),
    (7, 16, 15),
    (9, 20, 20),
    (9, 20, 22),
    (11, 25, 25),
    (11, 25, 27),
    (15, 40, 40),
    (15, 40, 43),
]


def eval_vs_heuristic(
    model: torch.nn.Module,
    device: torch.device,
    configs: List[Tuple[int, int, int]] = EVAL_CONFIGS,
    games_per_config: int = 4,
    num_sims: int = 48,
    seed: int = 123,
) -> Dict[str, object]:
    """Play paired games (NN as Black and White) against tactical HeuristicPlayer."""
    eval_fn = make_batched_nn_eval(model, device, use_amp=True)
    heur = HeuristicPlayer(seed=seed)

    nn_wins = 0
    heur_wins = 0
    draws = 0
    per_cfg: Dict[str, float] = {}

    for c_idx, (n, rb, rw) in enumerate(configs):
        cfg_sims = scale_sims_for_board_size(num_sims, n, min_sims=min(num_sims, 12))
        cfg_w = 0.0
        for g in range(games_per_config):
            nn_is_black = (g % 2 == 0)
            st = CaptureGomokuState(n, rb, rw)
            while not st.done and st.ply < 600:
                legal = st.legal_actions()
                if not legal:
                    st.done = True
                    st.winner = -st.to_play
                    break
                if len(legal) == 1:
                    st.step(legal[0])
                    continue
                is_nn_turn = (st.to_play == BLACK) == nn_is_black
                if is_nn_turn:
                    temp = 0.2 if st.ply < 4 else 0.0
                    action, _, _ = search_move(
                        st,
                        eval_fn,
                        num_sims=cfg_sims,
                        parallel_leaves=4,
                        add_noise=False,
                        temperature=temp,
                        seed=seed + c_idx * 100 + g * 10 + st.ply,
                    )
                else:
                    action = heur.select_action(st)
                st.step(action)

            w = st.winner if st.done else EMPTY
            if w == EMPTY:
                draws += 1
                cfg_w += 0.5
            elif (w == BLACK) == nn_is_black:
                nn_wins += 1
                cfg_w += 1.0
            else:
                heur_wins += 1
        per_cfg[f"{n}x{n}_{rb}v{rw}"] = cfg_w / max(1, games_per_config)

    total = nn_wins + heur_wins + draws
    score = (nn_wins + 0.5 * draws) / max(1, total)
    return {
        "nn_wins": nn_wins,
        "heur_wins": heur_wins,
        "draws": draws,
        "win_score": score,
        "per_config": per_cfg,
    }


def eval_vs_model(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    device: torch.device,
    configs: List[Tuple[int, int, int]] = EVAL_CONFIGS,
    games_per_config: int = 8,
    num_sims: int = 64,
    seed: int = 999,
) -> Dict[str, object]:
    """Fast batched C++/Python paired match between model_a and model_b."""
    fn_a = make_batched_nn_eval(model_a, device, use_amp=True)
    fn_b = make_batched_nn_eval(model_b, device, use_amp=True)

    a_wins = 0
    b_wins = 0
    draws = 0
    per_cfg: Dict[str, float] = {}

    for c_idx, (n, rb, rw) in enumerate(configs):
        cfg_sims = scale_sims_for_board_size(num_sims, n, min_sims=min(num_sims, 12))
        rb_list = [rb] * games_per_config
        rw_list = [rw] * games_per_config
        a_black = [(g % 2 == 0) for g in range(games_per_config)]
        res = run_nn_match(
            n=n,
            init_rb_list=rb_list,
            init_rw_list=rw_list,
            player_a_is_black=a_black,
            eval_fn_a=fn_a,
            eval_fn_b=fn_b,
            num_sims=cfg_sims,
            parallel_leaves=4,
            opening_temp_moves=4,
            opening_temp=0.25,
            seed=seed + c_idx * 131,
        )
        aw = int(res["a_wins"])
        bw = int(res["b_wins"])
        dw = int(res["draws"])
        a_wins += aw
        b_wins += bw
        draws += dw
        per_cfg[f"{n}x{n}_{rb}v{rw}"] = (aw + 0.5 * dw) / max(1, games_per_config)

    total = a_wins + b_wins + draws
    score = (a_wins + 0.5 * draws) / max(1, total)
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "win_score": score,
        "per_config": per_cfg,
    }


def evaluate_opening_komi(
    model: torch.nn.Module,
    device: torch.device,
    configs: List[Tuple[int, int, int]] = KOMI_PROBE_CONFIGS,
    num_sims: int = 96,
    seed: int = 777,
) -> List[Dict[str, object]]:
    """Probe opening Black win probability & expected stone diff across symmetric/komi configs."""
    eval_fn = make_batched_nn_eval(model, device, use_amp=True, score_utility_weight=0.0)
    results: List[Dict[str, object]] = []
    for i, (n, rb, rw) in enumerate(configs):
        st = CaptureGomokuState(n, rb, rw)
        sp, gf = st.encode_features()
        with torch.inference_mode():
            sp_t = torch.from_numpy(sp[None, ...]).to(device=device, dtype=torch.float32)
            gf_t = torch.from_numpy(gf[None, ...]).to(device=device, dtype=torch.float32)
            out = model(sp_t, gf_t)
            raw_win_p = float(torch.sigmoid(out["value_logit"].float()).item())
            exp_diff = float(out["aux_pred"][0, 0].float().item()) * 20.0

        best_action, mcts_val, _ = search_move(
            st,
            eval_fn,
            num_sims=num_sims,
            parallel_leaves=4,
            add_noise=False,
            temperature=0.0,
            seed=seed + i,
        )
        r, c = divmod(best_action, n)
        results.append(
            {
                "board": f"{n}x{n}",
                "reserve_b": rb,
                "reserve_w": rw,
                "raw_black_win_prob": round(raw_win_p, 4),
                "mcts_black_win_prob": round(0.5 * (mcts_val + 1.0), 4),
                "pred_stone_diff": round(exp_diff, 2),
                "best_first_move": f"({r},{c})",
            }
        )
    return results
