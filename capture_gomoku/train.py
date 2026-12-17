"""Incremental dynamic-window replay buffer, D4 augmentation, and KataGo-style trainer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import get_optimal_amp_dtype
from .game_py import (
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    NUM_SPATIAL_CHANNELS,
    PHASE_PLACE,
    PHASE_REMOVE,
    d4_transform_array,
    d4_transform_coord,
    d4_transform_policy,
)


class ReplayBuffer:
    """Incremental dynamic-window buffer over .npz shards supporting mixed board sizes."""

    def __init__(
        self,
        max_samples: int = 350_000,
        min_window: int = 40_000,
        initial_seen_samples: int = 0,
    ) -> None:
        self.max_samples = int(max_samples)
        self.min_window = int(min_window)
        self.records: List[Dict[str, np.ndarray]] = []
        self.loaded_files: Set[str] = set()
        self.total_samples = 0
        self.total_seen_samples = max(0, int(initial_seen_samples))
        self._initial_restore_done = (self.total_seen_samples == 0)

    def load_from_dir(
        self,
        replay_dir: Path,
        max_shards: int = 400,
        max_iter: Optional[int] = None,
    ) -> int:
        if not replay_dir.exists():
            return self.total_samples
        files = sorted(replay_dir.glob("iter_*.npz"))
        if max_iter is not None:
            filtered: List[Path] = []
            for fp in files:
                parts = fp.stem.split("_")
                try:
                    shard_it = int(parts[1]) if len(parts) >= 2 and parts[0] == "iter" else None
                except ValueError:
                    shard_it = None
                if shard_it is None or shard_it <= max_iter:
                    filtered.append(fp)
            files = filtered
        if max_shards > 0 and len(files) > max_shards:
            files = files[-max_shards:]

        was_empty = (len(self.loaded_files) == 0)
        restored_from_ckpt = not self._initial_restore_done
        self._initial_restore_done = True
        newly_loaded_shards = 0
        for fp in files:
            try:
                st = fp.stat()
            except OSError:
                continue
            key = f"{fp.resolve()}:{st.st_mtime_ns}:{st.st_size}"
            if key in self.loaded_files:
                continue
            try:
                with np.load(fp) as data:
                    n = int(data["n"])
                    m = int(data["values"].shape[0])
                    rec = None
                    if m > 0:
                        rec = {
                            "n": np.int32(n),
                            "spatial": data["spatial"],
                            "global_feats": data["global_feats"],
                            "policies": data["policies"],
                            "values": data["values"],
                            "aux_targets": data["aux_targets"],
                            "last_place_idx": data["last_place_idx"],
                            "phases": data["phases"],
                            "train_policy": data["train_policy"],
                            "opp_move_idx": data["opp_move_idx"] if "opp_move_idx" in data else np.full((m,), -1, dtype=np.int32),
                            "ownership": data["ownership"] if "ownership" in data else None,
                        }
            except Exception as exc:
                print(f"[WARN] Skipping corrupted replay shard {fp.name}: {exc}")
                continue
            self.loaded_files.add(key)
            newly_loaded_shards += 1
            if rec is None:
                continue
            self.records.append(rec)
            self.total_samples += m
            if not restored_from_ckpt:
                self.total_seen_samples += m

        if was_empty and newly_loaded_shards > 2:
            # Resuming from existing replay shards: do not evict 45% of restored history.
            self.total_seen_samples = max(self.total_seen_samples, self.total_samples * 2)
        effective_cap = min(self.max_samples, max(self.min_window, int(self.total_seen_samples * 0.55)))
        while self.total_samples > effective_cap and len(self.records) > 1:
            removed = self.records.pop(0)
            self.total_samples -= int(removed["values"].shape[0])
        return self.total_samples

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        augment_d4: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if not self.records:
            raise RuntimeError("ReplayBuffer is empty")

        # Group shards by board size and pick one size per batch to avoid padding 7x7/9x9 to 15x15
        by_size: Dict[int, List[int]] = {}
        for idx_r, r in enumerate(self.records):
            by_size.setdefault(int(r["n"]), []).append(idx_r)
        size_keys = sorted(by_size.keys())
        size_weights = np.array(
            [
                float(max(1, sum(int(self.records[ri]["values"].shape[0]) for ri in by_size[sz]))) ** 0.90
                for sz in size_keys
            ],
            dtype=np.float64,
        )
        size_probs = size_weights / size_weights.sum()
        chosen_size = int(rng.choice(size_keys, p=size_probs))
        cand_indices = by_size[chosen_size]
        cand_counts = np.array([int(self.records[ri]["values"].shape[0]) for ri in cand_indices], dtype=np.float64)
        cand_probs = cand_counts / cand_counts.sum()
        rec_indices = rng.choice(cand_indices, size=batch_size, p=cand_probs)

        chosen_n = [int(self.records[ri]["n"]) for ri in rec_indices]
        max_n = max(chosen_n)

        sp_batch = np.zeros((batch_size, NUM_SPATIAL_CHANNELS, max_n, max_n), dtype=np.float32)
        mask_batch = np.zeros((batch_size, 1, max_n, max_n), dtype=np.float32)
        gf_batch = np.zeros((batch_size, NUM_GLOBAL_FEATURES), dtype=np.float32)
        pi_sp_batch = np.zeros((batch_size, max_n * max_n), dtype=np.float32)
        pi_line_batch = np.zeros((batch_size, NUM_LINE_ACTIONS), dtype=np.float32)
        val_batch = np.zeros((batch_size,), dtype=np.float32)
        aux_batch = np.zeros((batch_size, 3), dtype=np.float32)
        lp_batch = np.full((batch_size,), -1, dtype=np.int64)
        ph_batch = np.zeros((batch_size,), dtype=np.int64)
        tp_batch = np.zeros((batch_size,), dtype=np.float32)
        opp_batch = np.full((batch_size,), -1, dtype=np.int64)
        own_batch = np.zeros((batch_size, max_n, max_n), dtype=np.float32)
        has_own_batch = np.zeros((batch_size,), dtype=np.float32)

        for b_i, ri in enumerate(rec_indices):
            rec = self.records[ri]
            n = int(rec["n"])
            nn = n * n
            si = int(rng.integers(0, rec["values"].shape[0]))
            t = int(rng.integers(0, 8)) if augment_d4 else 0

            sp = rec["spatial"][si].astype(np.float32)
            pi = rec["policies"][si].astype(np.float32)
            lp = int(rec["last_place_idx"][si])
            opp_m = int(rec["opp_move_idx"][si])
            own_arr = rec["ownership"]
            own_grid = own_arr[si].astype(np.float32) if own_arr is not None else None

            if t != 0:
                sp = d4_transform_array(sp, t)
                pi = d4_transform_policy(pi, n, t)
                if own_grid is not None:
                    own_grid = d4_transform_array(own_grid[None, :, :], t)[0]
                if lp >= 0:
                    r0, c0 = divmod(lp, n)
                    r1, c1 = d4_transform_coord(r0, c0, n, t)
                    lp_padded = r1 * max_n + c1
                else:
                    lp_padded = -1
                if opp_m >= 0:
                    r0, c0 = divmod(opp_m, n)
                    r1, c1 = d4_transform_coord(r0, c0, n, t)
                    opp_padded = r1 * max_n + c1
                else:
                    opp_padded = -1
            else:
                if lp >= 0:
                    r0, c0 = divmod(lp, n)
                    lp_padded = r0 * max_n + c0
                else:
                    lp_padded = -1
                if opp_m >= 0:
                    r0, c0 = divmod(opp_m, n)
                    opp_padded = r0 * max_n + c0
                else:
                    opp_padded = -1

            sp_batch[b_i, :, :n, :n] = sp
            mask_batch[b_i, 0, :n, :n] = 1.0
            gf_batch[b_i] = rec["global_feats"][si]

            pi_sp_grid = np.zeros((max_n, max_n), dtype=np.float32)
            pi_sp_grid[:n, :n] = pi[:nn].reshape(n, n)
            pi_sp_batch[b_i] = pi_sp_grid.reshape(max_n * max_n)
            pi_line_batch[b_i] = pi[nn:]

            v = float(rec["values"][si])
            val_batch[b_i] = v
            aux_row = rec["aux_targets"][si]
            if aux_row.shape[0] >= 3:
                aux_batch[b_i] = aux_row[:3]
            else:
                aux_batch[b_i, :2] = aux_row[:2]
                aux_batch[b_i, 2] = v
            lp_batch[b_i] = lp_padded
            ph_batch[b_i] = int(rec["phases"][si])
            tp_batch[b_i] = float(rec["train_policy"][si])
            opp_batch[b_i] = opp_padded
            if own_grid is not None:
                own_batch[b_i, :n, :n] = own_grid
                has_own_batch[b_i] = 1.0

        return {
            "spatial": torch.from_numpy(sp_batch),
            "board_mask": torch.from_numpy(mask_batch),
            "global_feats": torch.from_numpy(gf_batch),
            "pi_spatial": torch.from_numpy(pi_sp_batch),
            "pi_line": torch.from_numpy(pi_line_batch),
            "values": torch.from_numpy(val_batch),
            "aux_targets": torch.from_numpy(aux_batch),
            "last_place_idx": torch.from_numpy(lp_batch),
            "phases": torch.from_numpy(ph_batch),
            "train_policy": torch.from_numpy(tp_batch),
            "opp_move_idx": torch.from_numpy(opp_batch),
            "ownership": torch.from_numpy(own_batch),
            "has_ownership": torch.from_numpy(has_own_batch),
        }


def update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = 0.99) -> None:
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_steps(
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: torch.device,
    num_steps: int = 200,
    batch_size: int = 256,
    global_step: int = 0,
    seed: int = 42,
    grad_clip: float = 1.0,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[Dict[str, float], int]:
    """Run `num_steps` gradient updates and update EMA weights."""
    model.train()
    rng = np.random.default_rng(seed + global_step)

    amp_enabled = device.type == "cuda"
    amp_dtype = get_optimal_amp_dtype(device)
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    t0 = time.perf_counter()
    tot_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    tot_pol_t = torch.zeros((), device=device, dtype=torch.float32)
    tot_val_t = torch.zeros((), device=device, dtype=torch.float32)
    tot_aux_t = torch.zeros((), device=device, dtype=torch.float32)

    for _ in range(num_steps):
        batch = buffer.sample_batch(batch_size=batch_size, rng=rng, augment_d4=True)
        # Compute boolean flags on CPU before H2D to avoid per-step GPU->CPU syncs.
        has_padding = bool((batch["board_mask"] < 0.5).any())
        has_opp = bool((batch["opp_move_idx"] >= 0).any())

        spatial = batch["spatial"].to(device, non_blocking=True)
        board_mask = batch["board_mask"].to(device, non_blocking=True)
        global_feats = batch["global_feats"].to(device, non_blocking=True)
        pi_spatial = batch["pi_spatial"].to(device, non_blocking=True)
        pi_line = batch["pi_line"].to(device, non_blocking=True)
        values = batch["values"].to(device, non_blocking=True)
        aux_targets = batch["aux_targets"].to(device, non_blocking=True)
        last_place_idx = batch["last_place_idx"].to(device, non_blocking=True)
        phases = batch["phases"].to(device, non_blocking=True)
        train_policy = batch["train_policy"].to(device, non_blocking=True)
        opp_move_idx = batch["opp_move_idx"].to(device, non_blocking=True)
        ownership = batch["ownership"].to(device, non_blocking=True)
        has_ownership = batch["has_ownership"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        model_mask = board_mask if has_padding else None
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(
                spatial,
                global_feats,
                board_mask=model_mask,
                last_place_idx=last_place_idx,
            )

        mask_flat = board_mask.reshape(spatial.shape[0], -1) > 0.5
        place_logits = out["place_logits"].float().masked_fill(~mask_flat, -1e9)
        remove_logits = out["remove_logits"].float().masked_fill(~mask_flat, -1e9)
        line_logits = out["line_logits"].float()

        place_logp = torch.where(mask_flat, F.log_softmax(place_logits, dim=-1), 0.0)
        remove_logp = torch.where(mask_flat, F.log_softmax(remove_logits, dim=-1), 0.0)
        line_logp = F.log_softmax(line_logits, dim=-1)

        ce_place = -(pi_spatial * place_logp).sum(dim=-1)
        ce_remove = -(pi_spatial * remove_logp).sum(dim=-1)
        ce_line = -(pi_line * line_logp).sum(dim=-1)

        ce_sample = torch.where(
            phases == PHASE_PLACE,
            ce_place,
            torch.where(phases == PHASE_REMOVE, ce_remove, ce_line),
        )
        pol_denom = train_policy.sum().clamp(min=1.0)
        policy_loss = (ce_sample * train_policy).sum() / pol_denom

        short_q_target = aux_targets[:, 2].clamp(-1.0, 1.0)
        # Keep value_logit strictly calibrated on pure game outcome z (no score_utility bias);
        # dense TD(lambda) root_q supervision is carried by aux_short_q_loss below.
        v_target = 0.5 * (values + 1.0)
        val_per_sample = F.binary_cross_entropy_with_logits(
            out["value_logit"].float(), v_target, reduction="none"
        )
        has_pol_mask = train_policy.sum() > 0.5
        if has_pol_mask:
            value_loss = (val_per_sample * train_policy).sum() / pol_denom
        else:
            value_loss = val_per_sample.mean()

        aux_pred = out["aux_pred"].float()
        aux_diff_per = F.smooth_l1_loss(aux_pred[:, 0], aux_targets[:, 0], reduction="none")
        if has_pol_mask:
            aux_diff_loss = (aux_diff_per * train_policy).sum() / pol_denom
        else:
            aux_diff_loss = aux_diff_per.mean()
        aux_ply_loss = F.smooth_l1_loss(aux_pred[:, 1], aux_targets[:, 1])
        aux_short_q_loss = F.mse_loss(torch.tanh(aux_pred[:, 2]), short_q_target)

        # Opponent next-move policy auxiliary loss (dense tactical supervision)
        opp_logits = out["opp_place_logits"].float().masked_fill(~mask_flat, -1e9)
        if has_opp:
            valid_opp = opp_move_idx >= 0
            opp_pol_loss = F.cross_entropy(opp_logits[valid_opp], opp_move_idx[valid_opp])
        else:
            opp_pol_loss = opp_logits.sum() * 0.0

        # Near-future spatial ownership auxiliary loss (dense per-square capture/threat gradients)
        own_pred = torch.tanh(out["spatial_aux"].float())
        own_mask = (board_mask.squeeze(1) > 0.5).float() * has_ownership.view(-1, 1, 1)
        own_denom = own_mask.sum().clamp(min=1.0)
        own_loss = (F.smooth_l1_loss(own_pred, ownership, reduction="none") * own_mask).sum() / own_denom

        aux_loss = (
            0.35 * aux_diff_loss
            + 0.20 * aux_ply_loss
            + 0.60 * aux_short_q_loss
            + 0.15 * opp_pol_loss
            + 0.50 * own_loss
        )

        loss = policy_loss + 0.30 * value_loss + aux_loss

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        global_step += 1
        update_ema(ema_model, model, global_step)

        tot_loss_t += loss.detach()
        tot_pol_t += policy_loss.detach()
        tot_val_t += value_loss.detach()
        tot_aux_t += aux_loss.detach()

    elapsed = max(1e-6, time.perf_counter() - t0)
    denom = max(1, num_steps)
    return {
        "train_loss": float(tot_loss_t.item()) / denom,
        "policy_loss": float(tot_pol_t.item()) / denom,
        "value_loss": float(tot_val_t.item()) / denom,
        "aux_loss": float(tot_aux_t.item()) / denom,
        "train_sec": elapsed,
        "samples_per_sec": (num_steps * batch_size) / elapsed,
    }, global_step


@torch.inference_mode()
def eval_validation_shards(
    model: nn.Module,
    shard_paths: List[str],
    device: torch.device,
    batch_size: int = 256,
    max_batches: int = 16,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate model out-of-sample on newly generated self-play shards (before training on them)."""
    records: List[Dict[str, np.ndarray]] = []
    for sp_str in shard_paths:
        fp = Path(sp_str)
        if not fp.exists():
            continue
        try:
            with np.load(fp) as data:
                n = int(data["n"])
                m = int(data["values"].shape[0])
                if m <= 0:
                    continue
                records.append(
                    {
                        "n": np.int32(n),
                        "spatial": data["spatial"],
                        "global_feats": data["global_feats"],
                        "policies": data["policies"],
                        "values": data["values"],
                        "aux_targets": data["aux_targets"],
                        "last_place_idx": data["last_place_idx"],
                        "phases": data["phases"],
                        "train_policy": data["train_policy"],
                        "opp_move_idx": data["opp_move_idx"] if "opp_move_idx" in data else np.full((m,), -1, dtype=np.int32),
                        "ownership": data["ownership"] if "ownership" in data else None,
                    }
                )
        except Exception:
            continue

    if not records:
        return {}

    total_samples = sum(int(r["values"].shape[0]) for r in records)
    if total_samples <= 0:
        return {}

    # Allocate validation batches proportionally across shards (at least 1 batch when feasible)
    n_shards = len(records)
    eff_batches = max(1, int(max_batches))
    batch_allocs = [0] * n_shards
    if eff_batches <= n_shards:
        order = sorted(range(n_shards), key=lambda i: -int(records[i]["values"].shape[0]))
        for idx in order[:eff_batches]:
            batch_allocs[idx] = 1
    else:
        for i, r in enumerate(records):
            batch_allocs[i] = max(1, int(round(eff_batches * (int(r["values"].shape[0]) / float(total_samples)))))
        while sum(batch_allocs) > eff_batches:
            drop_i = min(range(n_shards), key=lambda i: batch_allocs[i])
            if batch_allocs[drop_i] <= 1:
                break
            batch_allocs[drop_i] -= 1
        while sum(batch_allocs) < eff_batches:
            grow_i = max(range(n_shards), key=lambda i: int(records[i]["values"].shape[0]) / max(1, batch_allocs[i]))
            batch_allocs[grow_i] += 1

    rng = np.random.default_rng(int(seed))
    was_training = model.training
    model.eval()
    amp_enabled = device.type == "cuda"
    amp_dtype = get_optimal_amp_dtype(device)

    tot_loss = 0.0
    tot_pol = 0.0
    tot_pol_n = 0
    tot_val_all = 0.0
    tot_aux = 0.0
    tot_acc_num = 0.0
    tot_acc_den = 0.0
    tot_n = 0

    try:
        for r_idx, rec in enumerate(records):
            n_batches = batch_allocs[r_idx]
            if n_batches <= 0:
                continue
            n = int(rec["n"])
            nn = n * n
            m = int(rec["values"].shape[0])
            for _ in range(n_batches):
                bs = min(int(batch_size), m)
                idxs = rng.choice(m, size=bs, replace=(bs > m))
                sp = rec["spatial"][idxs].astype(np.float32)
                gf = rec["global_feats"][idxs].astype(np.float32)
                pi = rec["policies"][idxs].astype(np.float32)
                vals = rec["values"][idxs].astype(np.float32)
                aux_t = rec["aux_targets"][idxs].astype(np.float32)
                lp = rec["last_place_idx"][idxs].astype(np.int64)
                ph = rec["phases"][idxs].astype(np.int64)
                tp = rec["train_policy"][idxs].astype(np.float32)
                opp_idx = rec["opp_move_idx"][idxs].astype(np.int64)
                own_arr = rec["ownership"]
                has_own = own_arr is not None

                sp_t = torch.from_numpy(sp).to(device, non_blocking=True)
                gf_t = torch.from_numpy(gf).to(device, non_blocking=True)
                lp_t = torch.from_numpy(lp).to(device, non_blocking=True)
                ph_t = torch.from_numpy(ph).to(device, non_blocking=True)
                tp_t = torch.from_numpy(tp).to(device, non_blocking=True)
                opp_t = torch.from_numpy(opp_idx).to(device, non_blocking=True)
                pi_sp_t = torch.from_numpy(pi[:, :nn].reshape(bs, n, n)).reshape(bs, nn).to(device, non_blocking=True)
                pi_line_t = torch.from_numpy(pi[:, nn:]).to(device, non_blocking=True)
                val_t = torch.from_numpy(vals).to(device, non_blocking=True)
                aux_t_t = torch.from_numpy(aux_t).to(device, non_blocking=True)
                if has_own:
                    own_t = torch.from_numpy(own_arr[idxs].astype(np.float32)).to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(
                        sp_t,
                        gf_t,
                        board_mask=None,
                        last_place_idx=lp_t,
                    )

                place_logp = F.log_softmax(out["place_logits"].float(), dim=-1)
                remove_logp = F.log_softmax(out["remove_logits"].float(), dim=-1)
                line_logp = F.log_softmax(out["line_logits"].float(), dim=-1)
                ce_place = -(pi_sp_t * place_logp).sum(dim=-1)
                ce_remove = -(pi_sp_t * remove_logp).sum(dim=-1)
                ce_line = -(pi_line_t * line_logp).sum(dim=-1)
                ce_sample = torch.where(
                    ph_t == PHASE_PLACE,
                    ce_place,
                    torch.where(ph_t == PHASE_REMOVE, ce_remove, ce_line),
                )
                pol_denom = tp_t.sum().clamp(min=1.0)
                has_pol_mask = float(tp_t.sum().item()) > 0.5
                pol_loss = (ce_sample * tp_t).sum() / pol_denom

                v_logit = out["value_logit"].float()
                v_target = 0.5 * (val_t + 1.0)
                val_per = F.binary_cross_entropy_with_logits(v_logit, v_target, reduction="none")
                val_loss_all = val_per.mean()
                # Whole-game unweighted value BCE (comparable across iterations regardless of train_policy)
                val_loss_masked = (val_per * tp_t).sum() / pol_denom if float(tp_t.sum().item()) > 0.5 else val_loss_all

                aux_pred = out["aux_pred"].float()
                aux_diff_per = F.smooth_l1_loss(aux_pred[:, 0], aux_t_t[:, 0], reduction="none")
                aux_diff_loss = (aux_diff_per * tp_t).sum() / pol_denom if float(tp_t.sum().item()) > 0.5 else aux_diff_per.mean()
                aux_ply_loss = F.smooth_l1_loss(aux_pred[:, 1], aux_t_t[:, 1])
                aux_short_q_loss = F.mse_loss(torch.tanh(aux_pred[:, 2]), aux_t_t[:, 2].clamp(-1.0, 1.0))
                opp_logits = out["opp_place_logits"].float()
                valid_opp = opp_t >= 0
                if bool(valid_opp.any()):
                    opp_pol_loss = F.cross_entropy(opp_logits[valid_opp], opp_t[valid_opp])
                else:
                    opp_pol_loss = opp_logits.sum() * 0.0
                own_loss = opp_logits.sum() * 0.0
                if has_own:
                    own_pred = torch.tanh(out["spatial_aux"].float())
                    own_loss = F.smooth_l1_loss(own_pred, own_t)
                aux_loss = (
                    0.35 * aux_diff_loss
                    + 0.20 * aux_ply_loss
                    + 0.60 * aux_short_q_loss
                    + 0.15 * opp_pol_loss
                    + 0.50 * own_loss
                )
                batch_loss = pol_loss + 0.30 * val_loss_masked + aux_loss

                # Unweighted whole-game value BCE (excludes draws only for accuracy)
                non_draw = val_t != 0.0
                if bool(non_draw.any()):
                    pred_pos = (v_logit[non_draw] >= 0.0).float()
                    true_pos = (val_t[non_draw] > 0.0).float()
                    tot_acc_num += float((pred_pos == true_pos).sum().item())
                    tot_acc_den += float(non_draw.sum().item())

                tot_loss += float(batch_loss.item())
                if has_pol_mask:
                    tot_pol += float(pol_loss.item())
                    tot_pol_n += 1
                tot_val_all += float(val_loss_all.item())
                tot_aux += float(aux_loss.item())
                tot_n += 1
    finally:
        if was_training:
            model.train()

    if tot_n == 0:
        return {}
    return {
        "val_loss": tot_loss / tot_n,
        "val_policy_loss": (tot_pol / tot_pol_n) if tot_pol_n > 0 else 0.0,
        "val_value_loss": tot_val_all / tot_n,
        "val_aux_loss": tot_aux / tot_n,
        "val_value_acc": (tot_acc_num / tot_acc_den) if tot_acc_den > 0.0 else 0.5,
    }
