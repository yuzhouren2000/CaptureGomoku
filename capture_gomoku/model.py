"""KataGo-inspired Hybrid Nested Bottleneck + 2D-RoPE Transformer for CaptureGomoku."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .game_py import (
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    NUM_SPATIAL_CHANNELS,
    PHASE_CHOOSE_LINE,
    PHASE_PLACE,
    PHASE_REMOVE,
)


@dataclass(frozen=True)
class ModelPreset:
    name: str
    num_blocks: int
    channels: int
    bottleneck_channels: int
    attn_blocks: Tuple[int, ...]
    num_heads: int
    ffn_mult: float = 2.0


PRESETS: Dict[str, ModelPreset] = {
    "tiny": ModelPreset(
        name="tiny",
        num_blocks=4,
        channels=64,
        bottleneck_channels=32,
        attn_blocks=(1, 3),
        num_heads=4,
        ffn_mult=2.0,
    ),
    "small": ModelPreset(
        name="small",
        num_blocks=6,
        channels=128,
        bottleneck_channels=64,
        attn_blocks=(1, 3, 5),
        num_heads=4,
        ffn_mult=2.0,
    ),
    "main": ModelPreset(
        name="main",
        num_blocks=8,
        channels=192,
        bottleneck_channels=96,
        attn_blocks=(1, 3, 5, 7),
        num_heads=6,
        ffn_mult=2.0,
    ),
    "large": ModelPreset(
        name="large",
        num_blocks=10,
        channels=256,
        bottleneck_channels=128,
        attn_blocks=(1, 3, 5, 7, 9),
        num_heads=8,
        ffn_mult=2.0,
    ),
}


class MaskedRMSNorm2d(nn.Module):
    """Channel-wise RMSNorm over (B, C, H, W), optionally zeroing masked-out cells."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=1, keepdim=True) + self.eps)
        out = (x_f * rms * self.weight.float()).to(dtype=x.dtype)
        return out * mask if mask is not None else out


def masked_global_pool(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """KataGo-style masked global pooling: [mean, scaled_mean, max] -> (B, 3*C)."""
    x_f = x.float()
    if mask is None:
        _, _, h, w = x_f.shape
        mean = x_f.mean(dim=(2, 3))
        scale = (math.sqrt(float(h * w)) - 14.0) / 10.0
        scaled_mean = mean * scale
        max_val = x_f.amax(dim=(2, 3))
        return torch.cat([mean, scaled_mean, max_val], dim=1).to(dtype=x.dtype)

    mask_f = mask.float()
    area = mask_f.sum(dim=(2, 3), keepdim=False).clamp(min=1.0)
    x_masked = x_f * mask_f
    mean = x_masked.sum(dim=(2, 3)) / area
    scale = (torch.sqrt(area) - 14.0) / 10.0
    scaled_mean = mean * scale
    x_for_max = x_masked.masked_fill(mask_f < 0.5, -1e4)
    max_val = x_for_max.amax(dim=(2, 3))
    return torch.cat([mean, scaled_mean, max_val], dim=1).to(dtype=x.dtype)


class GlobalPoolBias(nn.Module):
    """Broadcasts global pooled features back to spatial trunk."""

    def __init__(self, trunk_channels: int, target_channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(trunk_channels * 3, target_channels, bias=False)

    def forward(self, x_trunk: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooled = masked_global_pool(x_trunk, mask)
        bias = self.fc(pooled).unsqueeze(-1).unsqueeze(-1)
        return bias * mask if mask is not None else bias


class NBTConvBlock(nn.Module):
    """KataGo Nested Bottleneck Conv Block (1x1 -> 3x3 -> [GlobalPool] -> 3x3 -> 1x1)."""

    def __init__(self, channels: int, bottleneck: int, use_global_pool: bool = True) -> None:
        super().__init__()
        self.norm = MaskedRMSNorm2d(channels)
        self.in_proj = nn.Conv2d(channels, bottleneck, kernel_size=1, bias=False)
        self.conv1 = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, bias=False)
        self.out_proj = nn.Conv2d(bottleneck, channels, kernel_size=1, bias=False)
        self.gpool = GlobalPoolBias(bottleneck, bottleneck) if use_global_pool else None

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x, mask)
        h = F.silu(self.in_proj(h))
        if mask is not None:
            h = h * mask
        h = F.silu(self.conv1(h))
        if mask is not None:
            h = h * mask
        if self.gpool is not None:
            h = h + self.gpool(h, mask)
        h = F.silu(self.conv2(h))
        if mask is not None:
            h = h * mask
        h = self.out_proj(h)
        if mask is not None:
            h = h * mask
        return x + h


def _build_2d_rope_cos_sin(
    h: int,
    w: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 100.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 2D RoPE cos/sin tables of shape (1, 1, H*W, head_dim)."""
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    quarter = head_dim // 4
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, quarter, device=device, dtype=torch.float32) / quarter)
    )
    rows = torch.arange(h, device=device, dtype=torch.float32)
    cols = torch.arange(w, device=device, dtype=torch.float32)

    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")  # (H, W)
    flat_r = grid_r.reshape(-1)  # (HW,)
    flat_c = grid_c.reshape(-1)  # (HW,)

    angles_r = flat_r[:, None] * inv_freq[None, :]  # (HW, quarter)
    angles_c = flat_c[:, None] * inv_freq[None, :]  # (HW, quarter)
    # Concatenate [r_freqs, r_freqs, c_freqs, c_freqs] -> (HW, head_dim)
    angles = torch.cat([angles_r, angles_r, angles_c, angles_c], dim=-1)
    cos = torch.cos(angles).to(dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, HW, head_dim)
    sin = torch.sin(angles).to(dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D RoPE to x of shape (B, num_heads, HW, head_dim)."""
    d = x.shape[-1]
    half = d // 2
    x_r = x[..., :half]
    x_c = x[..., half:]

    qr = half // 2
    x_r_rot = torch.cat([-x_r[..., qr:], x_r[..., :qr]], dim=-1)
    x_c_rot = torch.cat([-x_c[..., qr:], x_c[..., :qr]], dim=-1)
    x_rot = torch.cat([x_r_rot, x_c_rot], dim=-1)
    return x * cos + x_rot * sin


class RoPE2DAttentionBlock(nn.Module):
    """Pre-norm 2D-RoPE Multi-Head Self-Attention + SwiGLU FFN with spatial mask."""

    def __init__(self, channels: int, num_heads: int, ffn_mult: float = 2.0) -> None:
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"

        self.norm1 = MaskedRMSNorm2d(channels)
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels, bias=False)

        hidden = int(round(channels * ffn_mult / 16.0)) * 16
        self.norm2 = MaskedRMSNorm2d(channels)
        self.w_gate_up = nn.Linear(channels, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, channels, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        hw = h * w

        # Self-attention
        xn = self.norm1(x, mask).permute(0, 2, 3, 1).reshape(b, hw, c)
        qkv = self.qkv(xn).reshape(b, hw, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, HW, nh, hd)
        q = q.transpose(1, 2)  # (B, nh, HW, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_2d_rope(q, rope_cos, rope_sin)
        k = _apply_2d_rope(k, rope_cos, rope_sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(b, hw, c)
        attn_out = self.proj(attn_out).reshape(b, h, w, c).permute(0, 3, 1, 2)
        x = x + (attn_out * mask if mask is not None else attn_out)

        # SwiGLU FFN
        fn = self.norm2(x, mask).permute(0, 2, 3, 1).reshape(b, hw, c)
        gate, up = self.w_gate_up(fn).chunk(2, dim=-1)
        f_out = self.w_down(F.silu(gate) * up)
        f_out = f_out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + (f_out * mask if mask is not None else f_out)


class CaptureGomokuNet(nn.Module):
    """KataGo-inspired Hybrid NBT + 2D-RoPE Transformer supporting variable board sizes and reserves."""

    def __init__(self, preset: str = "main") -> None:
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}', expected one of {list(PRESETS)}")
        cfg = PRESETS[preset]
        self.cfg = cfg
        c = cfg.channels
        bc = cfg.bottleneck_channels
        attn_set: Set[int] = set(cfg.attn_blocks)

        self.spatial_stem = nn.Conv2d(NUM_SPATIAL_CHANNELS, c, kernel_size=3, padding=1, bias=False)
        self.global_stem = nn.Sequential(
            nn.Linear(NUM_GLOBAL_FEATURES, c),
            nn.SiLU(),
            nn.Linear(c, c),
        )

        self.blocks = nn.ModuleList()
        self.block_is_attn = []
        for idx in range(cfg.num_blocks):
            if idx in attn_set:
                self.blocks.append(RoPE2DAttentionBlock(c, cfg.num_heads, cfg.ffn_mult))
                self.block_is_attn.append(True)
            else:
                use_gp = (idx % 2 == 0)
                self.blocks.append(NBTConvBlock(c, bc, use_global_pool=use_gp))
                self.block_is_attn.append(False)

        self.trunk_norm = MaskedRMSNorm2d(c)

        # Policy heads (spatial)
        self.place_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(c // 2, 1, kernel_size=1, bias=True),
        )
        self.remove_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(c // 2, 1, kernel_size=1, bias=True),
        )
        # KataGo-style auxiliary spatial heads (training-only; zero inference cost in infer_mcts)
        self.opp_place_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(c // 2, 1, kernel_size=1, bias=True),
        )
        self.spatial_aux_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(c // 2, 1, kernel_size=1, bias=True),
        )

        # Global conditioning vector for non-spatial heads
        self.global_head_mlp = nn.Sequential(
            nn.Linear(NUM_GLOBAL_FEATURES, c),
            nn.SiLU(),
        )

        # Line selection head: local feature at last_place_idx + pooled trunk + global
        self.line_head = nn.Sequential(
            nn.Linear(c * 5, c),
            nn.SiLU(),
            nn.Linear(c, NUM_LINE_ACTIONS),
        )

        # Value & auxiliary heads
        self.value_head = nn.Sequential(
            nn.Linear(c * 4, c),
            nn.SiLU(),
            nn.Linear(c, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(c * 4, c),
            nn.SiLU(),
            nn.Linear(c, 3),
        )

        cos19, sin19 = _build_2d_rope_cos_sin(
            19, 19, c // cfg.num_heads, torch.device("cpu"), torch.float32
        )
        head_dim = c // cfg.num_heads
        self.register_buffer(
            "rope_cos_full",
            cos19.reshape(1, 1, 19, 19, head_dim),
            persistent=False,
        )
        self.register_buffer(
            "rope_sin_full",
            sin19.reshape(1, 1, 19, 19, head_dim),
            persistent=False,
        )

    def _get_rope(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if h <= 19 and w <= 19:
            head_dim = self.cfg.channels // self.cfg.num_heads
            cos = self.rope_cos_full[:, :, :h, :w, :].reshape(1, 1, h * w, head_dim)
            sin = self.rope_sin_full[:, :, :h, :w, :].reshape(1, 1, h * w, head_dim)
            if cos.dtype != dtype:
                cos = cos.to(dtype=dtype)
                sin = sin.to(dtype=dtype)
            return cos, sin
        head_dim = self.cfg.channels // self.cfg.num_heads
        return _build_2d_rope_cos_sin(h, w, head_dim, device, dtype)

    def forward(
        self,
        spatial: torch.Tensor,
        global_feats: torch.Tensor,
        board_mask: Optional[torch.Tensor] = None,
        last_place_idx: Optional[torch.Tensor] = None,
        include_train_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            spatial: (B, 14, H, W)
            global_feats: (B, 24)
            board_mask: (B, 1, H, W) float {0, 1}, optional (defaults to all-1s)
            last_place_idx: (B,) long flat indices in [0, H*W), optional (-1 treated as 0)
        """
        b, _, h, w = spatial.shape
        if board_mask is not None:
            x = self.spatial_stem(spatial * board_mask.to(dtype=spatial.dtype))
            # Match autocast trunk dtype (fp16/bf16) so downstream mask multiplications never upcast to fp32
            board_mask = board_mask.to(dtype=x.dtype)
            g_bias = self.global_stem(global_feats).unsqueeze(-1).unsqueeze(-1)
            x = F.silu(x + g_bias) * board_mask
            attn_mask: Optional[torch.Tensor] = (board_mask.reshape(b, 1, 1, h * w) > 0.5)
        else:
            x = self.spatial_stem(spatial)
            g_bias = self.global_stem(global_feats).unsqueeze(-1).unsqueeze(-1)
            x = F.silu(x + g_bias)
            attn_mask = None

        rope_cos, rope_sin = self._get_rope(h, w, x.device, x.dtype)

        for block, is_attn in zip(self.blocks, self.block_is_attn):
            if is_attn:
                x = block(x, board_mask, rope_cos, rope_sin, attn_mask)
            else:
                x = block(x, board_mask)

        trunk = self.trunk_norm(x, board_mask)

        # Spatial heads
        place_logits = self.place_head(trunk).reshape(b, h * w)
        remove_logits = self.remove_head(trunk).reshape(b, h * w)

        # Global pooled trunk + global features
        pooled = masked_global_pool(trunk, board_mask)  # (B, 3*C)
        g_emb = self.global_head_mlp(global_feats)  # (B, C)
        gv = torch.cat([pooled, g_emb], dim=1)  # (B, 4*C)

        value_logit = self.value_head(gv).squeeze(-1)  # (B,)
        aux_pred = self.aux_head(gv)  # (B, 3)

        # Line head: gather trunk feature at last_place_idx
        trunk_flat = trunk.reshape(b, self.cfg.channels, h * w)
        if last_place_idx is None:
            anchor = torch.zeros((b, self.cfg.channels), device=x.device, dtype=x.dtype)
        else:
            valid_anchor = (last_place_idx >= 0).to(dtype=x.dtype).unsqueeze(-1)
            safe_idx = last_place_idx.clamp(min=0, max=h * w - 1)
            gather_idx = safe_idx.view(b, 1, 1).expand(b, self.cfg.channels, 1)
            anchor = trunk_flat.gather(2, gather_idx).squeeze(-1) * valid_anchor

        line_logits = self.line_head(torch.cat([gv, anchor], dim=1))  # (B, 20)

        out: Dict[str, torch.Tensor] = {
            "place_logits": place_logits,
            "remove_logits": remove_logits,
            "line_logits": line_logits,
            "value_logit": value_logit,
            "aux_pred": aux_pred,
        }
        if include_train_aux:
            out["opp_place_logits"] = self.opp_place_head(trunk).reshape(b, h * w)
            out["spatial_aux"] = self.spatial_aux_head(trunk).squeeze(1)  # (B, H, W)
        return out

    @torch.inference_mode()
    def infer_mcts(
        self,
        spatial: torch.Tensor,
        global_feats: torch.Tensor,
        phases: torch.Tensor,
        last_place_idx: torch.Tensor,
        board_mask: Optional[torch.Tensor] = None,
        score_utility_weight: float = 0.15,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return unified policy logits (B, H*W + 20) and utility values in [-1, 1] (B,)."""
        out = self.forward(
            spatial,
            global_feats,
            board_mask=board_mask,
            last_place_idx=last_place_idx,
            include_train_aux=False,
        )
        b = spatial.shape[0]
        hw = spatial.shape[2] * spatial.shape[3]
        policy = torch.full(
            (b, hw + NUM_LINE_ACTIONS),
            -1e4,
            device=spatial.device,
            dtype=torch.float32,
        )

        is_place = (phases == PHASE_PLACE).unsqueeze(-1)
        is_remove = (phases == PHASE_REMOVE).unsqueeze(-1)
        is_line = (phases == PHASE_CHOOSE_LINE).unsqueeze(-1)

        spatial_logits = torch.where(
            is_place,
            out["place_logits"].float(),
            torch.where(is_remove, out["remove_logits"].float(), policy[:, :hw]),
        )
        policy[:, :hw] = spatial_logits
        policy[:, hw:] = torch.where(is_line, out["line_logits"].float(), policy[:, hw:])

        win_val = 2.0 * torch.sigmoid(out["value_logit"].float()) - 1.0
        if score_utility_weight > 0.0:
            # Monotonic static score utility: aux_pred[:, 0] predicts final (my_tot - opp_tot) / 20.
            # Never subtract leaf cur_score here (that would penalize immediate captures at fixed pred_score).
            pred_score = out["aux_pred"][:, 0].float()
            score_util = torch.tanh(pred_score / 0.75)
            values = ((1.0 - score_utility_weight) * win_val + score_utility_weight * score_util).clamp(-1.0, 1.0)
        else:
            values = win_val
        return policy, values
