"""Export the 10-model CaptureGomoku ladder to browser-compatible FP16-weight-stored ONNX."""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from capture_gomoku.model import CaptureGomokuNet  # noqa: E402

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError as exc:  # pragma: no cover
    raise SystemExit("onnx package is required: pip install onnx") from exc


class OnnxExportWrapper(nn.Module):
    """Pure-tensor export wrapper matching CaptureGomokuNet.forward() with zero If nodes."""

    def __init__(self, net: CaptureGomokuNet) -> None:
        super().__init__()
        self.net = net
        self.cfg = net.cfg
        self.num_heads = net.cfg.num_heads
        self.head_dim = net.cfg.channels // net.cfg.num_heads

    @staticmethod
    def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=1, keepdim=True) + eps)
        return (x_f * rms * weight.float()).to(dtype=x.dtype)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        mean = x_f.mean(dim=(2, 3))
        area = torch.ones_like(x_f[:, :1, :, :]).sum(dim=(2, 3))  # (B, 1) dynamic H*W
        scale = (torch.sqrt(area) - 14.0) / 10.0
        scaled_mean = mean * scale
        max_val = x_f.amax(dim=(2, 3))
        return torch.cat([mean, scaled_mean, max_val], dim=1).to(dtype=x.dtype)

    def _nbt(self, blk, x: torch.Tensor) -> torch.Tensor:
        h = self._norm(x, blk.norm.weight, blk.norm.eps)
        h = F.silu(blk.in_proj(h))
        h = F.silu(blk.conv1(h))
        if blk.gpool is not None:
            pooled = self._pool(h)
            bias = blk.gpool.fc(pooled).unsqueeze(-1).unsqueeze(-1)
            h = h + bias
        h = F.silu(blk.conv2(h))
        h = blk.out_proj(h)
        return x + h

    def _attn(self, blk, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hw = h * w
        xn = self._norm(x, blk.norm1.weight, blk.norm1.eps).permute(0, 2, 3, 1).reshape(b, hw, c)
        qkv = blk.qkv(xn).reshape(b, hw, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply 2D RoPE
        half = self.head_dim // 2
        qr = half // 2
        q_r, q_c = q[..., :half], q[..., half:]
        q_rot = torch.cat([torch.cat([-q_r[..., qr:], q_r[..., :qr]], dim=-1), torch.cat([-q_c[..., qr:], q_c[..., :qr]], dim=-1)], dim=-1)
        q = q * rope_cos + q_rot * rope_sin

        k_r, k_c = k[..., :half], k[..., half:]
        k_rot = torch.cat([torch.cat([-k_r[..., qr:], k_r[..., :qr]], dim=-1), torch.cat([-k_c[..., qr:], k_c[..., :qr]], dim=-1)], dim=-1)
        k = k * rope_cos + k_rot * rope_sin

        # Explicit scaled dot-product attention (no If nodes, WebGPU/WASM friendly)
        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v)
        attn_out = attn_out.transpose(1, 2).reshape(b, hw, c)
        attn_out = blk.proj(attn_out).reshape(b, h, w, c).permute(0, 3, 1, 2)
        x = x + attn_out

        fn = self._norm(x, blk.norm2.weight, blk.norm2.eps).permute(0, 2, 3, 1).reshape(b, hw, c)
        gate, up = blk.w_gate_up(fn).chunk(2, dim=-1)
        f_out = blk.w_down(F.silu(gate) * up)
        f_out = f_out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + f_out

    def forward(
        self,
        spatial: torch.Tensor,
        global_feats: torch.Tensor,
        last_place_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        b, _, h, w = spatial.shape
        x = self.net.spatial_stem(spatial)
        g_bias = self.net.global_stem(global_feats).unsqueeze(-1).unsqueeze(-1)
        x = F.silu(x + g_bias)

        rope_cos = self.net.rope_cos_full[:, :, :h, :w, :].reshape(1, 1, h * w, self.head_dim)
        rope_sin = self.net.rope_sin_full[:, :, :h, :w, :].reshape(1, 1, h * w, self.head_dim)

        for block, is_attn in zip(self.net.blocks, self.net.block_is_attn):
            if is_attn:
                x = self._attn(block, x, rope_cos, rope_sin)
            else:
                x = self._nbt(block, x)

        trunk = self._norm(x, self.net.trunk_norm.weight, self.net.trunk_norm.eps)

        place_logits = self.net.place_head(trunk).reshape(b, h * w)
        remove_logits = self.net.remove_head(trunk).reshape(b, h * w)

        pooled = self._pool(trunk)
        g_emb = self.net.global_head_mlp(global_feats)
        gv = torch.cat([pooled, g_emb], dim=1)

        value_logit = self.net.value_head(gv).reshape(b)
        aux_pred = self.net.aux_head(gv)

        # Line head: gather trunk feature at last_place_idx (int32 input cast to int64)
        lp64 = last_place_idx.to(dtype=torch.int64)
        trunk_flat = trunk.reshape(b, self.cfg.channels, h * w)
        valid_anchor = (lp64 + 1).clamp(min=0, max=1).to(dtype=x.dtype).unsqueeze(-1)
        safe_idx = lp64.clamp(min=0, max=h * w - 1)
        gather_idx = safe_idx.view(b, 1, 1).expand(b, self.cfg.channels, 1)
        anchor = trunk_flat.gather(2, gather_idx).reshape(b, self.cfg.channels) * valid_anchor
        line_logits = self.net.line_head(torch.cat([gv, anchor], dim=1))

        opp_place_logits = self.net.opp_place_head(trunk).reshape(b, h * w)
        spatial_aux = self.net.spatial_aux_head(trunk).reshape(b, h, w)

        return (
            place_logits,
            remove_logits,
            line_logits,
            value_logit,
            aux_pred,
            opp_place_logits,
            spatial_aux,
        )


def compress_initializers_to_fp16(model: onnx.ModelProto, min_elems: int = 64) -> None:
    """Store float32 initializers with >= min_elems as float16 + Cast(to=FLOAT)."""
    cast_nodes: List[onnx.NodeProto] = []
    new_inits: List[onnx.TensorProto] = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems:
                fp16_name = init.name + "__fp16"
                arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT)
                )
                continue
        new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    existing_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes + existing_nodes)


def verify_wrapper_matches_pytorch(net: CaptureGomokuNet, wrapper: OnnxExportWrapper) -> None:
    torch.manual_seed(123)
    for board_n in (15, 9):
        b = 2
        sp = torch.randn(b, 14, board_n, board_n)
        gf = torch.randn(b, 24)
        lp = torch.tensor([-1, board_n * board_n // 2], dtype=torch.int32)
        with torch.inference_mode():
            ref = net(sp, gf, board_mask=None, last_place_idx=lp.to(torch.int64), include_train_aux=True)
            got = wrapper(sp, gf, lp)
        ref_tensors = (
            ref["place_logits"],
            ref["remove_logits"],
            ref["line_logits"],
            ref["value_logit"],
            ref["aux_pred"],
            ref["opp_place_logits"],
            ref["spatial_aux"],
        )
        names = (
            "place_logits",
            "remove_logits",
            "line_logits",
            "value_logit",
            "aux_pred",
            "opp_place_logits",
            "spatial_aux",
        )
        for name, r, g in zip(names, ref_tensors, got):
            diff = float((r - g).abs().max().item())
            if diff > 1e-4:
                raise AssertionError(f"Wrapper mismatch on {board_n}x{board_n} {name}: max_diff={diff}")


def export_one(meta: Dict, models_dir: Path, out_dir: Path) -> Dict:
    model_id = meta["id"]
    pt_path = models_dir / meta["file"]
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema_model", ckpt.get("model")) if isinstance(ckpt, dict) else ckpt
    net = CaptureGomokuNet("main")
    net.load_state_dict(sd, strict=False)
    net.eval()
    wrapper = OnnxExportWrapper(net).eval()

    verify_wrapper_matches_pytorch(net, wrapper)

    onnx_name = f"{model_id}.onnx"
    out_path = out_dir / onnx_name
    sp = torch.randn(2, 14, 15, 15)
    gf = torch.randn(2, 24)
    lp = torch.tensor([-1, 112], dtype=torch.int32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (sp, gf, lp),
            str(out_path),
            input_names=["spatial", "global_feats", "last_place_idx"],
            output_names=[
                "place_logits",
                "remove_logits",
                "line_logits",
                "value_logit",
                "aux_pred",
                "opp_place_logits",
                "spatial_aux",
            ],
            dynamic_axes={
                "spatial": {0: "B", 2: "H", 3: "W"},
                "global_feats": {0: "B"},
                "last_place_idx": {0: "B"},
                "place_logits": {0: "B", 1: "HW"},
                "remove_logits": {0: "B", 1: "HW"},
                "line_logits": {0: "B"},
                "value_logit": {0: "B"},
                "aux_pred": {0: "B"},
                "opp_place_logits": {0: "B", 1: "HW"},
                "spatial_aux": {0: "B", 1: "H", 2: "W"},
            },
            opset_version=17,
            dynamo=False,
        )

    m = onnx.load(str(out_path))
    if_nodes = [n.name for n in m.graph.node if n.op_type == "If"]
    if if_nodes:
        raise AssertionError(f"{model_id} has unexpected If nodes: {if_nodes}")
    compress_initializers_to_fp16(m, min_elems=64)
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    out_meta = dict(meta)
    out_meta["onnx_file"] = onnx_name
    out_meta["onnx_size_mb"] = size_mb
    print(f"[OK] {model_id}: {onnx_name} ({size_mb:.2f} MB)", flush=True)
    return out_meta


def main() -> None:
    models_dir = ROOT_DIR / "models"
    out_dir = ROOT_DIR / "models_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((models_dir / "manifest.json").read_text(encoding="utf-8"))
    out_manifest: List[Dict] = []
    total_mb = 0.0
    for meta in manifest:
        out_meta = export_one(meta, models_dir, out_dir)
        out_manifest.append(out_meta)
        total_mb += out_meta["onnx_size_mb"]
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(out_manifest)} ONNX models, total {total_mb:.2f} MB -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
