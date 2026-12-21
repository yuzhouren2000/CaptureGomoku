"""Download and verify the 10-model ladder (weakest Lv.1 -> strongest Lv.10) for local Studio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from capture_gomoku.model import CaptureGomokuNet

MODELS_DIR = REPO_ROOT / "models"
RELEASE_BASE = "https://github.com/yuzhouren2000/CaptureGomoku/releases/download"
PROXY_URL = "http://127.0.0.1:7897"

LADDER: List[Dict[str, Any]] = [
    {
        "id": "lv01",
        "level": 1,
        "name": "Lv.1 初生随机网",
        "short_name": "Lv.1",
        "elo": 0.0,
        "run": "main_v2",
        "iter": 0,
        "asset": "run-main_v2/anchor_iter_0000.pt",
        "file": "lv01_v2_iter000.pt",
        "extract_ema": False,
        "desc": "未训练随机权重基准",
    },
    {
        "id": "lv02",
        "level": 2,
        "name": "Lv.2 萌芽期",
        "short_name": "Lv.2",
        "elo": 552.1,
        "run": "main_v2",
        "iter": 5,
        "asset": "run-main_v2/anchor_iter_0005.pt",
        "file": "lv02_v2_iter005.pt",
        "extract_ema": False,
        "desc": "初学连五与基础收子",
    },
    {
        "id": "lv03",
        "level": 3,
        "name": "Lv.3 入门期",
        "short_name": "Lv.3",
        "elo": 1104.2,
        "run": "main_v2",
        "iter": 15,
        "asset": "run-main_v2/anchor_iter_0015.pt",
        "file": "lv03_v2_iter015.pt",
        "extract_ema": False,
        "desc": "开始稳定压制启发式",
    },
    {
        "id": "lv04",
        "level": 4,
        "name": "Lv.4 初级",
        "short_name": "Lv.4",
        "elo": 1405.5,
        "run": "main_v2",
        "iter": 25,
        "asset": "run-main_v2/anchor_iter_0025.pt",
        "file": "lv04_v2_iter025.pt",
        "extract_ema": False,
        "desc": "掌握连击与基本防守",
    },
    {
        "id": "lv05",
        "level": 5,
        "name": "Lv.5 中初级",
        "short_name": "Lv.5",
        "elo": 1475.9,
        "run": "main_v2",
        "iter": 55,
        "asset": "run-main_v2/anchor_iter_0055.pt",
        "file": "lv05_v2_iter055.pt",
        "extract_ema": False,
        "desc": "多尺寸均衡对弈",
    },
    {
        "id": "lv06",
        "level": 6,
        "name": "Lv.6 中级",
        "short_name": "Lv.6",
        "elo": 1546.3,
        "run": "main_v2",
        "iter": 70,
        "asset": "run-main_v2/anchor_iter_0070.pt",
        "file": "lv06_v2_iter070.pt",
        "extract_ema": False,
        "desc": "储备管理意识成型",
    },
    {
        "id": "lv07",
        "level": 7,
        "name": "Lv.7 中高级",
        "short_name": "Lv.7",
        "elo": 1787.1,
        "run": "main_v2",
        "iter": 85,
        "asset": "run-main_v2/anchor_iter_0085.pt",
        "file": "lv07_v2_iter085.pt",
        "extract_ema": False,
        "desc": "中盘攻防转换成熟",
    },
    {
        "id": "lv08",
        "level": 8,
        "name": "Lv.8 高级 (v2巅峰)",
        "short_name": "Lv.8",
        "elo": 2048.3,
        "run": "main_v2",
        "iter": 115,
        "asset": "run-main_v2/anchor_iter_0115.pt",
        "file": "lv08_v2_iter115.pt",
        "extract_ema": False,
        "desc": "v2 历史最强节点",
    },
    {
        "id": "lv09",
        "level": 9,
        "name": "Lv.9 专家 (v3最佳)",
        "short_name": "Lv.9",
        "elo": 2420.3,
        "run": "main_v3",
        "iter": 144,
        "asset": "run-main_v3/best.pt",
        "file": "lv09_v3_best.pt",
        "extract_ema": False,
        "desc": "带空间归属与对手预测头",
    },
    {
        "id": "lv10",
        "level": 10,
        "name": "Lv.10 大师 (v4精调最强)",
        "short_name": "Lv.10",
        "elo": 3476.3,
        "run": "main_v4",
        "iter": 220,
        "asset": "run-main_v4/latest.pt",
        "file": "lv10_v4_iter220.pt",
        "extract_ema": True,
        "desc": "v4 深搜精调最强版 (+1056 over v3)",
    },
]


def _download_file(url: str, dest: Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    attempts = [
        ["curl.exe", "-fSL", "--retry", "2", "-m", "180", "-x", PROXY_URL, "-o", str(part), url],
        ["curl.exe", "-fSL", "--retry", "2", "-m", "180", "--noproxy", "*", "-o", str(part), url],
    ]
    last_err = ""
    for cmd in attempts:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if res.returncode == 0 and part.exists() and part.stat().st_size > 1000:
                if dest.exists():
                    dest.unlink()
                part.replace(dest)
                return
            last_err = f"rc={res.returncode} stderr={res.stderr.strip()[:200]}"
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _load_and_verify(path: Path, extract_ema: bool = False) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if extract_ema and isinstance(ckpt, dict) and "ema_model" in ckpt:
        sd = ckpt["ema_model"]
        slim = {
            "model": sd,
            "preset": ckpt.get("preset", "main"),
            "iteration": int(ckpt.get("iteration", 0)),
        }
        tmp_slim = path.with_suffix(".slim.pt")
        torch.save(slim, tmp_slim)
        tmp_slim.replace(path)
        ckpt = slim
    if not isinstance(ckpt, dict) or ("model" not in ckpt and "ema_model" not in ckpt):
        raise RuntimeError(f"Unexpected checkpoint structure in {path}")
    sd = ckpt.get("ema_model", ckpt.get("model"))
    has_ownership = "spatial_aux_head.0.weight" in sd
    has_opp_policy = "opp_place_head.0.weight" in sd

    net = CaptureGomokuNet("main")
    missing, unexpected = net.load_state_dict(sd, strict=False)
    allowed_missing = {"opp_place_head.0.weight", "opp_place_head.2.weight", "opp_place_head.2.bias", "spatial_aux_head.0.weight", "spatial_aux_head.2.weight", "spatial_aux_head.2.bias"}
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"State dict mismatch in {path}: missing={bad_missing[:5]} unexpected={unexpected[:5]}")

    return {
        "has_ownership": bool(has_ownership),
        "has_opp_policy": bool(has_opp_policy),
        "ckpt_iter": int(ckpt.get("iteration", 0)),
        "n_params": int(sum(p.numel() for p in net.parameters())),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []
    for item in LADDER:
        dest = MODELS_DIR / item["file"]
        url = f"{RELEASE_BASE}/{item['asset']}"
        print(f"[{item['id']}] {item['name']} <- {item['asset']} ...", flush=True)
        if not dest.exists() or dest.stat().st_size < 1000:
            _download_file(url, dest)
        info = _load_and_verify(dest, extract_ema=bool(item["extract_ema"]))
        meta = {
            "id": item["id"],
            "level": item["level"],
            "name": item["name"],
            "short_name": item["short_name"],
            "elo": item["elo"],
            "run": item["run"],
            "iter": item["iter"],
            "desc": item["desc"],
            "file": item["file"],
            "size_mb": round(dest.stat().st_size / 1e6, 2),
            **info,
        }
        manifest.append(meta)
        print(
            f"  OK -> {dest.name} ({meta['size_mb']:.2f} MB) "
            f"ownership={info['has_ownership']} opp_policy={info['has_opp_policy']} params={info['n_params']}",
            flush=True,
        )

    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {manifest_path} with {len(manifest)} models.")


if __name__ == "__main__":
    main()
