"""Stage or deploy the dashboard, Studio and the theory reader on GitHub Pages."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "docs"
UI_DIR = ROOT_DIR / "capture_gomoku" / "studio_ui"
ONNX_DIR = ROOT_DIR / "models_onnx"
THEORY_HTML = ROOT_DIR / "research" / "capture_theory" / "study.html"


def _asset_version() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        ver = res.stdout.strip()
        if ver:
            return ver
    except Exception:
        pass
    import time
    return str(int(time.time()))


def build_studio_index(src_html: Path, dst_html: Path) -> None:
    ver = _asset_version()
    html = src_html.read_text(encoding="utf-8")
    html = html.replace('href="/static/style.css"', f'href="./style.css?v={ver}"')
    html = html.replace('<script src="/static/app.js"></script>',
                        f'<script>window.STUDIO_CONFIG = {{ mode: "static", build: "{ver}", modelsUrl: "./models/manifest.json", replaysUrl: "../data/games.json", modelsBase: "./models/", dashboardUrl: "../", workerUrl: "./engine_worker.js?v={ver}" }};</script>\n  <script src="./app.js?v={ver}"></script>')
    dst_html.write_text(html, encoding="utf-8")


def populate_theory(site_dir: Path) -> None:
    # The prebuilt reader has no runtime model or Python dependencies.
    target = site_dir / "theory"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(THEORY_HTML, target / "index.html")


def populate_site(site_dir: Path, data_dir: Path | None = None) -> None:
    if not (ONNX_DIR / "manifest.json").exists():
        raise FileNotFoundError(f"Missing ONNX models in {ONNX_DIR}; run scripts/export_onnx_models.py first")

    # 1. Dashboard root files (index.html, app.js, style.css, .nojekyll)
    site_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOCS_DIR / "index.html", site_dir / "index.html")
    shutil.copy2(DOCS_DIR / "app.js", site_dir / "app.js")
    shutil.copy2(DOCS_DIR / "style.css", site_dir / "style.css")
    populate_theory(site_dir)
    nojekyll = DOCS_DIR / ".nojekyll"
    if nojekyll.exists():
        shutil.copy2(nojekyll, site_dir / ".nojekyll")
    else:
        (site_dir / ".nojekyll").write_text("", encoding="utf-8")

    if data_dir is not None and data_dir.exists():
        dst_data = site_dir / "data"
        dst_data.mkdir(parents=True, exist_ok=True)
        for f in data_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, dst_data / f.name)

    # 2. Studio static app under studio/
    studio_dir = site_dir / "studio"
    studio_dir.mkdir(parents=True, exist_ok=True)
    build_studio_index(UI_DIR / "index.html", studio_dir / "index.html")
    for name in ("style.css", "app.js", "engine_worker.js"):
        shutil.copy2(UI_DIR / name, studio_dir / name)

    # 3. ONNX models under studio/models/
    models_dst = studio_dir / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ONNX_DIR / "manifest.json", models_dst / "manifest.json")
    for onnx_file in sorted(ONNX_DIR.glob("*.onnx")):
        shutil.copy2(onnx_file, models_dst / onnx_file.name)


def stage_from_origin_gh_pages(stage_dir: Path) -> None:
    """Build a complete local static snapshot including origin/gh-pages data/*.json."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    ls_res = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "origin/gh-pages", "data"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    for rel in ls_res.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        out_path = stage_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(
            ["git", "show", f"origin/gh-pages:{rel}"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            check=True,
        )
        out_path.write_bytes(blob.stdout)
    populate_site(stage_dir, data_dir=None)


def push_to_gh_pages(commit_msg: str) -> None:
    worktree_dir = Path(tempfile.mkdtemp(prefix="cg_gh_pages_"))
    try:
        subprocess.run(["git", "fetch", "origin", "gh-pages"], cwd=str(ROOT_DIR), check=True)
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree_dir), "origin/gh-pages"],
            cwd=str(ROOT_DIR),
            check=True,
        )
        populate_site(worktree_dir)
        subprocess.run(["git", "add", "-A"], cwd=str(worktree_dir), check=True)
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(worktree_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        if not status.stdout.strip():
            print("gh-pages already up to date; nothing to commit.")
            return
        subprocess.run(["git", "commit", "-m", commit_msg], cwd=str(worktree_dir), check=True)
        subprocess.run(["git", "push", "origin", "HEAD:gh-pages"], cwd=str(worktree_dir), check=True)
        print(f"Pushed gh-pages update: {commit_msg}")
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_dir)],
            cwd=str(ROOT_DIR),
            check=False,
        )
        shutil.rmtree(worktree_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage or deploy CaptureGomoku Studio to gh-pages")
    parser.add_argument("--stage-dir", type=str, default="", help="Build local static snapshot into this directory")
    parser.add_argument("--push", action="store_true", help="Commit and push static site to origin/gh-pages")
    parser.add_argument("--message", type=str, default="Deploy CaptureGomoku Studio (10-model ONNX WebGPU/WASM) to GitHub Pages")
    args = parser.parse_args()

    if args.stage_dir:
        stage_dir = Path(args.stage_dir)
        stage_from_origin_gh_pages(stage_dir)
        print(f"Staged static site to {stage_dir}")

    if args.push:
        push_to_gh_pages(args.message)

    if not args.stage_dir and not args.push:
        parser.print_help()


if __name__ == "__main__":
    main()
