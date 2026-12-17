"""Zero-click checkpoint, replay, and metrics persistence via Private GitHub Releases & log branch."""

from __future__ import annotations

import base64
import json
import tarfile
import urllib.error
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _api_request(
    url: str,
    token: str,
    method: str = "GET",
    json_body: Optional[dict] = None,
    raw_bytes: Optional[bytes] = None,
    content_type: str = "application/json",
    timeout: int = 120,
) -> tuple[int, bytes]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "CaptureGomoku-Sync",
    }
    data: Optional[bytes] = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw_bytes is not None:
        data = raw_bytes
        headers["Content-Type"] = content_type

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


def ensure_release(repo: str, tag: str, token: str) -> Dict[str, object]:
    """Get or create a GitHub Release for `tag` on `repo`."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    status, body = _api_request(url, token, method="GET")
    if status == 200:
        return json.loads(body.decode("utf-8"))
    if status != 404:
        raise RuntimeError(f"GitHub release lookup failed ({status}): {body.decode('utf-8', 'ignore')}")

    create_url = f"https://api.github.com/repos/{repo}/releases"
    payload = {
        "tag_name": tag,
        "name": tag,
        "body": f"Automated checkpoints & replay snapshots for {tag}",
        "draft": False,
        "prerelease": False,
    }
    status, body = _api_request(create_url, token, method="POST", json_body=payload)
    if status not in (200, 201):
        raise RuntimeError(f"GitHub release create failed ({status}): {body.decode('utf-8', 'ignore')}")
    return json.loads(body.decode("utf-8"))


def upload_asset(
    repo: str,
    release: Dict[str, object],
    file_path: Path,
    asset_name: str,
    token: str,
) -> None:
    """Replace and upload a binary asset onto a GitHub Release safely (upload-then-swap)."""
    release_id = release["id"]
    existing_ids = [
        asset["id"]
        for asset in release.get("assets", [])  # type: ignore[union-attr]
        if asset.get("name") == asset_name
    ]
    tmp_name = f"{asset_name}.uploading"
    stale_tmp_ids = [
        asset["id"]
        for asset in release.get("assets", [])  # type: ignore[union-attr]
        if asset.get("name") == tmp_name
    ]
    # Only pre-delete stale .uploading when a primary asset exists; otherwise keep it
    # alive as fallback until the fresh upload succeeds.
    if existing_ids:
        for tid in stale_tmp_ids:
            del_url = f"https://api.github.com/repos/{repo}/releases/assets/{tid}"
            _api_request(del_url, token, method="DELETE")

    target_upload_name = tmp_name if existing_ids else asset_name
    upload_url = (
        f"https://uploads.github.com/repos/{repo}/releases/{release_id}/assets"
        f"?name={urllib.parse.quote(target_upload_name)}"
    )
    raw = file_path.read_bytes()
    status, body = _api_request(
        upload_url,
        token,
        method="POST",
        raw_bytes=raw,
        content_type="application/octet-stream",
        timeout=300,
    )
    if status not in (200, 201):
        raise RuntimeError(f"Upload asset {asset_name} failed ({status}): {body.decode('utf-8', 'ignore')}")

    if existing_ids:
        new_asset = json.loads(body.decode("utf-8"))
        new_id = new_asset["id"]
        for old_id in existing_ids:
            del_url = f"https://api.github.com/repos/{repo}/releases/assets/{old_id}"
            d_status, d_body = _api_request(del_url, token, method="DELETE")
            if d_status not in (200, 204, 404):
                raise RuntimeError(
                    f"Delete old asset {asset_name} ({old_id}) failed ({d_status}): "
                    f"{d_body.decode('utf-8', 'ignore')}"
                )
        patch_url = f"https://api.github.com/repos/{repo}/releases/assets/{new_id}"
        p_status, p_body = _api_request(
            patch_url,
            token,
            method="PATCH",
            json_body={"name": asset_name},
        )
        if p_status not in (200, 201):
            raise RuntimeError(f"Rename uploaded asset {asset_name} failed ({p_status}): {p_body.decode('utf-8', 'ignore')}")
    elif stale_tmp_ids:
        for tid in stale_tmp_ids:
            del_url = f"https://api.github.com/repos/{repo}/releases/assets/{tid}"
            _api_request(del_url, token, method="DELETE")


def download_asset(
    repo: str,
    release: Dict[str, object],
    asset_name: str,
    dest_path: Path,
    token: str,
) -> bool:
    """Download an asset from a release dict if present (with .uploading fallback)."""
    asset_id = None
    fallback_id = None
    fallback_name = f"{asset_name}.uploading"
    for asset in release.get("assets", []):  # type: ignore[union-attr]
        name = asset.get("name")
        if name == asset_name:
            asset_id = asset["id"]
            break
        if name == fallback_name and fallback_id is None:
            fallback_id = asset["id"]
    if asset_id is None:
        asset_id = fallback_id
    if asset_id is None:
        return False

    url = f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/octet-stream",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "CaptureGomoku-Sync",
    }
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=300) as resp:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_name(f"{dest_path.name}.tmp")
        tmp.write_bytes(resp.read())
        os.replace(tmp, dest_path)
    return True


def _ensure_branch_head_sha(repo: str, branch: str, token: str) -> str:
    """Return HEAD commit SHA of `branch`, creating the branch from default_branch if missing."""
    ref_url = f"https://api.github.com/repos/{repo}/git/ref/heads/{urllib.parse.quote(branch, safe='')}"
    status, body = _api_request(ref_url, token, method="GET")
    if status == 200:
        return str(json.loads(body.decode("utf-8"))["object"]["sha"])
    if status != 404:
        raise RuntimeError(f"Get ref {branch} failed ({status}): {body.decode('utf-8', 'ignore')}")

    repo_info_status, repo_info_body = _api_request(f"https://api.github.com/repos/{repo}", token, method="GET")
    if repo_info_status != 200:
        raise RuntimeError(f"Get repo {repo} failed ({repo_info_status}): {repo_info_body.decode('utf-8', 'ignore')}")
    default_br = json.loads(repo_info_body.decode("utf-8")).get("default_branch", "main")
    base_st, base_body = _api_request(
        f"https://api.github.com/repos/{repo}/git/ref/heads/{urllib.parse.quote(default_br, safe='')}",
        token,
        method="GET",
    )
    if base_st != 200:
        raise RuntimeError(f"Get default branch {default_br} failed ({base_st}): {base_body.decode('utf-8', 'ignore')}")
    base_sha = str(json.loads(base_body.decode("utf-8"))["object"]["sha"])
    create_st, create_body = _api_request(
        f"https://api.github.com/repos/{repo}/git/refs",
        token,
        method="POST",
        json_body={"ref": f"refs/heads/{branch}", "sha": base_sha},
    )
    if create_st not in (200, 201, 422):
        raise RuntimeError(f"Create branch {branch} failed ({create_st}): {create_body.decode('utf-8', 'ignore')}")
    return base_sha


def _push_files_to_branch_atomic(
    repo: str,
    branch: str,
    files: List[Tuple[str, Path]],
    token: str,
    message: str,
) -> None:
    """Commit multiple files to `branch` in a single atomic commit via GitHub Git Data API."""
    existing_files = [(rel_path, fpath) for rel_path, fpath in files if fpath.exists()]
    if not existing_files:
        return

    # Upload blobs once (content-addressed, safe across ref-update retry)
    tree_entries: List[Dict[str, str]] = []
    for rel_path, fpath in existing_files:
        b_status, b_body = _api_request(
            f"https://api.github.com/repos/{repo}/git/blobs",
            token,
            method="POST",
            json_body={
                "content": base64.b64encode(fpath.read_bytes()).decode("ascii"),
                "encoding": "base64",
            },
        )
        if b_status not in (200, 201):
            raise RuntimeError(f"Create blob for {rel_path} failed ({b_status}): {b_body.decode('utf-8', 'ignore')}")
        blob_sha = str(json.loads(b_body.decode("utf-8"))["sha"])
        tree_entries.append({"path": rel_path, "mode": "100644", "type": "blob", "sha": blob_sha})

    for attempt in range(2):
        head_sha = _ensure_branch_head_sha(repo, branch, token)
        c_status, c_body = _api_request(
            f"https://api.github.com/repos/{repo}/git/commits/{head_sha}",
            token,
            method="GET",
        )
        if c_status != 200:
            raise RuntimeError(f"Get commit {head_sha} failed ({c_status}): {c_body.decode('utf-8', 'ignore')}")
        base_tree_sha = str(json.loads(c_body.decode("utf-8"))["tree"]["sha"])

        t_status, t_body = _api_request(
            f"https://api.github.com/repos/{repo}/git/trees",
            token,
            method="POST",
            json_body={"base_tree": base_tree_sha, "tree": tree_entries},
        )
        if t_status not in (200, 201):
            raise RuntimeError(f"Create tree on {branch} failed ({t_status}): {t_body.decode('utf-8', 'ignore')}")
        new_tree_sha = str(json.loads(t_body.decode("utf-8"))["sha"])

        nc_status, nc_body = _api_request(
            f"https://api.github.com/repos/{repo}/git/commits",
            token,
            method="POST",
            json_body={"message": message, "tree": new_tree_sha, "parents": [head_sha]},
        )
        if nc_status not in (200, 201):
            raise RuntimeError(f"Create commit on {branch} failed ({nc_status}): {nc_body.decode('utf-8', 'ignore')}")
        new_commit_sha = str(json.loads(nc_body.decode("utf-8"))["sha"])

        u_status, u_body = _api_request(
            f"https://api.github.com/repos/{repo}/git/refs/heads/{urllib.parse.quote(branch, safe='')}",
            token,
            method="PATCH",
            json_body={"sha": new_commit_sha, "force": False},
        )
        if u_status in (200, 201):
            return
        if u_status == 422 and attempt == 0:
            continue
        raise RuntimeError(f"Update ref {branch} failed ({u_status}): {u_body.decode('utf-8', 'ignore')}")


def sync_upload_run(
    repo: str,
    run_name: str,
    run_dir: Path,
    token: str,
    max_replay_shards: int = 120,
    dashboard_repo: str = "",
) -> None:
    """Upload checkpoints, anchors, metrics, replay shards, and live gh-pages dashboard JSONs."""
    tag = f"run-{run_name}"
    release = ensure_release(repo, tag, token)

    ckpt_dir = run_dir / "checkpoints"
    dash_dir = run_dir / "dashboard_data"
    upload_pairs = [
        ("latest.pt", ckpt_dir / "latest.pt"),
        ("best.pt", ckpt_dir / "best.pt"),
        ("anchors.json", run_dir / "anchors.json"),
        ("budget.json", run_dir / "budget.json"),
        ("metrics.jsonl", run_dir / "metrics.jsonl"),
        ("opening_komi_probe.json", run_dir / "opening_komi_probe.json"),
        ("komi_stats.json", dash_dir / "komi_stats.json"),
        ("games.json", dash_dir / "games.json"),
    ]
    latest_anchor_name: Optional[str] = None
    anchors_path = run_dir / "anchors.json"
    if anchors_path.exists():
        try:
            anchors_list = json.loads(anchors_path.read_text(encoding="utf-8"))
            if anchors_list:
                latest_anchor_name = str(anchors_list[-1]["file"])
                upload_pairs.append((latest_anchor_name, ckpt_dir / latest_anchor_name))
        except Exception:
            pass

    # Skip re-uploading unchanged large static checkpoints (best.pt, current anchor) if already on Release
    sync_state_path = run_dir / ".sync_state.json"
    sync_state: Dict[str, List[int]] = {}
    if sync_state_path.exists():
        try:
            sync_state = json.loads(sync_state_path.read_text(encoding="utf-8"))
        except Exception:
            sync_state = {}
    remote_names = {str(a.get("name", "")) for a in release.get("assets", [])}  # type: ignore[union-attr]
    cacheable_names = {"best.pt"}
    if latest_anchor_name:
        cacheable_names.add(latest_anchor_name)

    for name, path in upload_pairs:
        if not path.exists():
            continue
        st = path.stat()
        sig = [int(st.st_mtime_ns), int(st.st_size)]
        if name in cacheable_names and name in remote_names and sync_state.get(name) == sig:
            continue
        upload_asset(repo, release, path, name, token)
        if name in cacheable_names:
            sync_state[name] = sig

    # Prune superseded historical anchor_iter_*.pt (and stray .uploading) assets to prevent unbounded bloat
    if latest_anchor_name:
        for asset in release.get("assets", []):  # type: ignore[union-attr]
            aname = str(asset.get("name", ""))
            is_anchor_pt = aname.startswith("anchor_iter_") and aname.endswith(".pt")
            is_anchor_tmp = aname.startswith("anchor_iter_") and aname.endswith(".pt.uploading")
            if (is_anchor_pt and aname != latest_anchor_name) or (
                is_anchor_tmp and aname != f"{latest_anchor_name}.uploading"
            ):
                del_url = f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}"
                _api_request(del_url, token, method="DELETE")

    try:
        tmp_ss = sync_state_path.with_name(f"{sync_state_path.name}.tmp")
        tmp_ss.write_text(json.dumps(sync_state), encoding="utf-8")
        os.replace(tmp_ss, sync_state_path)
    except Exception:
        pass

    replay_dir = run_dir / "replay"
    shards = sorted(replay_dir.glob("iter_*.npz")) if replay_dir.exists() else []
    if max_replay_shards > 0 and len(shards) > max_replay_shards:
        shards = shards[-max_replay_shards:]
    if shards:
        tar_path = run_dir / "replay_recent.tar.gz"
        try:
            with tarfile.open(tar_path, "w:gz") as tf:
                for sp in shards:
                    tf.add(sp, arcname=sp.name)
            upload_asset(repo, release, tar_path, "replay_recent.tar.gz", token)
        finally:
            tar_path.unlink(missing_ok=True)

    log_branch = f"logs/{run_name}"
    _push_files_to_branch_atomic(
        repo,
        log_branch,
        [
            (f"runs/{run_name}/metrics.jsonl", run_dir / "metrics.jsonl"),
            (f"runs/{run_name}/opening_komi_probe.json", run_dir / "opening_komi_probe.json"),
        ],
        token,
        f"Update logs for {run_name}",
    )

    dash_repo = dashboard_repo.strip() if dashboard_repo.strip() else repo
    dash_dir = run_dir / "dashboard_data"
    if dash_dir.exists():
        dash_files = [
            (f"data/{fname}", dash_dir / fname)
            for fname in ("summary.json", "metrics.json", "opening_komi.json", "games.json", "komi_stats.json")
        ]
        _push_files_to_branch_atomic(
            dash_repo,
            "gh-pages",
            dash_files,
            token,
            f"Update dashboard data ({run_name})",
        )


def sync_restore_run(
    repo: str,
    run_name: str,
    run_dir: Path,
    token: str,
) -> bool:
    """Restore latest checkpoint, anchors, metrics, and recent replay shards from GitHub Release."""
    tag = f"run-{run_name}"
    url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    status, body = _api_request(url, token, method="GET")
    if status != 200:
        return False
    release = json.loads(body.decode("utf-8"))

    ckpt_dir = run_dir / "checkpoints"
    replay_dir = run_dir / "replay"
    dash_dir = run_dir / "dashboard_data"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)
    dash_dir.mkdir(parents=True, exist_ok=True)

    got_latest = download_asset(repo, release, "latest.pt", ckpt_dir / "latest.pt", token)
    download_asset(repo, release, "best.pt", ckpt_dir / "best.pt", token)
    download_asset(repo, release, "budget.json", run_dir / "budget.json", token)
    download_asset(repo, release, "metrics.jsonl", run_dir / "metrics.jsonl", token)
    download_asset(repo, release, "opening_komi_probe.json", run_dir / "opening_komi_probe.json", token)
    download_asset(repo, release, "komi_stats.json", dash_dir / "komi_stats.json", token)
    download_asset(repo, release, "games.json", dash_dir / "games.json", token)
    if download_asset(repo, release, "anchors.json", run_dir / "anchors.json", token):
        try:
            anchors_list = json.loads((run_dir / "anchors.json").read_text(encoding="utf-8"))
            if anchors_list:
                fname = str(anchors_list[-1]["file"])
                download_asset(repo, release, fname, ckpt_dir / fname, token)
        except Exception:
            pass
    tar_path = run_dir / "replay_recent.tar.gz"
    if download_asset(repo, release, "replay_recent.tar.gz", tar_path, token):
        with tarfile.open(tar_path, "r:gz") as tf:
            try:
                tf.extractall(replay_dir, filter="data")
            except TypeError:
                tf.extractall(replay_dir)
        tar_path.unlink(missing_ok=True)
    return got_latest


def sync_download_init_checkpoint(
    repo: str,
    source_run_name: str,
    dest_path: Path,
    token: str,
) -> bool:
    """Download latest.pt (falling back to best.pt) from another run's GitHub Release for warm-start."""
    tag = f"run-{source_run_name}"
    url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    status, body = _api_request(url, token, method="GET")
    if status != 200:
        return False
    release = json.loads(body.decode("utf-8"))
    if download_asset(repo, release, "latest.pt", dest_path, token):
        return True
    return download_asset(repo, release, "best.pt", dest_path, token)
