from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .storage import DataLayout


SOURCE_FILE = Path(__file__).with_name("sources.json")


def load_sources() -> dict[str, dict[str, Any]]:
    return json.loads(SOURCE_FILE.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_checksum(path: Path, expected: str | None) -> str:
    actual = sha256_file(path)
    if expected and actual != expected:
        raise RuntimeError(
            f"数据校验失败：{path.name} 的 SHA-256 为 {actual}，预期 {expected}。"
        )
    return actual


def _snapshot_files(root: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and ".cache" not in item.parts):
        files.append({
            "path": str(path.relative_to(root)), "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return files


def _download(url: str, destination: Path) -> Path:
    """Resume into a sibling .partial file; never use /tmp or the home partition."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    partial = destination.with_name(destination.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "trip-planner-data/1.0"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=120) as response:
        append = offset > 0 and getattr(response, "status", 200) == 206
        with partial.open("ab" if append else "wb") as output:
            if not append:
                offset = 0
            shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(destination)
    return destination


def _safe_destination(root: Path, member: str) -> Path:
    target = (root / member).resolve()
    if target != root.resolve() and root.resolve() not in target.parents:
        raise RuntimeError(f"压缩包包含越界路径：{member}")
    return target


def _extract_archive(archive: Path, destination: Path) -> None:
    staging = destination.with_name(destination.name + ".extracting")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                _safe_destination(staging, item.filename)
            bundle.extractall(staging)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as bundle:
            for item in bundle.getmembers():
                _safe_destination(staging, item.name)
            bundle.extractall(staging, filter="data")
    else:
        raise RuntimeError(f"无法识别数据压缩包格式：{archive}")
    children = list(staging.iterdir())
    content_root = children[0] if len(children) == 1 and children[0].is_dir() else staging
    ready = destination.with_name(destination.name + ".ready")
    if ready.exists():
        shutil.rmtree(ready)
    if content_root == staging:
        staging.rename(ready)
    else:
        content_root.rename(ready)
        shutil.rmtree(staging)
    if destination.exists():
        shutil.rmtree(destination)
    ready.rename(destination)


def _materialize_json(source: Path, destination: Path) -> Path:
    """Expose a large downloaded JSON in raw/ without copying it when possible."""
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "data.json"
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def _write_lock(layout: DataLayout, name: str, entry: dict[str, Any]) -> None:
    path = layout.manifests / f"{name}.lock.json"
    path.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sync_source(
    name: str,
    layout: DataLayout,
    *,
    accept_unverified_license: bool = False,
) -> dict[str, Any]:
    sources = load_sources()
    if name not in sources:
        raise ValueError(f"未知数据源：{name}")
    source = sources[name]
    if source["rights_status"] == "unverified" and not accept_unverified_license:
        raise PermissionError(
            f"{name} 未明确数据许可；需要显式传入 --accept-unverified-license。"
        )
    layout.create()
    kind = source["kind"]
    target = layout.raw / name
    lock = {
        "source": name,
        "kind": kind,
        "requested_revision": source["revision"],
        "resolved_revision": source["revision"],
        "license": source["license"],
        "rights_status": source["rights_status"],
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "files": [],
    }
    if kind == "github_archive":
        archive = layout.downloads / f"{name}-{source['revision']}.zip"
        _download(source["url"], archive)
        lock["files"].append({"path": str(archive), "sha256": _verify_checksum(archive, source.get("sha256"))})
        _extract_archive(archive, target)
    elif kind == "gdrive_archive":
        try:
            import gdown
        except ImportError as exc:
            raise RuntimeError("同步 TP-RAG 需要 gdown，请安装 backend/requirements.txt。") from exc
        code_archive = layout.downloads / f"{name}-code-{source['revision']}.zip"
        _download(source["code_url"], code_archive)
        _verify_checksum(code_archive, source.get("code_sha256"))
        target.mkdir(parents=True, exist_ok=True)
        _extract_archive(code_archive, target / "code")
        data_archive = layout.downloads / f"{name}-data.archive"
        partial = data_archive.with_name(data_archive.name + ".partial")
        if not data_archive.exists():
            result = gdown.download(
                id=source["file_id"], output=str(partial), quiet=False, resume=True
            )
            if not result or not partial.exists():
                raise RuntimeError("TP-RAG Google Drive 数据下载失败。")
            partial.replace(data_archive)
        _verify_checksum(data_archive, source.get("data_sha256"))
        if zipfile.is_zipfile(data_archive) or tarfile.is_tarfile(data_archive):
            _extract_archive(data_archive, target / "data")
        else:
            # The currently published TP-RAG Drive artifact is a 280+ MB JSON
            # object despite having no filename extension.
            with data_archive.open("rb") as handle:
                first = handle.read(1)
                while first and first.isspace():
                    first = handle.read(1)
            if first not in {b"{", b"["}:
                raise RuntimeError("TP-RAG 数据既不是压缩包，也不是 JSON。")
            _materialize_json(data_archive, target / "data")
        lock["files"].extend([
            {"path": str(code_archive), "sha256": sha256_file(code_archive)},
            {"path": str(data_archive), "sha256": sha256_file(data_archive)},
        ])
    elif kind == "huggingface_dataset":
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as exc:
            raise RuntimeError("同步 Hugging Face 数据需要 huggingface-hub。") from exc
        info = HfApi().dataset_info(source["repo_id"], revision=source["revision"])
        lock["resolved_revision"] = info.sha
        snapshot_download(
            repo_id=source["repo_id"], repo_type="dataset", revision=info.sha,
            local_dir=target, cache_dir=layout.cache / "huggingface",
        )
        lock["snapshot_files"] = _snapshot_files(target)
        if source.get("code_url"):
            code_archive = layout.downloads / f"{name}-code-{source['code_revision']}.zip"
            _download(source["code_url"], code_archive)
            _verify_checksum(code_archive, source.get("code_sha256"))
            _extract_archive(code_archive, target / "_code")
            lock["files"].append({"path": str(code_archive), "sha256": sha256_file(code_archive)})
    else:
        raise ValueError(f"不支持的数据源类型：{kind}")
    lock["target"] = str(target)
    _write_lock(layout, name, lock)
    return lock


def sync_sources(
    names: list[str], layout: DataLayout, *, accept_unverified_license: bool = False
) -> list[dict[str, Any]]:
    return [
        sync_source(
            name, layout,
            accept_unverified_license=accept_unverified_license,
        )
        for name in names
    ]
