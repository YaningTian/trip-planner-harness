"""Install and configure a pinned, unprivileged Qdrant server."""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

from .storage import DataLayout


QDRANT_VERSION = "1.19.2"
QDRANT_URL = (
    "https://github.com/qdrant/qdrant/releases/download/v1.19.2/"
    "qdrant-x86_64-unknown-linux-musl.tar.gz"
)
QDRANT_SHA256 = "50b253243309ed0ae50a19f678f0d0adcc4f0b567b3bd2c5c0c7e02fa8404bb6"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install_qdrant(layout: DataLayout) -> dict[str, str]:
    install_dir = layout.root / "bin" / "qdrant" / QDRANT_VERSION
    install_dir.mkdir(parents=True, exist_ok=True)
    archive = layout.downloads / f"qdrant-{QDRANT_VERSION}-x86_64-musl.tar.gz"
    partial = archive.with_suffix(archive.suffix + ".partial")
    if not archive.exists() or _sha256(archive) != QDRANT_SHA256:
        partial.unlink(missing_ok=True)
        with urllib.request.urlopen(QDRANT_URL, timeout=120) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if _sha256(partial) != QDRANT_SHA256:
            partial.unlink(missing_ok=True)
            raise RuntimeError("Qdrant 下载文件 SHA-256 校验失败。")
        partial.replace(archive)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            destination = (install_dir / member.name).resolve()
            if not destination.is_relative_to(install_dir.resolve()):
                raise RuntimeError("Qdrant 压缩包包含不安全路径。")
        bundle.extractall(install_dir, members=members, filter="data")
    binary = install_dir / "qdrant"
    if not binary.exists():
        candidates = list(install_dir.rglob("qdrant"))
        if not candidates:
            raise RuntimeError("Qdrant 压缩包内没有可执行文件。")
        candidates[0].replace(binary)
    binary.chmod(binary.stat().st_mode | 0o111)

    server_root = layout.root / "qdrant-server"
    storage = server_root / "storage"
    snapshots = server_root / "snapshots"
    storage.mkdir(parents=True, exist_ok=True)
    snapshots.mkdir(parents=True, exist_ok=True)
    config = server_root / "config.yaml"
    config.write_text(
        "storage:\n"
        f"  storage_path: {storage}\n"
        f"  snapshots_path: {snapshots}\n"
        "service:\n"
        "  host: 127.0.0.1\n"
        "  http_port: 6333\n"
        "  grpc_port: 6334\n"
        "  enable_cors: false\n"
        "telemetry_disabled: true\n",
        encoding="utf-8",
    )
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit = unit_dir / "trip-planner-qdrant.service"
    unit.write_text(
        "[Unit]\nDescription=Trip Planner Qdrant 1.19.2\nAfter=network.target\n\n"
        "[Service]\nType=simple\n"
        f"ExecStart={binary} --config-path {config}\n"
        f"WorkingDirectory={server_root}\nRestart=on-failure\nRestartSec=5\n"
        "LimitNOFILE=65536\nNoNewPrivileges=true\n\n"
        "[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )
    manifest = install_dir / "manifest.sha256"
    manifest.write_text(f"{QDRANT_SHA256}  {archive.name}\n", encoding="utf-8")
    return {"binary": str(binary), "config": str(config), "unit": str(unit)}

