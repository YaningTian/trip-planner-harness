from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..config import get_settings


ALLOWED_DATA_PARENT = Path("/disk/yaningtian").resolve()


@dataclass(frozen=True)
class DataLayout:
    root: Path
    raw: Path
    normalized: Path
    manifests: Path
    models: Path
    qdrant: Path
    evals: Path
    cache: Path
    downloads: Path

    def create(self) -> "DataLayout":
        for path in (
            self.root, self.raw, self.normalized, self.manifests, self.models,
            self.qdrant, self.evals, self.cache, self.downloads,
            self.evals / "runs", self.evals / "checkpoints",
            self.evals / "reports", self.evals / "logs", self.cache / "huggingface",
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self

    def require_space(self, minimum_gb: int) -> None:
        free = shutil.disk_usage(self.root).free
        required = minimum_gb * 1024**3
        if free < required:
            raise RuntimeError(
                f"数据盘空间不足：剩余 {free / 1024**3:.1f}GB，"
                f"本操作至少需要 {minimum_gb}GB。"
            )


def validate_data_root(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    if path != ALLOWED_DATA_PARENT and ALLOWED_DATA_PARENT not in path.parents:
        raise ValueError(
            f"大体积数据目录必须位于 {ALLOWED_DATA_PARENT} 下，当前为 {path}。"
        )
    return path


def data_layout(root: str | Path | None = None, *, create: bool = True) -> DataLayout:
    resolved = validate_data_root(root or get_settings().travel_data_root)
    layout = DataLayout(
        root=resolved,
        raw=resolved / "datasets" / "raw",
        normalized=resolved / "datasets" / "normalized",
        manifests=resolved / "datasets" / "manifests",
        models=resolved / "models",
        qdrant=resolved / "qdrant",
        evals=resolved / "evals",
        cache=resolved / "cache",
        downloads=resolved / "cache" / "downloads",
    )
    if create:
        layout.create()
        os.environ.setdefault("HF_HOME", str(layout.cache / "huggingface"))
    return layout
