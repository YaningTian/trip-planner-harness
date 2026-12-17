from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from ..config import get_settings
from ..services.rag_service import BGEEmbedder, RAGService
from .indexer import index_source
from .normalizers import NORMALIZERS, normalize_source
from .storage import data_layout
from .sync import load_sources, sync_sources


def _names(args: argparse.Namespace, *, knowledge_only: bool = False) -> list[str]:
    sources = load_sources()
    if args.all:
        if knowledge_only:
            return [name for name, item in sources.items() if "knowledge" in item["usage"]]
        return list(sources)
    if not args.sources:
        raise ValueError("请指定数据源，或使用 --all。")
    unknown = set(args.sources) - set(sources)
    if unknown:
        raise ValueError(f"未知数据源：{', '.join(sorted(unknown))}")
    return args.sources


def _status(root: str | None) -> dict[str, Any]:
    layout = data_layout(root)
    sources = load_sources()
    def size_bytes(path: Path) -> int:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    indexed: dict[str, int] = {}
    latest_runs: dict[str, dict[str, Any]] = {}
    try:
        from ..services.conversation_service import get_conversation_service
        store = get_conversation_service()
        with store._connection() as conn:
            indexed = {
                str(row["source_dataset"]): int(row["count"])
                for row in conn.execute(
                    "SELECT source_dataset,COUNT(*) AS count FROM knowledge_documents GROUP BY source_dataset"
                ).fetchall()
            }
            for row in conn.execute(
                "SELECT source_dataset,status,record_count,started_at,finished_at "
                "FROM data_sync_runs ORDER BY started_at DESC"
            ).fetchall():
                latest_runs.setdefault(str(row["source_dataset"]), dict(row))
    except Exception:
        pass
    result: dict[str, Any] = {
        "root": str(layout.root),
        "free_gb": round(shutil.disk_usage(layout.root).free / 1024**3, 1),
        "used_bytes": size_bytes(layout.root),
        "qdrant_bytes": size_bytes(layout.qdrant),
        "sources": {},
    }
    for name in sources:
        lock = layout.manifests / f"{name}.lock.json"
        normalized = layout.normalized / f"{name}.jsonl"
        entry: dict[str, Any] = {
            "synced": lock.exists(), "normalized": normalized.exists(),
            "raw_path": str(layout.raw / name),
            "raw_bytes": size_bytes(layout.raw / name),
            "normalized_bytes": size_bytes(normalized),
            "indexed_documents": indexed.get(name, 0),
            "latest_index_run": latest_runs.get(name),
        }
        if lock.exists():
            value = json.loads(lock.read_text(encoding="utf-8"))
            entry["resolved_revision"] = value.get("resolved_revision")
        if normalized.exists():
            entry["records"] = sum(1 for line in normalized.open(encoding="utf-8") if line.strip())
        result["sources"][name] = entry
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trip Planner 旅游数据管道")
    parser.add_argument("--root", help="必须位于 /disk/yaningtian 下")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("sync", "normalize", "index"):
        child = commands.add_parser(command)
        child.add_argument("sources", nargs="*")
        child.add_argument("--all", action="store_true")
        child.add_argument("--accept-unverified-license", action="store_true")
    commands.choices["sync"].add_argument("--minimum-free-gb", type=int, default=250)
    commands.choices["index"].add_argument("--batch-size", type=int, default=24)
    commands.add_parser("status")
    commands.add_parser("gold")
    commands.add_parser("qdrant-install")
    qdrant_status = commands.add_parser("qdrant-status")
    qdrant_status.add_argument("--url")
    qdrant_status.add_argument("--collection")
    migration = commands.add_parser("qdrant-migrate")
    migration.add_argument("--source-collection", default="travel_knowledge")
    migration.add_argument("--target-url", default="http://127.0.0.1:6333")
    migration.add_argument("--target-collection", default="travel_knowledge_v3")
    migration.add_argument("--alias", default="travel_knowledge_current")
    migration.add_argument("--batch-size", type=int, default=256)
    migration.add_argument("--max-batches", type=int)
    enrichment = commands.add_parser("qdrant-enrich-tp")
    enrichment.add_argument("--target-url", default="http://127.0.0.1:6333")
    enrichment.add_argument("--collection", default="travel_knowledge_current")
    enrichment.add_argument("--batch-size", type=int, default=1000)
    enrichment.add_argument("--operation-batch-size", type=int, default=100)
    v4 = commands.add_parser("qdrant-v4-build")
    v4.add_argument("--url", default="http://127.0.0.1:6333")
    v4.add_argument("--source-collection", default="travel_knowledge_v3")
    v4.add_argument("--target-collection", default="travel_knowledge_v4")
    v4.add_argument("--batch-size", type=int, default=256)
    v4.add_argument("--parent-batch-size", type=int, default=32)
    v4_switch = commands.add_parser("qdrant-v4-switch")
    v4_switch.add_argument("--url", default="http://127.0.0.1:6333")
    v4_switch.add_argument("--target-collection", default="travel_knowledge_v4")
    v4_switch.add_argument("--alias", default="travel_knowledge_current")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "status":
        print(json.dumps(_status(args.root), ensure_ascii=False, indent=2))
        return 0
    if args.command == "qdrant-status":
        settings = get_settings()
        if args.url:
            settings.qdrant_url = args.url
        if args.collection:
            settings.qdrant_collection = args.collection
        health = RAGService().health()
        health["repair_command"] = "systemctl --user enable --now trip-planner-qdrant.service"
        print(json.dumps(health, ensure_ascii=False, indent=2))
        return 0 if health["status"] == "ready" else 1
    layout = data_layout(args.root)
    if args.command == "qdrant-install":
        from .qdrant_server import install_qdrant
        print(json.dumps(install_qdrant(layout), ensure_ascii=False, indent=2))
        return 0
    if args.command == "qdrant-migrate":
        from .qdrant_migration import migrate_qdrant
        print(json.dumps(migrate_qdrant(
            layout, source_collection=args.source_collection, target_url=args.target_url,
            target_collection=args.target_collection, alias=args.alias,
            batch_size=args.batch_size, max_batches=args.max_batches,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "qdrant-enrich-tp":
        from .qdrant_enrichment import enrich_tp_payload
        print(json.dumps(enrich_tp_payload(
            layout, target_url=args.target_url, collection=args.collection,
            batch_size=args.batch_size, operation_batch_size=args.operation_batch_size,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "qdrant-v4-build":
        from .qdrant_v4 import build_v4
        print(json.dumps(build_v4(
            layout, url=args.url, source_collection=args.source_collection,
            target_collection=args.target_collection, batch_size=args.batch_size,
            parent_batch_size=args.parent_batch_size,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "qdrant-v4-switch":
        from .qdrant_v4 import switch_v4_alias
        print(json.dumps(switch_v4_alias(
            layout, url=args.url, target_collection=args.target_collection,
            alias=args.alias,
        ), ensure_ascii=False, indent=2))
        return 0
    if args.command == "gold":
        from evals.build_gold import build_gold
        print(json.dumps({"path": str(build_gold(layout))}, ensure_ascii=False, indent=2))
        return 0
    names = _names(args, knowledge_only=args.command in {"normalize", "index"})
    if args.command == "sync":
        layout.require_space(args.minimum_free_gb)
        result = sync_sources(
            names, layout,
            accept_unverified_license=args.accept_unverified_license,
        )
    elif args.command == "normalize":
        unsupported = set(names) - set(NORMALIZERS)
        if unsupported:
            raise ValueError(f"这些评测源不进入知识库：{', '.join(sorted(unsupported))}")
        result = [
            normalize_source(name, layout, accept_unverified_license=args.accept_unverified_license)
            for name in names
        ]
    else:
        settings = get_settings()
        settings.qdrant_path = str(layout.qdrant)
        settings.rag_model_cache_dir = str(layout.models)
        rag = RAGService(embedder=BGEEmbedder(gpu_limit=settings.rag_max_gpus))
        result = [
            index_source(
                name, layout, rag,
                accept_unverified_license=args.accept_unverified_license,
                batch_size=args.batch_size,
            )
            for name in names
        ]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
