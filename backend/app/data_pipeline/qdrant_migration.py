"""Resumable migration from qdrant-client local mode to Qdrant server."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation,
    OptimizersConfigDiff, PayloadSchemaType, PointStruct,
)

from ..services.conversation_service import get_conversation_service
from ..services.rag_service import RAGService, TP_RAG_NOTICE, TP_RAG_SOURCE_URLS
from .storage import DataLayout


PAYLOAD_INDEXES = {
    "scope": PayloadSchemaType.KEYWORD,
    "conversation_id": PayloadSchemaType.KEYWORD,
    "city": PayloadSchemaType.KEYWORD,
    "source_dataset": PayloadSchemaType.KEYWORD,
    "record_type": PayloadSchemaType.KEYWORD,
    "rights_status": PayloadSchemaType.KEYWORD,
    "expiry_at": PayloadSchemaType.DATETIME,
}


def _write_checkpoint(path: Path, value: dict[str, Any]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def migrate_qdrant(
    layout: DataLayout, *, source_collection: str, target_url: str,
    target_collection: str = "travel_knowledge_v3",
    alias: str = "travel_knowledge_current", batch_size: int = 256,
    source_client: QdrantClient | None = None, target_client: QdrantClient | None = None,
    store: Any | None = None, max_batches: int | None = None,
) -> dict[str, Any]:
    if not target_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("本地迁移目标必须绑定 127.0.0.1 或 localhost。")
    source = source_client or QdrantClient(path=str(layout.qdrant))
    target = target_client or QdrantClient(url=target_url, timeout=120, trust_env=False)
    source_info = source.get_collection(source_collection)
    if not target.collection_exists(target_collection):
        target.create_collection(
            target_collection,
            vectors_config=source_info.config.params.vectors,
            sparse_vectors_config=source_info.config.params.sparse_vectors,
            on_disk_payload=True,
            optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
        )
    checkpoint = layout.evals / "checkpoints" / "qdrant-migration.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "source_collection": source_collection, "target_collection": target_collection,
        "offset": None, "migrated": 0, "completed": False,
    }
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("source_collection") == source_collection and saved.get("target_collection") == target_collection:
            state.update(saved)
    batches = 0
    while not state["completed"]:
        records, next_offset = source.scroll(
            source_collection, limit=batch_size, offset=state["offset"],
            with_payload=True, with_vectors=True,
        )
        if records:
            points: list[PointStruct] = []
            for record in records:
                payload = dict(record.payload or {})
                if payload.get("source_dataset") == "tp-rag":
                    payload["source_url"] = TP_RAG_SOURCE_URLS[0]
                    payload["source_urls"] = list(TP_RAG_SOURCE_URLS)
                    payload["rights_status"] = "unverified"
                    payload["reference_notice"] = TP_RAG_NOTICE
                points.append(PointStruct(id=record.id, vector=record.vector, payload=payload))
            target.upsert(target_collection, points=points, wait=True)
            state["migrated"] += len(points)
        state["offset"] = str(next_offset) if next_offset is not None else None
        state["completed"] = next_offset is None
        _write_checkpoint(checkpoint, state)
        batches += 1
        if max_batches is not None and batches >= max_batches and not state["completed"]:
            state["partial"] = True
            if source_client is None:
                source.close()
            if target_client is None:
                target.close()
            return state

    source_count = int(source_info.points_count or 0)
    target_count = int(target.get_collection(target_collection).points_count or 0)
    if source_count != target_count:
        raise RuntimeError(f"迁移点数不一致：source={source_count}, target={target_count}")
    store = store or get_conversation_service()
    with store._connection() as conn:
        expected_chunks = int(conn.execute(
            "SELECT COALESCE(SUM(chunk_count),0) FROM knowledge_documents"
        ).fetchone()[0])
        if expected_chunks != source_count:
            raise RuntimeError(
                f"SQLite/Qdrant 分块数不一致：sqlite={expected_chunks}, qdrant={source_count}"
            )
        rows = conn.execute(
            "SELECT * FROM knowledge_documents WHERE source_dataset='tp-rag'"
        ).fetchall()
        updates = []
        for row in rows:
            metadata_hash = RAGService.metadata_hash(
                title=row["title"], city=row["city"], source_urls=list(TP_RAG_SOURCE_URLS),
                license=row["license"], source_dataset="tp-rag",
                record_type=row["record_type"] or "guide",
                rights_status="unverified", published_at=row["published_at"],
                verified_at=row["verified_at"], expiry_at=row["expiry_at"],
                dataset_revision=row["dataset_revision"],
            )
            updates.append((
                TP_RAG_SOURCE_URLS[0], json.dumps(TP_RAG_SOURCE_URLS, ensure_ascii=False),
                metadata_hash, row["id"],
            ))
        conn.executemany(
            "UPDATE knowledge_documents SET source_url=?,source_urls=?,rights_status='unverified',"
            "metadata_hash=? WHERE id=?", updates,
        )
    for field, schema in PAYLOAD_INDEXES.items():
        target.create_payload_index(target_collection, field, field_schema=schema, wait=True)
    target.update_collection(
        target_collection, optimizers_config=OptimizersConfigDiff(indexing_threshold=20000)
    )
    for _ in range(720):
        info = target.get_collection(target_collection)
        if str(info.status).lower().endswith("green") and str(info.optimizer_status).lower().endswith("ok"):
            break
        time.sleep(5)
    else:
        raise TimeoutError("Qdrant HNSW/索引优化在一小时内未完成。")
    aliases = {item.alias_name for item in target.get_aliases().aliases}
    operations: list[Any] = []
    if alias in aliases:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
    operations.append(CreateAliasOperation(
        create_alias=CreateAlias(collection_name=target_collection, alias_name=alias)
    ))
    target.update_collection_aliases(operations)
    state.update({"source_points": source_count, "target_points": target_count, "alias": alias})
    _write_checkpoint(checkpoint, state)
    if source_client is None:
        source.close()
    if target_client is None:
        target.close()
    return state
