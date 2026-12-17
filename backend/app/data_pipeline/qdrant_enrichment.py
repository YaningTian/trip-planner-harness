"""Metadata-only enrichment for already indexed TP-RAG points."""
from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType, SetPayload, SetPayloadOperation

from ..services.conversation_service import get_conversation_service
from ..services.rag_service import RAGService
from .models import KnowledgeRecord
from .storage import DataLayout


def _write_checkpoint(path: Path, value: dict[str, Any]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def enrich_tp_payload(
    layout: DataLayout, *, target_url: str = "http://127.0.0.1:6333",
    collection: str = "travel_knowledge_current", batch_size: int = 1000,
    operation_batch_size: int = 100,
    client: QdrantClient | None = None, store: Any | None = None,
) -> dict[str, Any]:
    """Add source query/list metadata without recomputing any vectors.

    Points are deterministic UUIDs, so this updates explicit IDs instead of an
    unindexed document filter.  Group checkpoints make the operation idempotent.
    """
    if not target_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("payload 补全只允许连接本机 Qdrant。")
    normalized = layout.normalized / "tp-rag.jsonl"
    if not normalized.exists():
        raise RuntimeError("缺少规范化 TP-RAG 数据。")
    store = store or get_conversation_service()
    with store._connection() as conn:
        rows = conn.execute(
            "SELECT id,external_id,chunk_count FROM knowledge_documents "
            "WHERE source_dataset='tp-rag'"
        ).fetchall()
    documents = {str(row["external_id"]): (str(row["id"]), int(row["chunk_count"])) for row in rows}
    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"point_ids": [], "documents": []}
    )
    with normalized.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = KnowledgeRecord.model_validate_json(line)
            known = documents.get(record.external_id)
            if known is None:
                continue
            document_id, chunk_count = known
            source_query = str(record.metadata.get("query") or "")
            source_list = str(record.metadata.get("source_list") or "")
            key = (source_list, source_query)
            groups[key]["point_ids"].extend(
                str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}"))
                for index in range(chunk_count)
            )
            metadata_hash = RAGService.metadata_hash(
                title=record.title, city=record.city, source_urls=record.source_urls,
                license=record.license, source_dataset=record.source_dataset,
                record_type=record.record_type, rights_status=record.rights_status,
                published_at=record.published_at, verified_at=record.verified_at,
                expiry_at=record.expiry_at, dataset_revision=record.dataset_revision,
                source_query=source_query or None, source_list=source_list or None,
            )
            groups[key]["documents"].append((metadata_hash, document_id))

    target = client or QdrantClient(url=target_url, timeout=120, trust_env=False)
    target.create_payload_index(
        collection, "source_list", field_schema=PayloadSchemaType.KEYWORD, wait=True
    )
    target.create_payload_index(
        collection, "source_query", field_schema=PayloadSchemaType.KEYWORD, wait=True
    )
    ordered = sorted(groups.items())
    checkpoint = layout.evals / "checkpoints" / "qdrant-tp-payload.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = {"next_group": 0, "groups": len(ordered), "updated_points": 0, "completed": False}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("groups") == len(ordered):
            state.update(saved)
    start = int(state["next_group"])
    while start < len(ordered):
        end = min(start + operation_batch_size, len(ordered))
        operations = []
        updates = []
        updated_points = 0
        for (source_list, source_query), values in ordered[start:end]:
            point_ids = values["point_ids"]
            payload = {"source_list": source_list or None, "source_query": source_query or None}
            for offset in range(0, len(point_ids), batch_size):
                subset = point_ids[offset:offset + batch_size]
                operations.append(SetPayloadOperation(set_payload=SetPayload(
                    payload=payload, points=subset,
                )))
                updated_points += len(subset)
            updates.extend(values["documents"])
        target.batch_update_points(collection, update_operations=operations, wait=True)
        with store._connection() as conn:
            conn.executemany(
                "UPDATE knowledge_documents SET metadata_hash=? WHERE id=?", updates,
            )
        state["updated_points"] += updated_points
        state["next_group"] = end
        _write_checkpoint(checkpoint, state)
        start = end
    state["completed"] = True
    _write_checkpoint(checkpoint, state)
    if client is None:
        target.close()
    return state
