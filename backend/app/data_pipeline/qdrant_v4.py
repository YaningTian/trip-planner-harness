"""Build the hierarchical travel_knowledge_v4 shadow collection."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation,
    OptimizersConfigDiff, PayloadSchemaType, PointStruct, SparseVector,
)

from ..config import get_settings
from ..services.conversation_service import get_conversation_service
from ..services.rag_service import BGEEmbedder, TP_RAG_NOTICE
from ..services.trajectory_retrieval import TrajectoryFacets, facet_hash
from .models import KnowledgeRecord
from .storage import DataLayout


V4_PAYLOAD_INDEXES = {
    "scope": PayloadSchemaType.KEYWORD,
    "conversation_id": PayloadSchemaType.KEYWORD,
    "document_id": PayloadSchemaType.KEYWORD,
    "city": PayloadSchemaType.KEYWORD,
    "source_dataset": PayloadSchemaType.KEYWORD,
    "record_type": PayloadSchemaType.KEYWORD,
    "rights_status": PayloadSchemaType.KEYWORD,
    "expiry_at": PayloadSchemaType.DATETIME,
    "point_role": PayloadSchemaType.KEYWORD,
    "travel_days": PayloadSchemaType.INTEGER,
    "season": PayloadSchemaType.KEYWORD,
    "holiday": PayloadSchemaType.KEYWORD,
    "audience": PayloadSchemaType.KEYWORD,
    "themes": PayloadSchemaType.KEYWORD,
    "trajectory_quality": PayloadSchemaType.KEYWORD,
}
V4_BUILD_REVISION = "trajectory-parent-v1-city-fix"


def _checkpoint(path: Path, state: dict[str, Any]) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def _profile_payload(metadata: dict[str, Any]) -> dict[str, Any]:
    facets = metadata.get("facets") or {}
    return {
        # Override legacy TP payload cities while copying v3.  Older
        # normalisation treated ``北京三日游`` as a city when no Arabic digit
        # was present; the deterministic profile parser has the corrected city.
        "city": facets.get("city"),
        "travel_days": facets.get("travel_days"),
        "season": list(facets.get("season") or []),
        "holiday": list(facets.get("holiday") or []),
        "audience": list(facets.get("audience") or []),
        "themes": list(facets.get("themes") or []),
        "poi_names": list(facets.get("poi_names") or []),
        "trajectory_cities": list(facets.get("trajectory_cities") or []),
        "trajectory_quality": metadata.get("trajectory_quality") or "raw",
        "source_queries": list(metadata.get("source_queries") or [metadata.get("query")]),
        "source_lists": list(metadata.get("source_lists") or [metadata.get("source_list")]),
    }


def _parent_point(row: Any, dense_vector: list[float], sparse_vector: dict[int, float]) -> PointStruct:
    features = json.loads(row["features"] or "{}")
    urls = json.loads(row["source_urls"] or "[]")
    payload = {
        "document_id": row["document_id"], "point_role": "trajectory_parent",
        "scope": "global", "conversation_id": None,
        "city": features.get("city") or row["city"] or "__global__",
        "source_dataset": "tp-rag", "record_type": "trajectory",
        "source_type": "trajectory", "source_url": row["source_url"],
        "source_urls": urls, "license": row["license"],
        "rights_status": row["rights_status"], "verified_at": row["verified_at"],
        "dataset_revision": row["dataset_revision"], "updated_at": row["updated_at"],
        "title": row["title"], "content": row["summary"],
        "reference_notice": TP_RAG_NOTICE,
        "facet_hash": row["facet_hash"], **features,
    }
    vector: dict[str, Any] = {"dense": dense_vector}
    if sparse_vector:
        indices = sorted(sparse_vector)
        vector["sparse"] = SparseVector(
            indices=indices, values=[sparse_vector[index] for index in indices]
        )
    point_id = str(uuid.uuid5(
        uuid.NAMESPACE_URL, f"{row['document_id']}:trajectory-parent:v1"
    ))
    return PointStruct(id=point_id, vector=vector, payload=payload)


def _refresh_changed_parents(target: QdrantClient, collection: str, rows: list[Any],
                             embedder: Any | None, batch_size: int) -> tuple[int, Any | None]:
    """Re-embed only missing parents or profiles whose facet hash changed."""
    changed: list[Any] = []
    for start in range(0, len(rows), 256):
        group = rows[start:start + 256]
        ids = [str(uuid.uuid5(
            uuid.NAMESPACE_URL, f"{row['document_id']}:trajectory-parent:v1"
        )) for row in group]
        existing = {
            str(point.id): (point.payload or {}).get("facet_hash")
            for point in target.retrieve(collection, ids=ids, with_payload=True, with_vectors=False)
        }
        changed.extend(
            row for row, point_id in zip(group, ids)
            if existing.get(point_id) != row["facet_hash"]
        )
    if not changed:
        return 0, embedder
    embedder = embedder or BGEEmbedder(gpu_limit=get_settings().rag_max_gpus)
    for start in range(0, len(changed), batch_size):
        group = changed[start:start + batch_size]
        dense, sparse = embedder.encode([str(row["summary"]) for row in group])
        target.upsert(
            collection,
            points=[
                _parent_point(row, dense_vector, sparse_vector)
                for row, dense_vector, sparse_vector in zip(group, dense, sparse)
            ],
            wait=True,
        )
    return len(changed), embedder


def _verify_v4(target: QdrantClient, source_collection: str, target_collection: str,
               store: Any, profile_count: int) -> dict[str, int]:
    from qdrant_client.models import Sample, SampleQuery

    source_count = int(target.get_collection(source_collection).points_count or 0)
    target_count = int(target.get_collection(target_collection).points_count or 0)
    expected = source_count + profile_count
    if target_count != expected:
        raise RuntimeError(f"v4 点数不一致：expected={expected}, actual={target_count}")
    with store._connection() as conn:
        sqlite_chunks = int(conn.execute(
            "SELECT COALESCE(SUM(chunk_count),0) FROM knowledge_documents"
        ).fetchone()[0])
        sqlite_profiles = int(conn.execute(
            "SELECT COUNT(*) FROM trajectory_profiles"
        ).fetchone()[0])
    if sqlite_chunks != source_count or sqlite_profiles != profile_count:
        raise RuntimeError(
            "v4 与 SQLite 计数不一致："
            f"chunks={sqlite_chunks}/{source_count}, profiles={sqlite_profiles}/{profile_count}"
        )
    samples = target.query_points(
        source_collection, query=SampleQuery(sample=Sample.RANDOM), limit=16,
        with_payload=True, with_vectors=True,
    ).points
    copied = {
        str(point.id): point for point in target.retrieve(
            target_collection, ids=[point.id for point in samples],
            with_payload=True, with_vectors=True,
        )
    }

    def vector_value(value: Any) -> str:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            default=lambda item: item.model_dump() if hasattr(item, "model_dump") else str(item),
        )

    for source in samples:
        target_point = copied.get(str(source.id))
        if target_point is None or vector_value(source.vector) != vector_value(target_point.vector):
            raise RuntimeError(f"v4 随机向量校验失败：{source.id}")
        if (source.payload or {}).get("document_id") != (target_point.payload or {}).get("document_id"):
            raise RuntimeError(f"v4 随机 payload 校验失败：{source.id}")
    return {
        "source_points": source_count, "target_points": target_count,
        "sqlite_chunks": sqlite_chunks, "profile_count": profile_count,
        "sampled_vectors": len(samples),
    }


def sync_trajectory_profiles(layout: DataLayout, store: Any | None = None) -> int:
    normalized = layout.normalized / "tp-rag.jsonl"
    if not normalized.exists():
        raise RuntimeError("请先运行 normalize tp-rag。")
    store = store or get_conversation_service()
    with store._connection() as conn:
        mapping = {
            str(row["external_id"]): str(row["id"])
            for row in conn.execute(
                "SELECT id,external_id FROM knowledge_documents "
                "WHERE source_dataset='tp-rag' AND record_type='trajectory'"
            ).fetchall()
        }
    now = datetime.now(timezone.utc).isoformat()
    rows: list[tuple[Any, ...]] = []
    with normalized.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = KnowledgeRecord.model_validate_json(line)
            if record.record_type != "trajectory" or record.external_id not in mapping:
                continue
            metadata = record.metadata
            summary = str(metadata.get("parent_summary") or record.content[:2000])
            payload = _profile_payload(metadata)
            facets_value = metadata.get("facets") or {}
            facets = TrajectoryFacets(
                city=facets_value.get("city"), travel_days=facets_value.get("travel_days"),
                seasons=list(facets_value.get("season") or []),
                holidays=list(facets_value.get("holiday") or []),
                audiences=list(facets_value.get("audience") or []),
                themes=list(facets_value.get("themes") or []),
                poi_names=list(facets_value.get("poi_names") or []),
                cities=list(facets_value.get("trajectory_cities") or []),
            )
            source_queries = payload["source_queries"]
            source_lists = payload["source_lists"]
            profile_hash = facet_hash(
                summary, facets, payload["trajectory_quality"], source_queries, source_lists
            )
            rows.append((
                mapping[record.external_id], summary,
                json.dumps(payload, ensure_ascii=False), payload["trajectory_quality"],
                json.dumps(source_queries, ensure_ascii=False),
                json.dumps(source_lists, ensure_ascii=False), profile_hash, 1, now,
            ))
    with store._connection() as conn:
        conn.executemany(
            "INSERT INTO trajectory_profiles "
            "(document_id,summary,features,quality,source_queries,source_lists,facet_hash,profile_version,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(document_id) DO UPDATE SET "
            "summary=excluded.summary,features=excluded.features,quality=excluded.quality,"
            "source_queries=excluded.source_queries,source_lists=excluded.source_lists,"
            "facet_hash=excluded.facet_hash,profile_version=excluded.profile_version,updated_at=excluded.updated_at",
            rows,
        )
    return len(rows)


def build_v4(
    layout: DataLayout, *, url: str = "http://127.0.0.1:6333",
    source_collection: str = "travel_knowledge_v3",
    target_collection: str = "travel_knowledge_v4", batch_size: int = 256,
    parent_batch_size: int = 32, client: QdrantClient | None = None,
    store: Any | None = None, embedder: Any | None = None,
    max_copy_batches: int | None = None, max_parent_batches: int | None = None,
) -> dict[str, Any]:
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("v4 影子构建只允许连接本机 Qdrant。")
    store = store or get_conversation_service()
    profile_count = sync_trajectory_profiles(layout, store)
    target = client or QdrantClient(url=url, timeout=180, trust_env=False)
    source_info = target.get_collection(source_collection)
    if not target.collection_exists(target_collection):
        target.create_collection(
            target_collection, vectors_config=source_info.config.params.vectors,
            sparse_vectors_config=source_info.config.params.sparse_vectors,
            on_disk_payload=True,
            optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
        )
    checkpoint_path = layout.evals / "checkpoints" / "qdrant-v4-build.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "build_revision": V4_BUILD_REVISION,
        "source_collection": source_collection, "target_collection": target_collection,
        "stage": "copy", "copy_offset": None, "copied_points": 0,
        "parent_index": 0, "parent_points": 0, "completed": False,
    }
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("source_collection") == source_collection and saved.get("target_collection") == target_collection:
            if saved.get("build_revision") != V4_BUILD_REVISION:
                raise RuntimeError(
                    "v4 构建规则已变化，请删除仅部分构建的影子集合与 checkpoint 后重试。"
                )
            state.update(saved)
    with store._connection() as conn:
        profile_rows = conn.execute(
            "SELECT p.*,d.title,d.city,d.source_url,d.source_urls,d.license,d.rights_status,"
            "d.verified_at,d.dataset_revision,d.updated_at "
            "FROM trajectory_profiles p JOIN knowledge_documents d ON d.id=p.document_id "
            "ORDER BY p.document_id"
        ).fetchall()
    profile_map = {
        str(row["document_id"]): {
            **json.loads(row["features"] or "{}"), "facet_hash": row["facet_hash"],
        }
        for row in profile_rows
    }
    if state.get("completed"):
        refreshed, embedder = _refresh_changed_parents(
            target, target_collection, profile_rows, embedder, parent_batch_size
        )
        state["refreshed_parent_points"] = refreshed
        # Child chunks are retrieved only after their parent document ID is
        # selected.  They deliberately retain their immutable source payload;
        # routing facets live on the parent points, where city/day filtering
        # occurs.  This avoids tens of thousands of redundant filtered writes.
        state["refreshed_child_documents"] = 0
        state["profile_count"] = profile_count
        state["validation"] = _verify_v4(
            target, source_collection, target_collection, store, profile_count
        )
        _checkpoint(checkpoint_path, state)
        if client is None:
            target.close()
        return state
    copy_batches = 0
    while state["stage"] == "copy":
        points, next_offset = target.scroll(
            source_collection, limit=batch_size, offset=state["copy_offset"],
            with_payload=True, with_vectors=True,
        )
        output: list[PointStruct] = []
        for point in points:
            payload = dict(point.payload or {})
            payload["point_role"] = "chunk"
            if payload.get("record_type") == "trajectory":
                payload.update(profile_map.get(str(payload.get("document_id")), {}))
            output.append(PointStruct(id=point.id, vector=point.vector, payload=payload))
        if output:
            target.upsert(target_collection, points=output, wait=True)
            state["copied_points"] += len(output)
        state["copy_offset"] = str(next_offset) if next_offset is not None else None
        if next_offset is None:
            state["stage"] = "parents"
        _checkpoint(checkpoint_path, state)
        copy_batches += 1
        if max_copy_batches is not None and copy_batches >= max_copy_batches and state["stage"] == "copy":
            if client is None:
                target.close()
            return state

    embedder = embedder or BGEEmbedder(gpu_limit=get_settings().rag_max_gpus)
    parent_batches = 0
    while state["stage"] == "parents" and state["parent_index"] < len(profile_rows):
        rows = profile_rows[state["parent_index"]:state["parent_index"] + parent_batch_size]
        summaries = [str(row["summary"]) for row in rows]
        dense, sparse = embedder.encode(summaries)
        points = [
            _parent_point(row, dense_vector, sparse_vector)
            for row, dense_vector, sparse_vector in zip(rows, dense, sparse)
        ]
        target.upsert(target_collection, points=points, wait=True)
        state["parent_index"] += len(rows)
        state["parent_points"] += len(points)
        _checkpoint(checkpoint_path, state)
        parent_batches += 1
        if max_parent_batches is not None and parent_batches >= max_parent_batches:
            if client is None:
                target.close()
            return state

    if state["stage"] == "parents":
        state["stage"] = "optimizing"
        for field, schema in V4_PAYLOAD_INDEXES.items():
            target.create_payload_index(target_collection, field, field_schema=schema, wait=True)
        target.update_collection(
            target_collection, optimizers_config=OptimizersConfigDiff(indexing_threshold=20000)
        )
        _checkpoint(checkpoint_path, state)
    if state["stage"] == "optimizing":
        for _ in range(720):
            info = target.get_collection(target_collection)
            if str(info.status).lower().endswith("green") and str(info.optimizer_status).lower().endswith("ok"):
                break
            time.sleep(5)
        else:
            raise TimeoutError("v4 Qdrant 优化在一小时内未完成。")
        validation = _verify_v4(
            target, source_collection, target_collection, store, profile_count
        )
        state.update({
            "stage": "complete", "completed": True,
            "source_points": validation["source_points"],
            "profile_count": profile_count, "target_points": validation["target_points"],
            "validation": validation,
        })
        _checkpoint(checkpoint_path, state)
    if client is None:
        target.close()
    return state


def switch_v4_alias(
    layout: DataLayout, *, url: str = "http://127.0.0.1:6333",
    target_collection: str = "travel_knowledge_v4",
    alias: str = "travel_knowledge_current",
) -> dict[str, Any]:
    """Switch only after two passing quality rounds and a passing hot benchmark."""
    reports = layout.evals / "reports"
    tp_reports = sorted(reports.glob(f"tp_rag_{target_collection}_test_*_summary.json"))
    gold_reports = sorted(reports.glob(f"rag_{target_collection}_*_summary.json"))

    def tp_pass(path: Path) -> bool:
        values = json.loads(path.read_text(encoding="utf-8"))["overall"]
        return all((
            values.get("candidate_hit_rate_at_20", 0) >= .98,
            values.get("multi_precision_at_5", 0) >= .60,
            values.get("multi_hit_rate_at_5", 0) >= .90,
            values.get("multi_mrr_at_5", 0) >= .70,
            values.get("multi_ndcg_at_5", 0) >= .60,
            values.get("hard_constraint_accuracy", 0) >= .98,
            values.get("near_duplicate_rate", 1) <= .20,
        ))

    def gold_pass(path: Path) -> bool:
        report = json.loads(path.read_text(encoding="utf-8"))
        values = report["overall"]
        return all((
            values.get("recall_at_5", 0) >= .85, values.get("mrr_at_10", 0) >= .70,
            values.get("ndcg_at_10", 0) >= .80,
            values.get("multi_precision_at_5", 0) >= .60,
            report.get("citation_traceability", 0) >= .95,
            report.get("verified_rules_source_rate", 0) >= .95,
            report.get("tp_rag_missing_warning_count", 1) == 0,
        ))

    passing_tp = tp_reports[-2:] if len(tp_reports) >= 2 and all(tp_pass(path) for path in tp_reports[-2:]) else []
    passing_gold = gold_reports[-2:] if len(gold_reports) >= 2 and all(gold_pass(path) for path in gold_reports[-2:]) else []
    if len(passing_tp) < 2 or len(passing_gold) < 2:
        raise RuntimeError("v4 尚未完成连续两轮 TP 与 240 金标质量门禁。")
    performance_path = reports / "rag_performance.json"
    if not performance_path.exists():
        raise RuntimeError("缺少 v4 热路径性能报告。")
    performance = json.loads(performance_path.read_text(encoding="utf-8"))
    if performance.get("collection") != target_collection or any((
        performance.get("qdrant", {}).get("p95_ms", 1e9) >= 200,
        performance.get("full", {}).get("p95_ms", 1e9) >= 400,
    )):
        raise RuntimeError("v4 热路径性能门禁未通过。")
    client = QdrantClient(url=url, timeout=120, trust_env=False)
    info = client.get_collection(target_collection)
    if not str(info.status).lower().endswith("green"):
        raise RuntimeError("v4 集合尚未达到 green。")
    aliases = {item.alias_name for item in client.get_aliases().aliases}
    operations: list[Any] = []
    if alias in aliases:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
    operations.append(CreateAliasOperation(create_alias=CreateAlias(
        collection_name=target_collection, alias_name=alias,
    )))
    client.update_collection_aliases(operations)
    client.close()
    result = {
        "alias": alias, "collection": target_collection,
        "tp_reports": [str(path) for path in passing_tp[-2:]],
        "gold_reports": [str(path) for path in passing_gold[-2:]],
        "performance_report": str(performance_path),
        "switched_at": datetime.now(timezone.utc).isoformat(),
    }
    output = reports / "qdrant-v4-switch.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
