from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..services.rag_service import RAGService, chunk_markdown
from .models import KnowledgeRecord
from .storage import DataLayout


def _read_records(path: Path) -> Iterable[KnowledgeRecord]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield KnowledgeRecord.model_validate_json(line)


def _batches(values: Iterable[KnowledgeRecord], size: int) -> Iterable[list[KnowledgeRecord]]:
    batch: list[KnowledgeRecord] = []
    for value in values:
        batch.append(value)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def index_source(
    name: str,
    layout: DataLayout,
    rag: RAGService,
    *,
    accept_unverified_license: bool = False,
    batch_size: int = 24,
) -> dict[str, int | str]:
    path = layout.normalized / f"{name}.jsonl"
    if not path.exists():
        raise RuntimeError(f"请先规范化数据源 {name}。")
    if name == "tp-rag" and not accept_unverified_license:
        raise PermissionError("TP-RAG 建索需要 --accept-unverified-license。")
    run_id, started = str(uuid.uuid4()), datetime.now(timezone.utc).isoformat()
    with rag.store._connection() as conn:
        conn.execute(
            "UPDATE data_sync_runs SET status='interrupted',finished_at=? "
            "WHERE source_dataset=? AND status='indexing'",
            (started, name),
        )
        conn.execute(
            "INSERT INTO data_sync_runs (id,source_dataset,dataset_revision,status,manifest,started_at) VALUES (?,?,?,?,?,?)",
            (run_id, name, None, "indexing", json.dumps({"path": str(path)}), started),
        )
    indexed = skipped = failed = 0
    try:
        for batch in _batches(_read_records(path), batch_size):
            pending: list[KnowledgeRecord] = []
            for record in batch:
                metadata_hash = rag.metadata_hash(
                    title=record.title, city=record.city, source_urls=record.source_urls,
                    license=record.license, source_dataset=record.source_dataset,
                    record_type=record.record_type, rights_status=record.rights_status,
                    published_at=record.published_at, verified_at=record.verified_at,
                    expiry_at=record.expiry_at, dataset_revision=record.dataset_revision,
                    source_query=record.metadata.get("query"),
                    source_list=record.metadata.get("source_list"),
                )
                state = rag.document_state(
                    record.source_dataset, record.external_id, record.content_hash, metadata_hash
                )
                if state == "current":
                    skipped += 1
                    continue
                if state == "metadata_changed":
                    rag.import_document(
                        title=record.title, content=record.content, scope="global",
                        license=record.license, city=record.city,
                        source_url=record.source_urls[0] if record.source_urls else None,
                        source_urls=record.source_urls, external_id=record.external_id,
                        source_dataset=record.source_dataset, record_type=record.record_type,
                        rights_status=record.rights_status, published_at=record.published_at,
                        verified_at=record.verified_at, expiry_at=record.expiry_at,
                        dataset_revision=record.dataset_revision,
                        source_query=record.metadata.get("query"),
                        source_list=record.metadata.get("source_list"),
                    )
                    indexed += 1
                    continue
                pending.append(record)
            chunk_groups = [chunk_markdown(record.content) for record in pending]
            flat_chunks = [chunk for chunks in chunk_groups for chunk in chunks]
            if flat_chunks:
                dense, sparse = rag._embed_documents(flat_chunks)
            else:
                dense, sparse = [], []
            offset = 0
            new_documents = []
            for record, chunks in zip(pending, chunk_groups):
                count = len(chunks)
                try:
                    values = dict(
                        title=record.title, content=record.content, license=record.license,
                        city=record.city, source_url=record.source_urls[0] if record.source_urls else None,
                        source_urls=record.source_urls, external_id=record.external_id,
                        source_dataset=record.source_dataset, record_type=record.record_type,
                        rights_status=record.rights_status, published_at=record.published_at,
                        verified_at=record.verified_at, expiry_at=record.expiry_at,
                        dataset_revision=record.dataset_revision, chunks=chunks,
                        source_query=record.metadata.get("query"),
                        source_list=record.metadata.get("source_list"),
                        dense_vectors=dense[offset:offset + count],
                        sparse_vectors=sparse[offset:offset + count],
                    )
                    if rag.document_exists(record.source_dataset, record.external_id):
                        rag.import_document(
                            scope="global", _chunks=values.pop("chunks"),
                            _dense_vectors=values.pop("dense_vectors"),
                            _sparse_vectors=values.pop("sparse_vectors"), **values,
                        )
                        indexed += 1
                    else:
                        new_documents.append(values)
                except Exception:
                    failed += 1
                    raise
                finally:
                    offset += count
            try:
                indexed += rag.import_new_documents_batch(new_documents)
            except Exception:
                failed += len(new_documents)
                raise
        status = "completed"
    except Exception:
        status = "failed"
        raise
    finally:
        finished = datetime.now(timezone.utc).isoformat()
        with rag.store._connection() as conn:
            conn.execute(
                "UPDATE data_sync_runs SET status=?,record_count=?,finished_at=?,manifest=? WHERE id=?",
                (status, indexed, finished, json.dumps({"indexed": indexed, "skipped": skipped, "failed": failed}), run_id),
            )
    return {"source": name, "indexed": indexed, "skipped": skipped, "failed": failed, "run_id": run_id}
