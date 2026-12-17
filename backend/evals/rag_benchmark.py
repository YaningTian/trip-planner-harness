"""Hot-path latency benchmark for Qdrant and the complete RAG pipeline."""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

from app.config import get_settings
from app.data_pipeline.storage import data_layout
from app.services.rag_service import RAGService
from app.services.trajectory_retrieval import infer_query_city


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)] if ordered else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--collection")
    args = parser.parse_args(argv)
    layout = data_layout(args.root)
    settings = get_settings()
    settings.rag_model_cache_dir = str(layout.models)
    gold = [
        json.loads(line) for line in (layout.evals / "gold" / "rag_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("expected_route") == "rag"
    ][:args.runs]
    if not gold:
        raise RuntimeError("没有可用于性能测试的 RAG 金标。")
    rag = RAGService(collection_name=args.collection)
    schema = rag._client().get_collection(rag.collection_name).payload_schema or {}
    if "point_role" in schema:
        try:
            import ijson
            planning = []
            with (layout.raw / "tp-rag" / "data" / "data.json").open("rb") as handle:
                for key, payload in ijson.kvitems(handle, "", use_float=True):
                    query = str(payload.get("query") or key)
                    planning.append({
                        "query": query, "city": infer_query_city(query),
                        "retrieval_intent": "planning",
                    })
                    if len(planning) >= max(1, args.runs // 2):
                        break
            gold = [*gold[:args.runs - len(planning)], *planning]
        except (ImportError, OSError):
            pass
    # Cold start is intentionally excluded from the hot-path SLO.
    rag.search(gold[0]["query"], "benchmark", gold[0].get("city"))
    qdrant_ms: list[float] = []
    full_ms: list[float] = []
    client = rag._client()
    for row in gold:
        dense, sparse = rag._embed_documents([row["query"]])
        prefetch = [Prefetch(query=dense[0], using="dense", limit=20)]
        if sparse[0]:
            indices = sorted(sparse[0])
            prefetch.append(Prefetch(
                query=SparseVector(indices=indices, values=[sparse[0][key] for key in indices]),
                using="sparse", limit=20,
            ))
        started = time.perf_counter()
        client.query_points(
            rag.collection_name, prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF), limit=20, with_payload=True,
        )
        qdrant_ms.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        rag.search(row["query"], "benchmark", row.get("city"), row.get("retrieval_intent"))
        full_ms.append((time.perf_counter() - started) * 1000)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "runs": len(gold),
        "collection": rag.collection_name,
        "qdrant": {"p50_ms": percentile(qdrant_ms, .5), "p95_ms": percentile(qdrant_ms, .95)},
        "full": {"p50_ms": percentile(full_ms, .5), "p95_ms": percentile(full_ms, .95)},
        "targets": {"qdrant_p95_ms": 200, "full_p95_ms": 400},
    }
    reports = layout.evals / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "rag_performance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report["qdrant"]["p95_ms"] >= 200 or report["full"]["p95_ms"] >= 400)


if __name__ == "__main__":
    raise SystemExit(main())
