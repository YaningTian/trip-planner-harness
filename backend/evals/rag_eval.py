"""Run retrieval against the real RAG service and report grouped metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import uuid
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.data_pipeline.storage import data_layout
from app.services.rag_service import (
    RAGService, RetrievalIntent, classify_retrieval_intent, is_live_query,
)
from app.services.trajectory_retrieval import extract_trajectory_facets, infer_query_city


THRESHOLDS = {
    "recall_at_5": .85, "mrr_at_10": .70,
    "ndcg_at_10": .80, "multi_precision_at_5": .60,
}
TP_RAG_THRESHOLDS = {
    "candidate_hit_rate_at_20": .98,
    "multi_hit_rate_at_5": .90,
    "multi_mrr_at_5": .70,
    "multi_ndcg_at_5": .60,
    "multi_precision_at_5": .60,
    "hard_constraint_accuracy": .98,
}
EVALUATION_REVISION = "hierarchical-trajectory-v3-round2"


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    judged = [row for row in rows if row.get("relevant_document_ids")]
    if not judged:
        return {
            "recall_at_5": 0.0, "hit_rate_at_5": 0.0, "mrr_at_10": 0.0,
            "ndcg_at_10": 0.0, "multi_precision_at_5": 0.0,
            "multi_hit_rate_at_5": 0.0, "multi_mrr_at_5": 0.0,
            "multi_ndcg_at_5": 0.0,
            "judged_queries": 0, "ranking_queries": 0, "multi_queries": 0,
        }
    ranking_judged = [row for row in judged if row.get("metric_family") != "multi"]
    recall5 = hit5 = mrr10 = ndcg10 = 0.0
    multi_precision5 = multi_hit5 = multi_mrr5 = multi_ndcg5 = 0.0
    multi_count = 0
    for row in ranking_judged:
        relevant = set(row["relevant_document_ids"])
        retrieved = row["retrieved_document_ids"]
        top5, top10 = retrieved[:5], retrieved[:10]
        hits = len(relevant.intersection(top5))
        recall5 += hits / len(relevant)
        hit5 += float(hits > 0)
        mrr10 += next((1 / (index + 1) for index, item in enumerate(top10) if item in relevant), 0)
        grades = row.get("relevance_grades") or {item: 1 for item in relevant}
        dcg = sum(
            ((2 ** float(grades.get(item, 0)) - 1) / math.log2(index + 2))
            for index, item in enumerate(top10) if item in relevant
        )
        ideal_grades = sorted((float(grades.get(item, 1)) for item in relevant), reverse=True)[:10]
        ideal = sum((2 ** grade - 1) / math.log2(index + 2) for index, grade in enumerate(ideal_grades))
        ndcg10 += dcg / ideal if ideal else 0
    for row in judged:
        if row.get("metric_family") != "multi":
            continue
        relevant = set(row["relevant_document_ids"])
        top5 = row["retrieved_document_ids"][:5]
        hits = len(relevant.intersection(top5))
        multi_precision5 += hits / 5
        multi_hit5 += float(hits > 0)
        multi_mrr5 += next(
            (1 / (index + 1) for index, item in enumerate(top5) if item in relevant), 0
        )
        grades = row.get("relevance_grades") or {item: 1 for item in relevant}
        dcg = sum(
            ((2 ** float(grades.get(item, 0)) - 1) / math.log2(index + 2))
            for index, item in enumerate(top5) if item in relevant
        )
        ideal_grades = sorted(
            (float(grades.get(item, 1)) for item in relevant), reverse=True
        )[:5]
        ideal = sum(
            (2 ** grade - 1) / math.log2(index + 2)
            for index, grade in enumerate(ideal_grades)
        )
        multi_ndcg5 += dcg / ideal if ideal else 0
        multi_count += 1
    count = len(ranking_judged)
    return {
        "recall_at_5": recall5 / max(count, 1), "hit_rate_at_5": hit5 / max(count, 1),
        "mrr_at_10": mrr10 / max(count, 1), "ndcg_at_10": ndcg10 / max(count, 1),
        "multi_precision_at_5": multi_precision5 / max(multi_count, 1),
        "multi_hit_rate_at_5": multi_hit5 / max(multi_count, 1),
        "multi_mrr_at_5": multi_mrr5 / max(multi_count, 1),
        "multi_ndcg_at_5": multi_ndcg5 / max(multi_count, 1),
        "judged_queries": len(judged), "ranking_queries": count, "multi_queries": multi_count,
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def evaluate(path: Path, rag: RAGService, checkpoint_root: Path | None = None) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    settings = get_settings()
    fingerprint = hashlib.sha256(
        (
            path.read_text(encoding="utf-8") + EVALUATION_REVISION
            + rag.collection_name + settings.rag_embedding_model
            + settings.rag_reranker_model + str(settings.rag_min_rerank_score)
            + json.dumps(rag.planning_weights, sort_keys=True)
        ).encode()
    ).hexdigest()[:16]
    checkpoint_dir = (checkpoint_root / fingerprint) if checkpoint_root else None
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    evaluated: list[dict[str, Any]] = []
    for row in rows:
        checkpoint = checkpoint_dir / f"{row['id']}.json" if checkpoint_dir else None
        if checkpoint and checkpoint.exists():
            previous = json.loads(checkpoint.read_text(encoding="utf-8"))
            if previous.get("status", "completed") == "completed":
                evaluated.append(previous)
                continue
        try:
            sources = rag.search(
                row["query"], "evaluation-global", row.get("city"), row.get("retrieval_intent")
            )
            result = {
                **row, "status": "completed", "error": None,
                "retrieved_document_ids": [item.document_id for item in sources],
                "sources": [item.model_dump() for item in sources],
            }
        except Exception as exc:
            result = {
                **row, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:1000],
                "retrieved_document_ids": [], "sources": [],
            }
        if checkpoint:
            partial = checkpoint.with_suffix(".json.partial")
            partial.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
            partial.replace(checkpoint)
        evaluated.append(result)
    successful = [row for row in evaluated if row.get("status", "completed") == "completed"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in successful:
        grouped[row.get("category", "unknown")].append(row)
        by_intent[str(row.get("retrieval_intent") or classify_retrieval_intent(row["query"]).value)].append(row)
        by_city[str(row.get("city") or "__all__")].append(row)
    routing = [row for row in successful if row.get("expected_route") in {"live", "none"}]
    correct_routing = sum(
        (row["expected_route"] == "live" and is_live_query(row["query"]) and not row["retrieved_document_ids"])
        or (row["expected_route"] == "none" and not row["retrieved_document_ids"])
        for row in routing
    )
    cited = [source for row in successful for source in row["sources"]]
    traceable = sum(bool(item.get("source_url") or item.get("source_urls")) for item in cited)
    rules_sources = [
        source for row in successful if row.get("retrieval_intent") == "rules" or "预约" in row["query"]
        for source in row["sources"]
    ]
    verified_rules = sum(source.get("rights_status") in {"verified", "verified_noncommercial"} for source in rules_sources)
    unsafe_tp = sum(
        source.get("source_dataset") == "tp-rag" and not source.get("reference_notice")
        for source in cited
    )
    dataset_counts: dict[str, int] = defaultdict(int)
    record_type_counts: dict[str, int] = defaultdict(int)
    reliability_counts: dict[str, int] = defaultdict(int)
    for source in cited:
        dataset_counts[str(source.get("source_dataset") or "unknown")] += 1
        record_type_counts[str(source.get("record_type") or "unknown")] += 1
        reliability_counts[str(source.get("reliability") or "unknown")] += 1
    return {
        "total": len(rows), "completed": len(successful),
        "failed": len(evaluated) - len(successful),
        "coverage": len(successful) / max(len(rows), 1),
        "overall": metrics(successful),
        "by_category": {name: metrics(values) for name, values in sorted(grouped.items())},
        "by_intent": {name: metrics(values) for name, values in sorted(by_intent.items())},
        "by_city": {name: metrics(values) for name, values in sorted(by_city.items())},
        "retrieved_by_dataset": dict(sorted(dataset_counts.items())),
        "retrieved_by_record_type": dict(sorted(record_type_counts.items())),
        "retrieved_by_reliability": dict(sorted(reliability_counts.items())),
        "no_answer_and_live_accuracy": correct_routing / max(len(routing), 1),
        "citation_traceability": traceable / max(len(cited), 1),
        "verified_rules_source_rate": verified_rules / max(len(rules_sources), 1),
        "tp_rag_missing_warning_count": unsafe_tp,
        "evaluation_revision": EVALUATION_REVISION,
        "rows": evaluated,
    }


def _tp_document_id(external_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"trip-planner:tp-rag:{external_id}"))


def _tp_city(query: str) -> str | None:
    return infer_query_city(query)


def _tp_relevant_ids(query: str, payload: dict[str, Any]) -> list[str]:
    city = _tp_city(query)
    ids: list[str] = []
    for item in payload.get("poi_list_sorted_by_popularity") or payload.get("poi_list") or []:
        if not isinstance(item, dict) or not item.get("名称"):
            continue
        detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
        item_city = item.get("城市") or detail.get("城市") or city
        identity = f"{item_city}:{item['名称']}"
        raw_id = item.get("poi_id") or item.get("id") or item.get("uid")
        external = "poi:" + str(
            raw_id or hashlib.sha256(f"poi:{identity}".encode()).hexdigest()[:24]
        )
        ids.append(_tp_document_id(external))
    for item in payload.get("trajectories_clean") or payload.get("trajectories") or []:
        if not isinstance(item, (dict, list)):
            continue
        canonical = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raw_id = (
            item.get("poi_id") or item.get("id") or item.get("uid")
            if isinstance(item, dict) else None
        )
        external = "trajectory:" + str(
            raw_id or hashlib.sha256(f"trajectory:{canonical}".encode()).hexdigest()[:24]
        )
        ids.append(_tp_document_id(external))
    return list(dict.fromkeys(ids))


def evaluate_tp_rag_full(layout, rag: RAGService, *, split: str = "test",
                         options: dict[str, bool] | None = None) -> dict[str, Any]:
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("TP-RAG 全量检索评测需要 ijson。") from exc
    raw = layout.raw / "tp-rag" / "data" / "data.json"
    if not raw.exists():
        raise RuntimeError("TP-RAG 尚未同步。")
    settings = get_settings()
    options = options or {}
    fingerprint = hashlib.sha256(
        (
            EVALUATION_REVISION + settings.qdrant_collection
            + settings.rag_embedding_model + settings.rag_reranker_model
            + str(settings.rag_min_rerank_score) + rag.collection_name + split
            + json.dumps(rag.planning_weights, sort_keys=True)
            + json.dumps(options, sort_keys=True)
        ).encode()
    ).hexdigest()[:16]
    checkpoint_dir = layout.evals / "checkpoints" / "rag-tp-rag" / fingerprint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with rag.store._connection() as conn:
        profile_rows = conn.execute(
            "SELECT p.document_id,p.features,d.city FROM trajectory_profiles p "
            "JOIN knowledge_documents d ON d.id=p.document_id"
        ).fetchall()
        document_rows = conn.execute(
            "SELECT id,city FROM knowledge_documents WHERE source_dataset='tp-rag'"
        ).fetchall()
    profiles = {str(row["document_id"]): json.loads(row["features"] or "{}") for row in profile_rows}
    document_cities = {str(row["id"]): row["city"] for row in document_rows}
    with raw.open("rb") as handle:
        for query_key, payload in ijson.kvitems(handle, "", use_float=True):
            query = str(payload.get("query") or query_key)
            case_id = hashlib.sha256(query.encode()).hexdigest()[:20]
            bucket = int(hashlib.sha256(query.encode()).hexdigest(), 16) % 10
            if split == "dev" and bucket > 1:
                continue
            if split == "test" and bucket <= 1:
                continue
            checkpoint = checkpoint_dir / f"{case_id}.json"
            if checkpoint.exists():
                rows.append(json.loads(checkpoint.read_text(encoding="utf-8")))
                continue
            relevant = _tp_relevant_ids(query, payload)
            started = time.perf_counter()
            sources = rag.search_tp_candidates(
                query, "evaluation-tp-rag", _tp_city(query), limit=20, **options
            )
            search_ms = (time.perf_counter() - started) * 1000
            query_facets = extract_trajectory_facets(query, city=_tp_city(query))
            retrieved_ids = [source.document_id for source in sources]
            top5 = retrieved_ids[:5]
            applicable = valid = 0
            poi_sets: list[set[str]] = []
            for document_id in top5:
                features = profiles.get(document_id)
                candidate_city = document_cities.get(document_id)
                if query_facets.city and candidate_city:
                    applicable += 1
                    valid += int(
                        query_facets.city in {candidate_city, *(features or {}).get("trajectory_cities", [])}
                    )
                if features and query_facets.travel_days is not None:
                    applicable += 1
                    valid += int(features.get("travel_days") in {
                        query_facets.travel_days - 1, query_facets.travel_days,
                        query_facets.travel_days + 1,
                    })
                if features:
                    poi_sets.append(set(features.get("poi_names") or []))
            duplicate_pairs = pair_count = 0
            for left_index, left in enumerate(poi_sets):
                for right in poi_sets[left_index + 1:]:
                    if not left or not right:
                        continue
                    pair_count += 1
                    duplicate_pairs += int(len(left & right) / len(left | right) > .70)
            row = {
                "id": case_id, "query_hash": hashlib.sha256(query.encode()).hexdigest(),
                "category": "tp-rag", "metric_family": "multi",
                "relevant_document_ids": relevant,
                "retrieved_document_ids": retrieved_ids,
                "candidate_hit_at_20": bool(set(relevant).intersection(retrieved_ids[:20])),
                "constraint_applicable": applicable, "constraint_valid": valid,
                "duplicate_pairs": duplicate_pairs, "pair_count": pair_count,
                "candidate_components": rag.last_candidate_debug,
                "search_ms": search_ms,
            }
            partial = checkpoint.with_name(checkpoint.name + ".partial")
            partial.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            partial.replace(checkpoint)
            rows.append(row)
    overall = metrics(rows)
    overall.update({
        "candidate_hit_rate_at_20": sum(row["candidate_hit_at_20"] for row in rows) / max(len(rows), 1),
        "hard_constraint_accuracy": sum(row["constraint_valid"] for row in rows) / max(sum(row["constraint_applicable"] for row in rows), 1),
        "near_duplicate_rate": sum(row["duplicate_pairs"] for row in rows) / max(sum(row["pair_count"] for row in rows), 1),
        "search_p50_ms": percentile([float(row.get("search_ms", 0)) for row in rows], .50),
        "search_p95_ms": percentile([float(row.get("search_ms", 0)) for row in rows], .95),
    })
    return {"total": len(rows), "split": split, "options": options, "overall": overall, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gold", nargs="?")
    parser.add_argument("--root")
    parser.add_argument("--collection")
    parser.add_argument("--tp-rag-full", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args(argv)
    full_flags = (args.tp_rag_full, args.full, args.confirm_full)
    if any(full_flags) and not all(full_flags):
        raise SystemExit(
            "TP-RAG 全量检索评测必须同时传入 --tp-rag-full --full --confirm-full。"
        )
    layout = data_layout(args.root)
    gold = Path(args.gold) if args.gold else layout.evals / "gold" / "rag_gold.jsonl"
    settings = get_settings()
    settings.qdrant_path = str(layout.qdrant)
    settings.rag_model_cache_dir = str(layout.models)
    rag = RAGService(collection_name=args.collection)
    report = (
        evaluate_tp_rag_full(layout, rag, split=args.split) if args.tp_rag_full
        else evaluate(gold, rag, layout.evals / "checkpoints" / "rag-gold")
    )
    if args.tp_rag_full and args.ablations:
        if args.split != "dev":
            raise SystemExit("消融实验只允许在 --split dev 上运行。")
        variations = {
            "without_facets": {"use_facets": False},
            "without_parent": {"use_parent": False},
            "without_reranker": {"use_reranker": False},
            "without_mmr": {"use_mmr": False},
            "without_raw_fallback": {"allow_raw": False},
        }
        report["ablations"] = {
            name: evaluate_tp_rag_full(
                layout, rag, split="dev", options=options
            )["overall"]
            for name, options in variations.items()
        }
    report_dir = layout.evals / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = report.pop("rows")
    collection_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", rag.collection_name)
    stem = (
        f"tp_rag_{collection_slug}_{args.split}" if args.tp_rag_full
        else f"rag_{collection_slug}"
    )
    previous_summary = report_dir / f"{stem}_summary.json"
    if previous_summary.exists():
        try:
            baseline = json.loads(previous_summary.read_text(encoding="utf-8"))
            previous_metrics = baseline.get("overall", {})
            report["baseline_comparison"] = {
                key: {
                    "previous": previous_metrics.get(key), "current": value,
                    "delta": (
                        value - previous_metrics[key]
                        if isinstance(value, (int, float)) and isinstance(previous_metrics.get(key), (int, float))
                        else None
                    ),
                }
                for key, value in report.get("overall", {}).items()
                if key not in {"judged_queries", "multi_queries"}
            }
        except (OSError, ValueError):
            pass
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rows_content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw_rows)
    (report_dir / f"{stem}_{timestamp}_rows.jsonl").write_text(rows_content, encoding="utf-8")
    (report_dir / f"{stem}_rows.jsonl").write_text(
        rows_content, encoding="utf-8"
    )
    summary_content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (report_dir / f"{stem}_{timestamp}_summary.json").write_text(summary_content, encoding="utf-8")
    (report_dir / f"{stem}_summary.json").write_text(summary_content, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.tp_rag_full:
        failed = any(
            report["overall"][key] < value for key, value in TP_RAG_THRESHOLDS.items()
        )
        failed = failed or report["overall"]["near_duplicate_rate"] > .20
    else:
        failed = any(report["overall"][key] < value for key, value in THRESHOLDS.items())
        failed = failed or report.get("coverage", 0) < .98
        failed = failed or any((
            report["no_answer_and_live_accuracy"] < .90,
            report["citation_traceability"] < .95,
            report["verified_rules_source_rate"] < .95,
            report["tp_rag_missing_warning_count"] != 0,
        ))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
