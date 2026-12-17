"""Grid-search parent trajectory fusion weights from a frozen dev candidate file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def score_rows(rows: list[dict], weights: dict[str, float]) -> tuple[float, float]:
    precision = reciprocal = 0.0
    count = 0
    for row in rows:
        components = row.get("candidate_components") or {}
        if not components:
            continue
        relevant = set(row.get("relevant_document_ids") or [])
        ranked = sorted(
            components,
            key=lambda document_id: sum(
                weights[name] * float(components[document_id].get(name, 0.0))
                for name in weights
            ),
            reverse=True,
        )[:5]
        precision += len(relevant.intersection(ranked)) / 5
        reciprocal += next(
            (1 / (index + 1) for index, item in enumerate(ranked) if item in relevant), 0
        )
        count += 1
    return precision / max(count, 1), reciprocal / max(count, 1)


def tune(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    best = None
    for rrf_units in range(21):
        for reranker_units in range(21 - rrf_units):
            for facet_units in range(21 - rrf_units - reranker_units):
                quality_units = 20 - rrf_units - reranker_units - facet_units
                weights = {
                    "rrf": rrf_units / 20, "reranker": reranker_units / 20,
                    "facets": facet_units / 20, "quality": quality_units / 20,
                }
                precision, mrr = score_rows(rows, weights)
                candidate = (precision, mrr, weights)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
    assert best is not None
    return {
        "queries": len(rows), "step": .05, "precision_at_5": best[0],
        "mrr_at_5": best[1], "weights": best[2],
        "dotenv": {
            "RAG_PLANNING_RRF_WEIGHT": best[2]["rrf"],
            "RAG_PLANNING_RERANKER_WEIGHT": best[2]["reranker"],
            "RAG_PLANNING_FACET_WEIGHT": best[2]["facets"],
            "RAG_PLANNING_QUALITY_WEIGHT": best[2]["quality"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = tune(args.rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
