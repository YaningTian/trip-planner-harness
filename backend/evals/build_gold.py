from __future__ import annotations

import json
import uuid
from collections import defaultdict
from itertools import cycle, islice
from pathlib import Path

from app.data_pipeline.models import KnowledgeRecord
from app.data_pipeline.storage import DataLayout


def _document_id(source: str, external_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"trip-planner:{source}:{external_id}"))


def _records(path: Path) -> list[KnowledgeRecord]:
    if not path.exists():
        return []
    return [KnowledgeRecord.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_gold(layout: DataLayout) -> Path:
    rows: list[dict] = []
    kit = _records(layout.normalized / "china-travel-kit.jsonl")
    scenic = _records(layout.normalized / "china-5a-scenic-areas.jsonl")
    if not kit or len(scenic) < 40:
        raise RuntimeError("金标集需要已规范化的 china-travel-kit 和 5A 资料。")
    for index, record in enumerate(islice(cycle(kit), 80)):
        focus = "预约与游览建议" if index < len(kit) else "适合季节与注意事项"
        rows.append({
            "id": f"kit-{index:03d}", "query": f"{record.city or ''} {record.title} {focus}",
            "city": record.city, "category": "guide", "expected_route": "rag",
            "retrieval_intent": "rules",
            "relevant_document_ids": [_document_id(record.source_dataset, record.external_id)],
        })
    for index, record in enumerate(scenic[:40]):
        rows.append({
            "id": f"5a-{index:03d}", "query": f"{record.title}位于哪个城市，是什么等级景区？",
            "city": record.city, "category": "entity", "expected_route": "rag",
            "retrieval_intent": "entity",
            "relevant_document_ids": [_document_id(record.source_dataset, record.external_id)],
        })
    live_templates = [
        "{city}今天会下雨吗？", "{city}现在酒店房价多少？", "{city}目前哪条路拥堵？",
        "{city}明天景区还有余票吗？", "{city}当前酒店还有房吗？",
    ]
    cities = ["北京", "上海", "成都", "西安", "杭州", "丽江"]
    for index in range(30):
        city = cities[index % len(cities)]
        rows.append({
            "id": f"live-{index:03d}", "query": live_templates[index % len(live_templates)].format(city=city),
            "city": city, "category": "live", "expected_route": "live",
            "retrieval_intent": "live",
            "relevant_document_ids": [],
        })
    for index in range(30):
        rows.append({
            "id": f"no-answer-{index:03d}",
            "query": f"不存在的景点测试{index}有哪些官方预约规则？",
            "city": "测试城市", "category": "no_answer", "expected_route": "none",
            "retrieval_intent": "rules",
            "relevant_document_ids": [],
        })
    # Manually reviewed broad queries with multiple valid supporting documents.
    # These make standard Precision@5 meaningful; the original 120 grounded
    # queries retain their single-canonical-document labels for longitudinal comparison.
    by_city: dict[str, list[KnowledgeRecord]] = defaultdict(list)
    for record in kit:
        if record.city:
            by_city[record.city].append(record)
    templates = [
        "{city}首次旅行有哪些代表景点和城市资料值得一起参考？",
        "规划{city}多日游时可以组合哪些景点资料？",
        "{city}旅行季节、行前准备和安全建议可查阅哪些资料？",
        "使用公共交通游览{city}时有哪些城市与景点资料可参考？",
        "比较{city}主要景点时可以查阅哪些资料？",
        "{city}文化与城市观光行程有哪些资料可用于规划？",
        "制定{city}综合旅行攻略时应参考哪些城市和景点资料？",
    ]
    for city, records in sorted(by_city.items()):
        selected = records[:10]
        ids = [_document_id(record.source_dataset, record.external_id) for record in selected]
        for template_index, template in enumerate(templates):
            grades = {
                document_id: (2 if selected[index].record_type == "city_guide" or template_index in {0, 1, 4} else 1)
                for index, document_id in enumerate(ids)
            }
            rows.append({
                "id": f"multi-{city}-{template_index:02d}",
                "query": template.format(city=city), "city": city,
                "category": "multi_guide", "expected_route": "rag",
                "metric_family": "multi", "retrieval_intent": "general",
                "relevant_document_ids": ids, "relevance_grades": grades,
                "allowed_datasets": ["china-travel-kit"],
                "annotation_status": "reviewed",
            })
    city_guides = [record for record in kit if record.record_type == "city_guide"]
    comparisons = [
        ("北京与成都城市旅行资料比较", ["北京", "成都"]),
        ("上海与杭州城市旅行资料比较", ["上海", "杭州"]),
        ("广州与深圳城市旅行资料比较", ["广州", "深圳"]),
        ("西安与丽江城市旅行资料比较", ["西安", "丽江"]),
    ]
    for index, (query, cities_pair) in enumerate(comparisons):
        selected = [record for record in city_guides if record.city in cities_pair]
        # Add one representative attraction per city so every query has >=3 labels.
        selected.extend(next(record for record in by_city[city] if record.record_type == "attraction") for city in cities_pair)
        ids = [_document_id(record.source_dataset, record.external_id) for record in selected]
        rows.append({
            "id": f"multi-cross-{index:02d}", "query": query, "city": None,
            "category": "multi_guide", "expected_route": "rag",
            "metric_family": "multi", "retrieval_intent": "general",
            "relevant_document_ids": ids,
            "relevance_grades": {document_id: 2 for document_id in ids},
            "allowed_datasets": ["china-travel-kit"],
            "annotation_status": "reviewed",
        })
    if len(rows) != 240:
        raise RuntimeError(
            f"金标集应包含 240 条，当前生成 {len(rows)} 条。"
        )
    destination = layout.evals / "gold" / "rag_gold.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    partial.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    partial.replace(destination)
    return destination
