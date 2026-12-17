"""Deterministic TP-RAG trajectory features and ranking helpers."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


SEASONS = ("春季", "夏季", "秋季", "冬季")
HOLIDAYS = ("春节", "清明", "五一", "端午", "中秋", "国庆", "元旦")
AUDIENCES = ("亲子", "情侣", "单人", "老人", "老年", "家庭", "朋友")
THEME_KEYWORDS = {
    "历史文化": ("历史", "文化", "古迹", "博物馆", "文庙", "古城"),
    "自然风光": ("自然", "山", "湖", "森林", "公园", "海", "瀑布", "草原"),
    "美食": ("美食", "小吃", "餐", "夜市"),
    "艺术科技": ("艺术", "科技", "展览", "创意"),
    "休闲娱乐": ("休闲", "娱乐", "乐园", "度假"),
    "宗教文化": ("宗教", "寺", "庙", "教堂"),
}
_CITY_BOUNDARY = (
    r"端午|春节|清明|五一|中秋|国庆|元旦|春季|夏季|秋季|冬季|亲子|情侣|单人|"
    r"老年|家庭|朋友|历史|文化|自然|城市|美食|休闲|娱乐|艺术|科技|宗教|特种兵|旅游|"
    r"[一二两三四五六七八九十]+(?:天|日)|\d"
)
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def chinese_number(value: str) -> int | None:
    text = value.strip()
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        left, right = text.split("十", 1)
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    if len(text) == 1:
        return _CN_DIGITS.get(text)
    return None


def infer_query_city(query: str) -> str | None:
    """Infer the leading destination used by TP-RAG without an LLM."""
    match = re.match(rf"^(.+?)(?:{_CITY_BOUNDARY})", query.strip())
    if not match:
        return None
    candidate = re.sub(
        r"^(?:请|帮我|给我|想去|计划去|规划|安排)+", "", match.group(1)
    ).strip(" 的，,：:")
    return candidate or None


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, nested in value.items():
            yield str(key)
            yield from _strings(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _strings(nested)


def _trajectory_entities(value: Any) -> tuple[list[str], list[str], int | None]:
    poi_names: list[str] = []
    cities: list[str] = []
    max_day = 0

    def walk(item: Any) -> None:
        nonlocal max_day
        if isinstance(item, dict):
            name = item.get("名称") or item.get("name") or item.get("poi_name")
            if isinstance(name, str) and name.strip():
                poi_names.append(name.strip())
            city = item.get("城市") or item.get("city")
            if isinstance(city, str) and city.strip():
                cities.append(city.strip())
            detail = item.get("detail")
            if isinstance(detail, dict):
                detail_city = detail.get("城市") or detail.get("city")
                if isinstance(detail_city, str) and detail_city.strip():
                    cities.append(detail_city.strip())
            for key, nested in item.items():
                match = re.search(r"第([一二两三四五六七八九十\d]+)天", str(key))
                if match:
                    max_day = max(max_day, chinese_number(match.group(1)) or 0)
                walk(nested)
        elif isinstance(item, list):
            for nested in item:
                walk(nested)

    walk(value)
    return list(dict.fromkeys(poi_names)), list(dict.fromkeys(cities)), max_day or None


@dataclass(slots=True)
class TrajectoryFacets:
    city: str | None = None
    travel_days: int | None = None
    seasons: list[str] = field(default_factory=list)
    holidays: list[str] = field(default_factory=list)
    audiences: list[str] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)
    poi_names: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return {
            "city": self.city, "travel_days": self.travel_days,
            "season": self.seasons, "holiday": self.holidays,
            "audience": self.audiences, "themes": self.themes,
            "poi_names": self.poi_names, "trajectory_cities": self.cities,
        }


def extract_trajectory_facets(query: str, trajectory: Any | None = None,
                              city: str | None = None) -> TrajectoryFacets:
    text = " ".join([query, *list(_strings(trajectory))] if trajectory is not None else [query])
    day_match = re.search(r"([一二两三四五六七八九十\d]+)(?:天|日)(?:游|行程|旅游)?", query)
    query_days = chinese_number(day_match.group(1)) if day_match else None
    poi_names, cities, trajectory_days = _trajectory_entities(trajectory)
    if city and city not in cities:
        cities.insert(0, city)
    themes = [name for name, keywords in THEME_KEYWORDS.items() if any(key in text for key in keywords)]
    audience = [item for item in AUDIENCES if item in query]
    audience = ["老人" if item == "老年" else item for item in audience]
    return TrajectoryFacets(
        city=city or infer_query_city(query) or (cities[0] if cities else None),
        travel_days=query_days or trajectory_days,
        seasons=[item for item in SEASONS if item in query],
        holidays=[item for item in HOLIDAYS if item in query],
        audiences=list(dict.fromkeys(audience)), themes=themes,
        poi_names=poi_names, cities=cities,
    )


def trajectory_summary(query: str, facets: TrajectoryFacets, trajectory: Any) -> str:
    lines = [
        f"# {query}",
        "资料性质：TP-RAG 历史参考资料，不代表当前营业、票价、库存或导航状态。",
        f"城市：{facets.city or '未知'}",
        f"天数：{facets.travel_days or '未标注'}",
        f"季节：{'、'.join(facets.seasons) or '不限'}",
        f"节假日：{'、'.join(facets.holidays) or '不限'}",
        f"同行人：{'、'.join(facets.audiences) or '未标注'}",
        f"主题：{'、'.join(facets.themes) or '综合'}",
        f"主要景点：{'、'.join(facets.poi_names[:24]) or '未提取'}",
    ]
    if isinstance(trajectory, dict):
        for key, value in trajectory.items():
            names, _, _ = _trajectory_entities(value)
            if names:
                lines.append(f"{key}：{'、'.join(names[:12])}")
    return "\n".join(lines)


def facet_hash(summary: str, facets: TrajectoryFacets, quality: str,
               source_queries: list[str], source_lists: list[str]) -> str:
    value = {
        "summary": summary, "facets": facets.as_payload(), "quality": quality,
        "source_queries": sorted(set(source_queries)), "source_lists": sorted(set(source_lists)),
        "version": 1,
    }
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def structured_match(query: TrajectoryFacets, payload: dict[str, Any]) -> float:
    score = 0.0
    weight = 0.0
    if query.travel_days is not None:
        weight += 0.45
        candidate_days = payload.get("travel_days")
        if candidate_days == query.travel_days:
            score += 0.45
        elif isinstance(candidate_days, int) and abs(candidate_days - query.travel_days) == 1:
            score += 0.18
    for field_name, query_values, field_weight in (
        ("season", query.seasons, 0.15), ("holiday", query.holidays, 0.15),
        ("audience", query.audiences, 0.15), ("themes", query.themes, 0.10),
    ):
        if not query_values:
            continue
        weight += field_weight
        candidate_values = set(payload.get(field_name) or [])
        score += field_weight * len(candidate_values.intersection(query_values)) / len(set(query_values))
    return score / weight if weight else 0.5


def poi_jaccard(left: dict[str, Any], right: dict[str, Any]) -> float:
    a, b = set(left.get("poi_names") or []), set(right.get("poi_names") or [])
    return len(a & b) / len(a | b) if a and b else 0.0


def mmr_select(items: list[tuple[float, Any]], limit: int, lambda_value: float = 0.75,
               similarity_threshold: float = 0.70) -> list[tuple[float, Any]]:
    remaining = list(items)
    selected: list[tuple[float, Any]] = []
    while remaining and len(selected) < limit:
        best_index, best_value = 0, float("-inf")
        for index, (relevance, item) in enumerate(remaining):
            payload = getattr(item, "payload", item if isinstance(item, dict) else {}) or {}
            maximum = max((poi_jaccard(
                payload,
                getattr(chosen, "payload", chosen if isinstance(chosen, dict) else {}) or {},
            ) for _, chosen in selected), default=0.0)
            penalty = maximum if maximum > similarity_threshold else maximum * 0.25
            value = lambda_value * relevance - (1 - lambda_value) * penalty
            if value > best_value:
                best_index, best_value = index, value
        relevance, item = remaining.pop(best_index)
        selected.append((relevance, item))
    return selected
