from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .models import KnowledgeRecord
from .storage import DataLayout
from ..services.trajectory_retrieval import (
    TrajectoryFacets, extract_trajectory_facets, infer_query_city, trajectory_summary,
)
from .sync import load_sources


URL_PATTERN = re.compile(r"https?://[^\s\]\[\"'<>]+")


def _read_json_records(path: Path) -> Iterable[Any]:
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(value, list):
        yield from value
    elif isinstance(value, dict):
        for key in ("records", "data", "items", "areas"):
            if isinstance(value.get(key), list):
                yield from value[key]
                return
        yield value


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _localized(value: Any) -> str | None:
    if isinstance(value, dict):
        nested = _first(value, "zh", "zh_cn", "en", "name")
        return str(nested).strip() if nested not in (None, "") else None
    return str(value).strip() if value not in (None, "") else None


def _urls(value: Any) -> list[str]:
    found = URL_PATTERN.findall(json.dumps(value, ensure_ascii=False))
    return list(dict.fromkeys(url.rstrip(".,;)\"") for url in found))


def _markdown(value: Any, *, level: int = 2) -> str:
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if item in (None, "", [], {}) or key in {"id", "slug"}:
                continue
            label = str(key).replace("_", " ")
            if isinstance(item, (dict, list)):
                lines.append(f"{'#' * min(level, 5)} {label}")
                lines.append(_markdown(item, level=level + 1))
            else:
                lines.append(f"- {label}: {item}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(_markdown(item, level=level))
            else:
                lines.append(f"- {item}")
    else:
        lines.append(str(value))
    return "\n".join(line for line in lines if line.strip())


def _stable_id(prefix: str, value: Any) -> str:
    raw = str(value)
    return raw if raw else hashlib.sha256(prefix.encode()).hexdigest()[:20]


def _lock_revision(layout: DataLayout, source: str) -> str:
    lock = layout.manifests / f"{source}.lock.json"
    if not lock.exists():
        raise RuntimeError(f"请先同步数据源 {source}。")
    return str(json.loads(lock.read_text(encoding="utf-8"))["resolved_revision"])


def normalize_china_5a(layout: DataLayout) -> Iterable[KnowledgeRecord]:
    source, root = "china-5a-scenic-areas", layout.raw / "china-5a-scenic-areas"
    revision = _lock_revision(layout, source)
    candidates = list(root.rglob("china-5a-scenic-areas.json"))
    if not candidates:
        candidates = [path for path in root.rglob("*.json") if "package" not in path.name]
    if not candidates:
        raise RuntimeError("5A 景区数据中未找到 JSON。")
    for item in _read_json_records(candidates[0]):
        if not isinstance(item, dict):
            continue
        name = str(_first(item, "name_zh", "name", "title") or "").strip()
        if not name:
            continue
        city = _first(item, "city_zh", "city")
        source_urls = [url for url in (_first(item, "profile_url"), _first(item, "guide_url")) if url]
        coordinate = None
        if item.get("latitude") is not None and item.get("longitude") is not None:
            coordinate = {"latitude": float(item["latitude"]), "longitude": float(item["longitude"])}
        content = (
            f"# {name}\n"
            f"- 英文名：{item.get('name_en') or '未提供'}\n"
            f"- 拼音：{item.get('pinyin') or '未提供'}\n"
            f"- 省份：{item.get('province_zh') or '未提供'}\n"
            f"- 城市：{city or '未提供'}\n"
            f"- 景区等级：{item.get('grade') or '5A'}\n"
            f"- 代表坐标：{item.get('latitude')}, {item.get('longitude')}\n"
            f"- 坐标来源：{item.get('coordinate_source') or '未提供'}\n\n"
            "注意：此坐标是景区代表点，不是边界；营业时间、票价和预约要求需在出行前向官方或实时服务复核。"
        )
        yield KnowledgeRecord(
            external_id=str(item.get("slug") or _stable_id(source, name)),
            source_dataset=source, record_type="scenic_area", city=str(city) if city else None,
            title=name, content=content, source_urls=source_urls,
            license="CC-BY-SA-4.0", rights_status="verified",
            dataset_revision=revision, coordinates=coordinate,
            metadata={"grade": item.get("grade"), "coordinate_source": item.get("coordinate_source")},
        )


def _place_records(container: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for key in ("attractions", "places", "spots", "pois"):
        values = container.get(key)
        if isinstance(values, list):
            for item in values:
                if isinstance(item, dict):
                    yield key, item
    for value in container.values():
        if isinstance(value, dict):
            yield from _place_records(value)


def normalize_china_travel_kit(layout: DataLayout) -> Iterable[KnowledgeRecord]:
    source, root = "china-travel-kit", layout.raw / "china-travel-kit"
    revision = _lock_revision(layout, source)
    aggregated: dict[str, tuple[KnowledgeRecord, Any | None]] = {}
    for path in sorted((root / "data").rglob("*.json")):
        if "schema" in path.parts or path.name.startswith("integrity"):
            continue
        for container in _read_json_records(path):
            if not isinstance(container, dict):
                continue
            city = _localized(_first(container, "city_zh", "city", "name_zh", "name"))
            for record_type, item in _place_records(container):
                title = _localized(_first(item, "name_zh", "name", "title", "name_en")) or ""
                if not title:
                    continue
                external_id = str(_first(item, "id", "slug") or _stable_id(source, f"{city}:{title}"))
                if external_id in seen:
                    continue
                seen.add(external_id)
                urls = _urls(item)
                verified = _first(item, "last_verified", "verified_at", "updated_at")
                location = item.get("location") if isinstance(item.get("location"), dict) else {}
                coordinates = None
                if location.get("lat") is not None and location.get("lng") is not None:
                    coordinates = {"latitude": float(location["lat"]), "longitude": float(location["lng"])}
                yield KnowledgeRecord(
                    external_id=external_id, source_dataset=source,
                    record_type="attraction" if record_type in {"attractions", "spots"} else "place",
                    city=str(city) if city else None, title=title,
                    content=f"# {title}\n\n{_markdown(item)}",
                    source_urls=urls, license="CC-BY-SA-4.0", rights_status="verified",
                    verified_at=str(verified) if verified else None, dataset_revision=revision,
                    coordinates=coordinates,
                    metadata={"source_file": str(path.relative_to(root))},
                )
            # City-level stable guidance is useful even when the schema has no POI list.
            overview = {key: value for key, value in container.items() if key not in {"attractions", "places", "spots", "pois"}}
            if city and overview:
                external_id = f"city:{path.stem}"
                if external_id not in seen:
                    seen.add(external_id)
                    yield KnowledgeRecord(
                        external_id=external_id, source_dataset=source, record_type="city_guide",
                        city=str(city), title=f"{city}旅行指南", content=f"# {city}旅行指南\n\n{_markdown(overview)}",
                        source_urls=_urls(overview), license="CC-BY-SA-4.0", rights_status="verified",
                        verified_at=str(_first(container, "last_verified", "updated_at") or "") or None,
                        dataset_revision=revision, metadata={"source_file": str(path.relative_to(root))},
                    )


def _tp_records(value: Any, path: Path) -> Iterable[tuple[str, dict[str, Any]]]:
    records = value if isinstance(value, list) else [value]
    for item in records:
        if not isinstance(item, dict):
            continue
        route = _first(item, "trajectory", "trajectories", "route", "routes", "itinerary", "plan")
        name = _first(item, "poi_name", "name", "title")
        has_location = any(key in item for key in ("longitude", "latitude", "location", "address", "coordinate"))
        if route is not None:
            yield "trajectory", item
        elif name and has_location:
            yield "poi", item
        else:
            for nested in item.values():
                if isinstance(nested, (dict, list)):
                    yield from _tp_records(nested, path)


def normalize_tp_rag(layout: DataLayout) -> Iterable[KnowledgeRecord]:
    source, root = "tp-rag", layout.raw / "tp-rag" / "data"
    revision = _lock_revision(layout, source)
    provenance_urls = [
        f"https://github.com/usail-hkust/TP-RAG/tree/{revision}",
        "https://github.com/usail-hkust/TP-RAG",
    ]
    if not root.exists():
        raise RuntimeError("TP-RAG 数据未解压，请先执行 sync tp-rag。")
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("规范化 TP-RAG 需要 ijson，请安装 backend/requirements.txt。") from exc

    # Keep the first canonical record and merge provenance from every query/list
    # that contains the same POI or trajectory.
    aggregated: dict[str, tuple[KnowledgeRecord, Any | None]] = {}
    for path in sorted([*root.rglob("*.json"), *root.rglob("*.jsonl")]):
        if path.suffix.lower() == ".jsonl":
            entries = ((str(index), value) for index, value in enumerate(_read_json_records(path)))
        else:
            def stream_entries() -> Iterable[tuple[str, Any]]:
                with path.open("rb") as handle:
                    yield from ijson.kvitems(handle, "", use_float=True)
            entries = stream_entries()
        for query_key, value in entries:
            if not isinstance(value, dict):
                continue
            query = str(value.get("query") or query_key)
            # TP-RAG queries commonly start with the city followed by a travel
            # condition (for example ``北京三日游``).  Do not require Arabic
            # digits here or the whole query becomes a bogus city payload.
            query_city = infer_query_city(query)
            for list_name, record_type in (
                ("poi_list_sorted_by_popularity", "poi"),
                ("poi_list", "poi"),
                ("trajectories_clean", "trajectory"),
                ("trajectories", "trajectory"),
            ):
                values = value.get(list_name)
                if not isinstance(values, list):
                    continue
                for index, item in enumerate(values):
                    if not isinstance(item, (dict, list)):
                        continue
                    if isinstance(item, dict):
                        title = str(_first(item, "poi_name", "name", "title", "名称") or query)
                        detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
                        city = _first(item, "city", "destination", "target_city", "城市") or _first(detail, "city", "城市") or query_city
                        raw_id = _first(item, "poi_id", "id", "uid")
                    else:
                        title, city, raw_id = query, query_city, None
                    canonical = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    identity = f"{city}:{title}" if record_type == "poi" else canonical
                    external_id = str(raw_id or hashlib.sha256(f"{record_type}:{identity}".encode()).hexdigest()[:24])
                    dedupe_key = f"{record_type}:{external_id}"
                    coordinates = None
                    coordinate_source = detail or item if isinstance(item, dict) else {}
                    longitude = _first(coordinate_source, "longitude", "经度")
                    latitude = _first(coordinate_source, "latitude", "纬度")
                    if longitude is not None and latitude is not None:
                        coordinates = {"longitude": float(longitude), "latitude": float(latitude)}
                    facets = (
                        extract_trajectory_facets(query, item, str(city) if city else None)
                        if record_type == "trajectory" else None
                    )
                    metadata: dict[str, Any] = {
                        "source_file": str(path.relative_to(root)), "query": query,
                        "source_list": list_name, "source_queries": [query],
                        "source_lists": [list_name],
                    }
                    if facets is not None:
                        metadata.update({
                            "facets": facets.as_payload(),
                            "trajectory_quality": "clean" if list_name == "trajectories_clean" else "raw",
                            "parent_summary": trajectory_summary(query, facets, item),
                        })
                    record = KnowledgeRecord(
                        external_id=dedupe_key, source_dataset=source, record_type=record_type,
                        city=str(city) if city else None, title=title,
                        content=(
                            f"# {title}\n\n"
                            "资料性质：TP-RAG 历史参考资料，不代表当前营业、票价、库存或导航状态。\n\n"
                            f"{_markdown(item)}"
                        ),
                        source_urls=provenance_urls, license="UNVERIFIED", rights_status="unverified",
                        dataset_revision=revision, coordinates=coordinates,
                        metadata=metadata,
                    )
                    previous = aggregated.get(dedupe_key)
                    if previous is None:
                        aggregated[dedupe_key] = (record, item if record_type == "trajectory" else None)
                        continue
                    existing, original_item = previous
                    source_queries = list(dict.fromkeys([
                        *(existing.metadata.get("source_queries") or [existing.metadata.get("query")]), query,
                    ]))
                    source_lists = list(dict.fromkeys([
                        *(existing.metadata.get("source_lists") or [existing.metadata.get("source_list")]), list_name,
                    ]))
                    existing.metadata["source_queries"] = source_queries
                    existing.metadata["source_lists"] = source_lists
                    if record_type == "trajectory":
                        old = existing.metadata.get("facets") or {}
                        new = facets.as_payload() if facets else {}
                        merged = TrajectoryFacets(
                            city=old.get("city") or new.get("city"),
                            travel_days=old.get("travel_days") or new.get("travel_days"),
                            seasons=list(dict.fromkeys([*(old.get("season") or []), *(new.get("season") or [])])),
                            holidays=list(dict.fromkeys([*(old.get("holiday") or []), *(new.get("holiday") or [])])),
                            audiences=list(dict.fromkeys([*(old.get("audience") or []), *(new.get("audience") or [])])),
                            themes=list(dict.fromkeys([*(old.get("themes") or []), *(new.get("themes") or [])])),
                            poi_names=list(dict.fromkeys([*(old.get("poi_names") or []), *(new.get("poi_names") or [])])),
                            cities=list(dict.fromkeys([*(old.get("trajectory_cities") or []), *(new.get("trajectory_cities") or [])])),
                        )
                        existing.metadata["facets"] = merged.as_payload()
                        if list_name == "trajectories_clean":
                            existing.metadata["trajectory_quality"] = "clean"
                        existing.metadata["parent_summary"] = trajectory_summary(
                            source_queries[0], merged, original_item or item
                        )

    yield from (record for record, _ in aggregated.values())


NORMALIZERS = {
    "china-travel-kit": normalize_china_travel_kit,
    "china-5a-scenic-areas": normalize_china_5a,
    "tp-rag": normalize_tp_rag,
}


def normalize_source(name: str, layout: DataLayout, *, accept_unverified_license: bool = False) -> dict[str, Any]:
    sources = load_sources()
    source = sources.get(name)
    if source is None or name not in NORMALIZERS:
        raise ValueError(f"数据源 {name} 不支持知识库规范化。")
    if source["rights_status"] == "unverified" and not accept_unverified_license:
        raise PermissionError(f"{name} 需要 --accept-unverified-license。")
    destination = layout.normalized / f"{name}.jsonl"
    partial = destination.with_name(destination.name + ".partial")
    count = 0
    with partial.open("w", encoding="utf-8") as output:
        for record in NORMALIZERS[name](layout):
            output.write(record.model_dump_json() + "\n")
            count += 1
    partial.replace(destination)
    return {"source": name, "records": count, "path": str(destination)}
