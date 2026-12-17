import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents.trip_planner_agent import MultiAgentTripPlanner
from app.models.schemas import Location, POIInfo, TripPlan, TripRequest, WeatherInfo
from app.services.conversation_assistant import ConversationAssistant
from app.services.conversation_service import ConversationService
from app.services.ttl_cache import TTLCache
from app.agent_runtime.llm import LLMClient


def poi(identifier: str, name: str) -> POIInfo:
    return POIInfo(id=identifier, name=name, type="测试", address=f"{name}地址", location=Location(longitude=116.4, latitude=39.9))


def request() -> TripRequest:
    return TripRequest(city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
                       transportation="公共交通", accommodation="经济型酒店")


def draft() -> dict:
    return {
        "city": "北京", "start_date": "2026-11-01", "end_date": "2026-11-01",
        "days": [{
            "date": "2026-11-01", "day_index": 0, "description": "一日游",
            "transportation": "公共交通", "accommodation": "经济型酒店",
            "hotel": {"poi_id": "h1", "name": "测试酒店"},
            "attractions": [{"poi_id": "a1", "name": "测试景点", "address": "", "location": {"longitude": 0, "latitude": 0}, "visit_duration": 120, "description": "游览"}],
            "meals": [{"type": kind, "poi_id": "m1", "name": "测试餐厅"} for kind in ("breakfast", "lunch", "dinner")],
        }],
        "overall_suggestions": "提前出发",
    }


def test_retrieval_categories_run_in_parallel_and_emit_progress():
    planner = object.__new__(MultiAgentTripPlanner)

    def delayed(value):
        time.sleep(0.12)
        return value

    planner._search_attractions = lambda _request: delayed([poi("a1", "测试景点")])
    planner._search_food = lambda _request: delayed([poi("m1", "测试餐厅")])
    planner._cached_weather = lambda _city: delayed([WeatherInfo(date="2026-11-01", day_weather="晴")])
    planner._cached_pois = lambda *_args: delayed([poi("h1", "测试酒店")])
    planner.hotel_service = SimpleNamespace()
    planner.llm = type("LLM", (), {"complete_json": lambda self, _messages: draft()})()
    events = []

    started = time.monotonic()
    plan = planner.plan_trip(request(), knowledge_loader=lambda: delayed([]), progress=lambda *event: events.append(event))
    elapsed = time.monotonic() - started

    assert plan.city == "北京"
    assert elapsed < 0.35  # The same-day request's four 120ms jobs should overlap.
    assert ("poi", "景点与餐饮查询完成", "completed") in events
    assert ("weather_hotel", "天气查询完成", "completed") in events
    assert any(event[0] == "validating" and event[2] == "completed" for event in events)


def test_ttl_cache_hits_expires_and_never_caches_errors():
    now = [100.0]
    cache = TTLCache(max_entries=2, clock=lambda: now[0])
    calls = []
    loader = lambda: calls.append("load") or {"value": 1}
    assert cache.get_or_load(("poi", "北京"), 10, loader)[1] is False
    assert cache.get_or_load(("poi", "北京"), 10, loader)[1] is True
    assert len(calls) == 1
    now[0] += 11
    assert cache.get_or_load(("poi", "北京"), 10, loader)[1] is False
    assert len(calls) == 2

    failures = []
    def broken():
        failures.append(1)
        raise RuntimeError("provider failed")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cache.get_or_load(("poi", "上海"), 10, broken)
    assert len(failures) == 2


def test_provider_cache_separates_cities():
    planner = object.__new__(MultiAgentTripPlanner)
    planner.provider_cache = TTLCache()
    calls = []
    service = SimpleNamespace(search_poi=lambda keyword, city: calls.append((keyword, city)) or [poi(city, city)])
    planner._cached_pois("hotel", service, "酒店", "北京")
    planner._cached_pois("hotel", service, "酒店", "北京")
    planner._cached_pois("hotel", service, "酒店", "上海")
    assert calls == [("酒店", "北京"), ("酒店", "上海")]


def test_classifier_uses_compact_plan_instead_of_full_plan(tmp_path: Path):
    store = ConversationService(str(tmp_path / "compact.db"))
    assistant = ConversationAssistant.__new__(ConversationAssistant)
    captured = []
    assistant.llm = type("LLM", (), {"complete_json": lambda self, messages: captured.extend(messages) or {"intent": "question"}})()
    plan = TripPlan.model_validate({
        "city": "北京", "start_date": "2026-11-01", "end_date": "2026-11-01",
        "days": [{"date": "2026-11-01", "day_index": 0, "description": "FULL_PLAN_SECRET_DETAIL", "transportation": "地铁", "accommodation": "酒店", "attractions": [], "meals": []}],
        "overall_suggestions": "FULL_PLAN_SECRET_DETAIL",
    })
    assistant._classify([{"role": "user", "content": "适合亲子吗"}], plan, 3)
    serialized = json.dumps(captured, ensure_ascii=False)
    assert "FULL_PLAN_SECRET_DETAIL" not in serialized
    compact = json.loads(next(item["content"].removeprefix("当前计划摘要：") for item in captured if item["content"].startswith("当前计划摘要：")))
    assert compact["version"] == 3 and compact["city"] == "北京"


def test_context_can_exclude_full_plan_for_intent_classification(tmp_path: Path):
    store = ConversationService(str(tmp_path / "context.db"))
    conversation = store.create()
    store.save_plan(conversation.id, TripPlan.model_validate(draft()), "")
    _detail, context = store.context(conversation.id, include_plan=False)
    assert not any("当前旅行计划（JSON）" in item["content"] for item in context)


def test_llm_http_client_can_be_closed(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    client = LLMClient()
    assert not client._client.is_closed
    client.close()
    assert client._client.is_closed
