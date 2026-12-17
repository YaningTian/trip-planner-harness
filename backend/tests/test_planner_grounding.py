from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.trip_planner_agent import MultiAgentTripPlanner
from app.models.schemas import (
    KnowledgeSource,
    Location,
    POIInfo,
    TripPlan,
    TripRequest,
    WeatherInfo,
)
from app.services.ttl_cache import TTLCache


def _poi(identifier: str, name: str, kind: str) -> POIInfo:
    return POIInfo(
        id=identifier,
        name=name,
        type=kind,
        address=f"北京市{name}地址",
        location=Location(longitude=116.39, latitude=39.90),
    )


def _draft() -> TripPlan:
    return TripPlan.model_validate(
        {
            "city": "北京",
            "start_date": "2026-11-01",
            "end_date": "2026-11-01",
            "days": [
                {
                    "date": "2026-11-01",
                    "day_index": 0,
                    "description": "历史文化一日游",
                    "transportation": "公共交通",
                    "accommodation": "经济型酒店",
                    "hotel": {"poi_id": "h1", "name": "测试酒店"},
                    "attractions": [
                        {
                            "poi_id": "a1",
                            "name": "故宫博物院",
                            "address": "模型猜测地址",
                            "location": {"longitude": 0, "latitude": 0},
                            "visit_duration": 180,
                            "description": "参观古建筑",
                            "ticket_price": 999,
                        }
                    ],
                    "meals": [
                        {"type": meal_type, "poi_id": "f1", "name": "测试餐厅", "estimated_cost": 999}
                        for meal_type in ("breakfast", "lunch", "dinner")
                    ],
                }
            ],
            "overall_suggestions": "提前预约",
        }
    )


def test_provider_records_replace_model_guesses_and_attach_sources():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(),
        [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")],
        [WeatherInfo(date="2026-11-01", day_weather="晴")],
        [_poi("h1", "测试酒店", "住宿服务")],
        [
            KnowledgeSource(
                document_id="doc-1",
                title="北京预约指南",
                updated_at="2026-10-01T00:00:00+00:00",
                excerpt="故宫需预约",
            )
        ],
    )

    attraction = plan.days[0].attractions[0]
    assert attraction.address == "北京市故宫博物院地址"
    assert attraction.ticket_price == 0
    assert attraction.source and attraction.source.source_type == "amap_poi"
    assert plan.days[0].meals[0].estimated_cost == 0
    assert {source.source_type for source in plan.sources} == {
        "amap_poi",
        "amap_weather",
        "rag_document",
    }


def test_unknown_provider_prices_are_not_reported_as_a_complete_zero_budget():
    planner = object.__new__(MultiAgentTripPlanner)
    request = TripRequest(
        city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
        transportation="公共交通", accommodation="经济型酒店", budget_limit=1000,
    )
    plan = planner._hydrate_verified_facts(
        _draft(), [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")], [],
        [_poi("h1", "测试酒店", "住宿服务")], [],
    )
    budget = planner._recompute_budget(plan, request)
    assert budget.total == 0
    assert budget.is_complete is False
    assert budget.within_budget is None
    assert "餐饮费用" in budget.unknown_items
    assert "市内交通费用" in budget.unknown_items


def test_timeline_overlap_is_rejected():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(), [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")], [],
        [_poi("h1", "测试酒店", "住宿服务")], [],
    )
    attraction = plan.days[0].attractions[0]
    attraction.start_time, attraction.end_time = "09:00", "11:00"
    plan.days[0].meals[0].start_time, plan.days[0].meals[0].end_time = "10:30", "11:30"
    request = TripRequest(
        city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
        transportation="公共交通", accommodation="经济型酒店",
    )
    with pytest.raises(ValueError, match="时间重叠"):
        planner._validate_plan(plan, request)


def test_must_visit_and_excluded_pois_are_enforced_after_grounding():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(), [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")], [],
        [_poi("h1", "测试酒店", "住宿服务")], [],
    )
    accepted = TripRequest(
        city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
        transportation="公共交通", accommodation="经济型酒店", must_visit=["故宫"],
    )
    planner._validate_plan(plan, accepted)
    rejected = accepted.model_copy(update={"avoid_pois": ["故宫"]})
    with pytest.raises(ValueError, match="已排除地点"):
        planner._validate_plan(plan, rejected)


def test_duplicate_meals_are_replaced_with_unused_verified_candidates():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(),
        [_poi("a1", "故宫博物院", "风景名胜")],
        [
            _poi("f1", "测试餐厅", "餐饮服务"),
            _poi("f2", "第二餐厅", "餐饮服务"),
            _poi("f3", "第三餐厅", "餐饮服务"),
        ],
        [],
        [_poi("h1", "测试酒店", "住宿服务")],
        [],
    )
    meals = plan.days[0].meals
    assert [item.poi_id for item in meals] == ["f1", "f2", "f3"]
    assert all(item.source and item.source.source_type == "amap_poi" for item in meals)
    assert any("重复选择" in issue for issue in plan.validation_issues)


def test_insufficient_meal_candidates_degrade_without_inventing_pois():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(),
        [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")],
        [],
        [_poi("h1", "测试酒店", "住宿服务")],
        [],
    )
    assert {item.poi_id for item in plan.days[0].meals} == {"f1"}
    assert any("候选数量不足" in issue for issue in plan.validation_issues)


def test_candidate_outside_provider_results_is_rejected():
    planner = object.__new__(MultiAgentTripPlanner)
    draft = _draft()
    draft.days[0].attractions[0].name = "模型虚构景点"
    draft.days[0].attractions[0].poi_id = "fake"
    with pytest.raises(ValueError, match="候选列表外"):
        planner._hydrate_verified_facts(
            draft,
            [_poi("a1", "故宫博物院", "风景名胜")],
            [_poi("f1", "测试餐厅", "餐饮服务")],
            [],
            [_poi("h1", "测试酒店", "住宿服务")],
            [],
        )


def test_hallucinated_meal_is_replaced_with_a_verified_candidate():
    planner = object.__new__(MultiAgentTripPlanner)
    draft = _draft()
    draft.days[0].meals[0].name = "模型虚构餐厅"
    draft.days[0].meals[0].poi_id = "fake"
    plan = planner._hydrate_verified_facts(
        draft,
        [_poi("a1", "故宫博物院", "风景名胜")],
        [
            _poi("f1", "测试餐厅", "餐饮服务"),
            _poi("f2", "第二餐厅", "餐饮服务"),
            _poi("f3", "第三餐厅", "餐饮服务"),
        ],
        [],
        [_poi("h1", "测试酒店", "住宿服务")],
        [],
    )
    assert plan.days[0].meals[0].poi_id == "f1"
    assert plan.days[0].meals[0].name == "测试餐厅"
    assert plan.days[0].meals[0].source and plan.days[0].meals[0].source.source_type == "amap_poi"
    assert any("不在高德候选" in issue for issue in plan.validation_issues)


def test_must_visit_names_are_used_as_attraction_queries():
    planner = object.__new__(MultiAgentTripPlanner)
    planner.provider_cache = TTLCache(max_entries=8)
    planner.attraction_service = object()
    seen: list[str] = []

    def cached(_kind, _service, keyword, _city, _ttl=900):
        seen.append(keyword)
        return [_poi(keyword, keyword, "风景名胜")]

    planner._cached_pois = cached
    request = TripRequest(
        city="南京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
        transportation="公共交通", accommodation="经济型酒店",
        must_visit=["中山陵"], preferences=["历史文化"],
    )
    candidates = planner._search_attractions(request)
    assert seen[0] == "中山陵"
    assert any(item.name == "中山陵" for item in candidates)


def test_date_only_update_preserves_places_and_refreshes_weather():
    planner = object.__new__(MultiAgentTripPlanner)
    plan = planner._hydrate_verified_facts(
        _draft(),
        [_poi("a1", "故宫博物院", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")],
        [],
        [_poi("h1", "测试酒店", "住宿服务")],
        [],
    )
    planner.weather_service = SimpleNamespace(
        get_weather=lambda _city: [
            WeatherInfo(date="2026-11-02", day_weather="多云")
        ]
    )
    request = TripRequest(
        city="北京",
        start_date="2026-11-02",
        end_date="2026-11-02",
        travel_days=1,
        transportation="公共交通",
        accommodation="经济型酒店",
    )

    updated = planner._update_dates_only(plan, request, [])
    assert updated.days[0].date == "2026-11-02"
    assert updated.days[0].attractions[0].poi_id == "a1"
    assert updated.weather_info[0].day_weather == "多云"


def test_return_day_does_not_keep_an_extra_hotel():
    planner = object.__new__(MultiAgentTripPlanner)
    draft = _draft().model_copy(deep=True)
    draft.end_date = "2026-11-02"
    second = draft.days[0].model_copy(deep=True)
    second.date = "2026-11-02"
    second.day_index = 1
    second.attractions[0].poi_id = "a2"
    second.attractions[0].name = "天坛公园"
    draft.days.append(second)
    plan = planner._hydrate_verified_facts(
        draft,
        [_poi("a1", "故宫博物院", "风景名胜"), _poi("a2", "天坛公园", "风景名胜")],
        [_poi("f1", "测试餐厅", "餐饮服务")], [],
        [_poi("h1", "测试酒店", "住宿服务")], [],
    )
    request = TripRequest(
        city="北京", start_date="2026-11-01", end_date="2026-11-02", travel_days=2,
        transportation="公共交通", accommodation="经济型酒店",
    )
    planner._validate_plan(plan, request)
    assert plan.days[0].hotel is not None
    assert plan.days[1].hotel is None
    assert plan.days[1].accommodation == "返程日退房，不再住宿"


def test_old_plan_without_guides_or_routes_remains_compatible():
    plan = _draft()
    assert plan.days[0].attractions[0].guide is None
    assert plan.days[0].route_legs == []
    assert plan.days[0].route_warnings == []


def test_guide_sources_are_allowlisted_and_unverified_rules_are_not_stated_as_live():
    planner = object.__new__(MultiAgentTripPlanner)
    planner.llm = SimpleNamespace(complete_json=lambda _messages: {
        "guides": [{
            "poi_id": "a1", "summary": "宫殿建筑游览摘要", "highlights": ["中轴建筑"],
            "visit_order": ["午门", "太和殿"], "recommended_time": "上午",
            "opening_hours_note": "每天 8 点开放", "reservation_note": "无需预约",
            "transport_tip": "地铁前往", "practical_tips": ["穿舒适鞋"],
            "source_document_ids": ["doc-ok", "doc-injected"],
        }]
    })
    plan = _draft()
    source = KnowledgeSource(
        document_id="doc-ok", title="历史路线参考", updated_at="2026-10-01T00:00:00+00:00",
        excerpt="历史游客路线", reliability="unverified", rights_status="unverified",
        reference_notice="许可未确认，仅作历史参考",
    )
    planner._enrich_attraction_guides(plan, {"a1": [source]})
    guide = plan.days[0].attractions[0].guide
    assert guide and guide.content_level == "mixed"
    assert [item.reference_id for item in guide.sources] == ["doc-ok"]
    assert "官方渠道确认" in guide.opening_hours_note
    assert "官方渠道确认" in guide.reservation_note
    assert guide.sources[0].reference_notice == "许可未确认，仅作历史参考"


def test_guide_failure_still_gives_every_attraction_an_explicit_ai_fallback():
    planner = object.__new__(MultiAgentTripPlanner)
    planner.llm = SimpleNamespace(complete_json=lambda _messages: (_ for _ in ()).throw(RuntimeError("down")))
    plan = _draft()
    planner._enrich_attraction_guides(plan, {})
    guide = plan.days[0].attractions[0].guide
    assert guide and guide.content_level == "ai_advice"
    assert "AI 通用建议" in guide.generation_notice


def test_daily_routes_follow_attractions_and_overnight_hotel(monkeypatch):
    plan = _draft().model_copy(deep=True)
    first = plan.days[0]
    second_attraction = first.attractions[0].model_copy(deep=True)
    second_attraction.poi_id = "a2"
    second_attraction.name = "天坛公园"
    second_attraction.address = "天坛地址"
    first.attractions.append(second_attraction)
    first.hotel = SimpleNamespace(
        name="前门酒店", address="前门酒店地址", location=Location(longitude=116.40, latitude=39.89)
    )
    plan.end_date = "2026-11-02"
    second = first.model_copy(deep=True)
    second.date = "2026-11-02"
    second.day_index = 1
    second.attractions = [second_attraction.model_copy(deep=True)]
    second.hotel = None
    plan.days.append(second)

    calls = []
    class Pool:
        def call(self, method, origin, destination, *_args):
            calls.append((method, origin, destination))
            return {"distance": 2400, "duration": 1200, "transfers": 1, "walking_distance": 300, "description": "地铁", "steps": ["乘坐地铁"]}

    monkeypatch.setattr("app.agents.trip_planner_agent.get_amap_route_pool", lambda: Pool())
    planner = object.__new__(MultiAgentTripPlanner)
    planner.provider_cache = TTLCache()
    failed = planner._enrich_day_routes(plan, lambda *_args: None)
    assert failed is False
    assert [(leg.origin, leg.destination) for leg in plan.days[0].route_legs] == [
        ("故宫博物院", "天坛公园"), ("天坛公园", "前门酒店")
    ]
    assert [(leg.origin, leg.destination) for leg in plan.days[1].route_legs] == [
        ("前门酒店", "天坛公园")
    ]
    assert len(calls) == 3


def test_daily_routes_degrade_when_amap_pool_is_unavailable(monkeypatch):
    plan = _draft().model_copy(deep=True)
    second = plan.days[0].attractions[0].model_copy(deep=True)
    second.poi_id = "a2"
    second.name = "天坛公园"
    second.address = "天坛地址"
    plan.days[0].attractions.append(second)
    monkeypatch.setattr(
        "app.agents.trip_planner_agent.get_amap_route_pool",
        lambda: (_ for _ in ()).throw(RuntimeError("amap unavailable")),
    )
    planner = object.__new__(MultiAgentTripPlanner)
    planner.provider_cache = TTLCache()

    failed = planner._enrich_day_routes(plan, lambda *_args: None)

    assert failed is True
    assert len(plan.days[0].route_legs) == 2
    assert all(leg.status == "unavailable" for leg in plan.days[0].route_legs)
    assert "实时路线暂不可用" in plan.days[0].route_warnings[0]

