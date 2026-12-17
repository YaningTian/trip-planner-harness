import json
import queue
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models.schemas import ConversationMessageRequest, IntercityOption, Location, POIInfo, TravelProduct, TravelRecommendationRequest
from app.services.amap_service import AmapService, AmapServicePool
from app.agent_runtime.tools import MCPTool
from app.services.fliggy_service import FliggyService, FliggyServiceError
from app.services.travel_recommendation_service import TravelRecommendationError, TravelRecommendationService
from app.services.conversation_assistant import ConversationAction, ConversationAssistant
from app.services.conversation_service import ConversationService
from app.services.date_resolver import china_today


DEPARTURE_DATE = (china_today() + timedelta(days=1)).isoformat()
RETURN_DATE = (china_today() + timedelta(days=3)).isoformat()


def request() -> TravelRecommendationRequest:
    return TravelRecommendationRequest.model_validate({
        "origin": {"text": "北京市朝阳区望京", "city": "北京"}, "destination": "杭州",
        "departure_date": DEPARTURE_DATE, "return_date": RETURN_DATE,
        "preferences": {"intercity_modes": ["flight", "train"], "interests": ["博物馆"]},
    })


def option(identifier: str, mode: str, price: float | None, duration: int, direction: str = "outbound") -> IntercityOption:
    outbound = direction == "outbound"
    beijing_hub = "北京南站" if mode == "train" else "北京首都国际机场"
    hangzhou_hub = "杭州东站" if mode == "train" else "杭州萧山国际机场"
    return IntercityOption(
        id=f"{direction}-{identifier}", mode=mode, number=identifier.upper(),
        origin_hub=beijing_hub if outbound else hangzhou_hub,
        destination_hub=hangzhou_hub if outbound else beijing_hub,
        departure_time="08:00", arrival_time="12:00", duration_minutes=duration, price=price,
        jump_url=f"https://www.fliggy.com/{direction}/{identifier}", direction=direction,
        travel_date=DEPARTURE_DATE if outbound else RETURN_DATE,
    )


def product(identifier: str, category: str, price: float | None = 300, rating: float = 4.7) -> TravelProduct:
    return TravelProduct(id=identifier, category=category, name={"hotel": "西湖酒店", "attraction": "浙江省博物馆", "product": "西湖一日游"}[category], city="杭州", address={"hotel": "西湖酒店", "attraction": "浙江省博物馆", "product": ""}[category], price=price, rating=rating, jump_url="https://www.fliggy.com/item", updated_at="2026-10-20T00:00:00+00:00")


class FakeFliggy:
    fail_train = False

    def search_intercity(self, _request, mode, direction="outbound"):
        if mode == "train" and self.fail_train:
            raise RuntimeError("train down")
        return [option("g1", "train", 520, 300, direction)] if mode == "train" else [option("mu1", "flight", 760, 125, direction), option("ca1", "flight", 900, 130, direction)]

    def search_hotels(self, _request): return [product("h1", "hotel")]
    def search_attractions(self, _request): return [product("a1", "attraction", 0)]
    def search_products(self, _request): return [product("p1", "product", 99)]


class FakeAmap:
    def resolve_place(self, name, city): return name

    def search_poi(self, name, city, citylimit=True):
        return [POIInfo(id=name, name=name, type="", address=name, location=Location(longitude=120, latitude=30))]

    def geocode(self, address, city=None): return Location(longitude=120, latitude=30)

    def plan_route(self, origin, destination, origin_city=None, destination_city=None, route_type="transit"):
        return {"distance": 12000, "duration": 1800, "route_type": route_type, "description": "地铁直达", "transfers": 1, "walking_distance": 500, "steps": ["乘坐地铁"]}


def test_recommendation_builds_three_deterministic_door_to_door_cards():
    response = TravelRecommendationService(FakeFliggy(), FakeAmap()).recommend(request())
    assert [card.strategy for card in response.cards] == ["budget", "balanced", "fast"]
    assert response.cards[0].intercity.number == "G1"
    assert response.cards[0].return_intercity
    assert response.cards[0].return_intercity.direction == "return"
    assert all(card.first_mile and card.last_mile for card in response.cards)
    assert all(card.first_mile and card.first_mile.destination_location for card in response.cards)
    assert response.cards[0].known_total_price == 1640
    assert response.cards[0].hotel_nights == 2
    assert response.cards[0].buffer_minutes == 45
    assert response.cards[2].buffer_minutes == 120


def test_recommendation_deduplicates_routes_shared_by_three_cards():
    class SameTrainFliggy(FakeFliggy):
        def search_intercity(self, _request, _mode, direction="outbound"):
            return [option("g1", "train", 520, 300, direction)]

    class CountingAmap(FakeAmap):
        def __init__(self):
            self.route_calls = []

        def plan_route(self, origin, destination, origin_city=None, destination_city=None, route_type="transit"):
            self.route_calls.append((origin, destination, origin_city, route_type))
            return super().plan_route(origin, destination, origin_city, destination_city, route_type)

    amap = CountingAmap()
    value = request().model_copy(deep=True)
    value.preferences.intercity_modes = ["train"]
    response = TravelRecommendationService(SameTrainFliggy(), amap).recommend(value)
    assert len(response.cards) == 3
    assert len(amap.route_calls) == len(set(amap.route_calls)) == 5


def test_amap_routes_run_concurrently_and_report_progress():
    class SlowAmap(FakeAmap):
        def plan_route(self, origin, destination, origin_city=None, destination_city=None, route_type="transit"):
            time.sleep(.05)
            return super().plan_route(origin, destination, origin_city, destination_city, route_type)

    amap = SlowAmap()
    pool = AmapServicePool([amap, amap, amap])
    progress = []
    started = time.monotonic()
    response = TravelRecommendationService(FakeFliggy(), amap, pool).recommend(
        request(), lambda stage, message, state="running": progress.append((stage, message, state))
    )
    elapsed = time.monotonic() - started
    assert response.cards
    assert elapsed < .45
    assert any(stage == "amap_routes" and "已完成" in message for stage, message, _ in progress)
    assert any(stage == "amap_routes" and state == "completed" for stage, _, state in progress)


def test_amap_stage_deadline_returns_partial_results_instead_of_blocking():
    class VerySlowAmap(FakeAmap):
        def plan_route(self, origin, destination, origin_city=None, destination_city=None, route_type="transit"):
            time.sleep(.2)
            return super().plan_route(origin, destination, origin_city, destination_city, route_type)

    amap = VerySlowAmap()
    service = TravelRecommendationService(FakeFliggy(), amap, AmapServicePool([amap, amap, amap]))
    service.route_stage_timeout = .05
    progress = []
    started = time.monotonic()
    response = service.recommend(
        request(), lambda stage, message, state="running": progress.append((stage, message, state))
    )
    assert time.monotonic() - started < .15
    assert response.cards
    assert any("amap_routes" in failure for failure in response.partial_failures)
    assert any(stage == "amap_routes" and state == "degraded" for stage, _, state in progress)


def test_missing_price_is_never_described_as_cheapest():
    fliggy = FakeFliggy()
    fliggy.search_hotels = lambda _request: [product("h1", "hotel", None)]
    response = TravelRecommendationService(fliggy, FakeAmap()).recommend(request())
    budget = response.cards[0]
    assert budget.known_total_price is None
    assert "价格不完整" in budget.reason
    assert any("详情页" in warning for warning in budget.warnings)


def test_no_intercity_results_fails_without_demo_fallback():
    fliggy = FakeFliggy()
    fliggy.search_intercity = lambda _request, _mode, _direction="outbound": []
    with pytest.raises(TravelRecommendationError, match="未返回"):
        TravelRecommendationService(fliggy, FakeAmap()).recommend(request())


def test_fliggy_auth_error_remains_diagnostic():
    fliggy = FakeFliggy()
    fliggy.search_intercity = lambda _request, _mode, _direction="outbound": (_ for _ in ()).throw(FliggyServiceError("API Key 无效", "FLIGGY_AUTH_FAILED", False))
    with pytest.raises(TravelRecommendationError) as error:
        TravelRecommendationService(fliggy, FakeAmap()).recommend(request())
    assert error.value.code == "FLIGGY_AUTH_FAILED"


def test_fliggy_network_error_remains_diagnostic():
    fliggy = FakeFliggy()
    fliggy.search_intercity = lambda _request, _mode, _direction="outbound": (_ for _ in ()).throw(
        FliggyServiceError("无法连接飞猪服务", "FLIGGY_NETWORK_ERROR")
    )
    with pytest.raises(TravelRecommendationError) as error:
        TravelRecommendationService(fliggy, FakeAmap()).recommend(request())
    assert error.value.code == "FLIGGY_NETWORK_ERROR"
    assert "无法连接" in str(error.value)


def test_flyai_key_is_only_passed_in_child_environment(monkeypatch, tmp_path: Path):
    cli = tmp_path / "flyai"
    cli.write_text("placeholder")
    settings = SimpleNamespace(flyai_api_key="secret-key", flyai_cli_path=str(cli), flyai_timeout_seconds=1, flyai_max_output_bytes=10000, flyai_max_concurrency=1)
    monkeypatch.setattr("app.services.fliggy_service.get_settings", lambda: settings)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"items": []}).encode(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    FliggyService()._run("search-flight", {"origin": "北京", "destination": "杭州"})
    assert "secret-key" not in captured["args"]
    assert captured["kwargs"]["env"]["FLYAI_API_KEY"] == "secret-key"
    assert captured["kwargs"]["env"]["NODE_USE_ENV_PROXY"] == "1"
    assert captured["kwargs"]["shell"] is False


def test_flyai_dns_failure_has_a_specific_error_code(monkeypatch, tmp_path: Path):
    cli = tmp_path / "flyai"
    cli.write_text("placeholder")
    settings = SimpleNamespace(flyai_api_key="secret-key", flyai_cli_path=str(cli), flyai_timeout_seconds=1, flyai_max_output_bytes=10000, flyai_max_concurrency=1)
    monkeypatch.setattr("app.services.fliggy_service.get_settings", lambda: settings)
    monkeypatch.setattr("app.services.fliggy_service.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(
        args, 1, stdout=b"", stderr=b"TypeError: fetch failed; getaddrinfo EAI_AGAIN flyai.open.fliggy.com",
    ))
    with pytest.raises(FliggyServiceError) as error:
        FliggyService()._run("search-flight", {"origin": "上海", "destination": "武汉"})
    assert error.value.code == "FLIGGY_NETWORK_ERROR"
    assert error.value.retryable is True


def test_flyai_normalizers_reject_non_https_links():
    flight = FliggyService._intercity({"flightNo": "MU1", "depAirportName": "首都机场", "arrAirportName": "萧山机场", "price": "¥800", "jumpUrl": "http://unsafe.test"}, "flight", 0)
    assert flight and flight.price == 800 and flight.jump_url is None


def test_flyai_normalizes_nested_train_journey_response():
    item = {
        "journeys": [{
            "journeyType": "直达",
            "totalDuration": "34",
            "segments": [{
                "depStationName": "上海虹桥站",
                "arrStationName": "苏州站",
                "depDateTime": "2026-10-28 06:12:00",
                "arrDateTime": "2026-10-28 06:46:00",
                "marketingTransportName": "动车",
                "marketingTransportNo": "D352",
            }],
        }],
        "price": "31.00",
        "totalDuration": "34",
        "jumpUrl": "https://router.feizhu.com/train/d352",
    }
    train = FliggyService._intercity(item, "train", 0, travel_date="2026-10-28")
    assert train is not None
    assert train.number == "D352"
    assert train.origin_hub == "上海虹桥站"
    assert train.destination_hub == "苏州站"
    assert train.departure_time == "2026-10-28 06:12:00"
    assert train.arrival_time == "2026-10-28 06:46:00"
    assert train.duration_minutes == 34
    assert train.transfers == 0
    assert train.price == 31


def test_flyai_normalizes_nested_multisegment_flight_response():
    item = {
        "journeys": [{
            "segments": [
                {
                    "depAirportName": "北京首都国际机场",
                    "arrAirportName": "西安咸阳国际机场",
                    "depDateTime": "2026-11-01 07:00:00",
                    "arrDateTime": "2026-11-01 09:05:00",
                    "marketingTransportNo": "CA1234",
                    "marketingAirlineName": "中国国际航空",
                },
                {
                    "depAirportName": "西安咸阳国际机场",
                    "arrAirportName": "杭州萧山国际机场",
                    "depDateTime": "2026-11-01 10:30:00",
                    "arrDateTime": "2026-11-01 12:40:00",
                    "marketingTransportNo": "CA5678",
                    "marketingAirlineName": "中国国际航空",
                },
            ],
            "totalDuration": "340",
        }],
        "price": "980",
        "jumpUrl": "https://router.feizhu.com/flight/ca1234",
    }
    flight = FliggyService._intercity(item, "flight", 0)
    assert flight is not None
    assert flight.number == "CA1234/CA5678"
    assert flight.origin_hub == "北京首都国际机场"
    assert flight.destination_hub == "杭州萧山国际机场"
    assert flight.carrier == "中国国际航空"
    assert flight.duration_minutes == 340
    assert flight.transfers == 1


def test_flyai_searches_return_as_a_separate_reversed_one_way_query(monkeypatch):
    service = FliggyService.__new__(FliggyService)
    captured = {}
    service._run = lambda command, params: captured.update(command=command, params=params) or {"items": [{
        "trainNo": "G2", "fromStation": "杭州东站", "toStation": "北京南站",
        "depTime": "18:00", "arrTime": "23:00", "jumpUrl": "https://www.fliggy.com/g2",
    }]}
    value = request().model_copy(deep=True)
    value.preferences.return_time = "18:00-24:00"
    options = service.search_intercity(value, "train", "return")
    assert captured["params"]["origin"] == "杭州"
    assert captured["params"]["destination"] == "北京"
    assert captured["params"]["dep-date"] == RETURN_DATE
    assert captured["params"]["dep-hour-start"] == "18"
    assert "back-date" not in captured["params"]
    assert options[0].direction == "return" and options[0].travel_date == RETURN_DATE


def test_same_day_round_trip_skips_hotel_and_has_zero_nights():
    fliggy = FakeFliggy()
    hotel_calls = []
    fliggy.search_hotels = lambda _request: hotel_calls.append(1) or [product("h1", "hotel")]
    value = request().model_copy(update={"return_date": DEPARTURE_DATE}, deep=True)
    response = TravelRecommendationService(fliggy, FakeAmap()).recommend(value)
    assert hotel_calls == []
    assert all(card.hotel_nights == 0 and card.hotel is None for card in response.cards)
    assert response.cards[0].known_total_price == 1040


def test_mcp_errors_redact_environment_secrets():
    tool = MCPTool("test", env={"API_KEY": "top-secret"})
    safe = tool._safe_error("request failed: https://example.test?key=top-secret&x=1")
    assert "top-secret" not in safe
    assert "[REDACTED]" in safe


def test_mcp_timeout_closes_process_and_next_request_restarts(monkeypatch):
    class Input:
        def write(self, _value): pass
        def flush(self): pass

    tool = MCPTool("test", server_command=["fake"], request_timeout=.01)
    starts = []
    closes = []

    def fake_start():
        starts.append(1)
        tool._process = SimpleNamespace(stdin=Input())
        tool._responses = queue.Queue()
        if len(starts) == 2:
            tool._responses.put({"id": tool._next_id, "result": {"ok": True}})

    def fake_close():
        closes.append(1)
        tool._process = None

    monkeypatch.setattr(tool, "_start", fake_start)
    monkeypatch.setattr(tool, "close", fake_close)
    with pytest.raises(TimeoutError, match="请求超时"):
        tool._request("tools/list", {})
    assert tool._request("tools/list", {}) == {"ok": True}
    assert len(starts) == 2 and len(closes) == 1


def test_amap_geocode_and_route_parsers(monkeypatch):
    def fake_get(path, _params):
        if path == "/v3/geocode/geo":
            return {"geocodes": [{"location": "116.4,39.9"}]}
        return {"route": {"paths": [{
            "distance": "1200", "duration": "600", "strategy": "推荐路线",
            "steps": [{"instruction": "向东步行"}],
        }]}}

    monkeypatch.setattr("app.services.amap_service._amap_web_get", fake_get)
    service = AmapService.__new__(AmapService)
    assert service.geocode("天安门", "北京").longitude == 116.4
    route = service.plan_route("甲", "乙")
    assert route["duration"] == 600 and route["steps"] == ["向东步行"]


def test_amap_poi_real_shape_fills_missing_coordinates_with_geocode(monkeypatch):
    def fake_get(path, _params):
        if path == "/v3/place/text":
            return {"pois": [{
                "id": "1", "name": "北京南站", "address": "北京市丰台区",
                "typecode": "150200",
            }]}
        return {"geocodes": [{"location": "116.378,39.868"}]}

    monkeypatch.setattr("app.services.amap_service._amap_web_get", fake_get)
    service = AmapService.__new__(AmapService)
    pois = service.search_poi("北京南站", "北京")
    assert pois[0].location.longitude == 116.378


def test_embedded_qdrant_remains_fallback_without_server_url(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.qdrant_url == ""
    assert settings.qdrant_path == "/disk/yaningtian/trip-planner/qdrant"


def test_travel_request_merge_keeps_previous_context_and_latest_preference():
    merged = ConversationAssistant._merge_travel_request(
        request().model_dump(), {"preferences": {"intercity_modes": ["train"], "direct_only": True}}, None
    )
    assert merged["origin"]["city"] == "北京"
    assert merged["destination"] == "杭州"
    assert merged["preferences"]["intercity_modes"] == ["train"]


def test_conversation_saves_pending_request_when_ticket_times_are_missing(tmp_path: Path, monkeypatch):
    fixed_today = date(2026, 10, 21)
    monkeypatch.setattr("app.services.conversation_assistant.china_today", lambda: fixed_today)
    monkeypatch.setattr("app.services.date_resolver.china_today", lambda: fixed_today)
    store = ConversationService(str(tmp_path / "pending.db"))
    conversation = store.create("device-1234")
    assistant = ConversationAssistant.__new__(ConversationAssistant)
    assistant.store = store
    assistant.memory = SimpleNamespace(extract=lambda *_args: None, context=lambda *_args: "")
    assistant.rag = SimpleNamespace()
    assistant.llm = SimpleNamespace(complete_json=lambda _messages: {
        "intent": "travel_recommendation",
        "travel_request": {
            "origin": {"text": "北京", "city": "北京"}, "destination": "杭州",
            "departure_date": "2025-11-01", "return_date": "2025-11-02",
            "preferences": {"intercity_modes": ["flight", "train"]},
        },
    })
    action = assistant.handle(conversation.id, "11.1日从北京去杭州，11.2日回", "device-1234")
    expected_year = fixed_today.year
    assert action.intent == "clarify"
    assert f"{expected_year}-11-01 去、{expected_year}-11-02 回" in action.reply
    assert "去程和返程" in action.reply
    pending = store.get(conversation.id).messages[-1].metadata["pending_travel_request"]
    assert pending["destination"] == "杭州"
    assert pending["departure_date"] == f"{expected_year}-11-01"
    assert pending["return_date"] == f"{expected_year}-11-02"


def test_completed_recommendation_closes_older_pending_state():
    detail = SimpleNamespace(messages=[
        SimpleNamespace(metadata={"pending_travel_request": {"destination": "杭州"}}),
        SimpleNamespace(metadata={"travel_recommendations": {"criteria": {"destination": "杭州"}}}),
    ])
    assert ConversationAssistant._pending_travel_request(detail) is None


@pytest.mark.asyncio
async def test_conversation_sse_emits_recommendations_before_message(monkeypatch, tmp_path: Path):
    from app.api.routes import trip as trip_routes

    store = ConversationService(str(tmp_path / "sse.db"))
    conversation = store.create("device-1234")
    summaries = []
    store.maybe_summarize = lambda *_args: summaries.append("ran")
    response_data = TravelRecommendationService(FakeFliggy(), FakeAmap()).recommend(request())

    class FakeAssistant:
        def __init__(self, _store): pass
        def handle(self, *_args):
            return ConversationAction(reply="已生成推荐", intent="travel_recommendation", travel_recommendations=response_data)

    monkeypatch.setattr(trip_routes, "get_conversation_service", lambda: store)
    monkeypatch.setattr(trip_routes, "ConversationAssistant", FakeAssistant)
    async def immediate(function, *args): return function(*args)
    monkeypatch.setattr(trip_routes, "run_in_threadpool", immediate)
    response = await trip_routes.stream_conversation_message(conversation.id, ConversationMessageRequest(content="北京去杭州"), "device-1234")
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    body = "".join(chunks)
    assert summaries == []  # Summary work is attached after the stream, not on the critical path.
    assert response.background is not None
    first_status = body.split("\n\n", 1)[0]
    assert '"state": "running"' in first_status and '"elapsed_ms": 0' in first_status
    assert '"total_elapsed_ms"' in body
    assert '"outcome": "recommendations_ready"' in body
    assert body.index("event: travel_recommendations") < body.index("event: message") < body.index("event: done")


@pytest.mark.asyncio
async def test_conversation_clarification_does_not_emit_plan_completed(monkeypatch, tmp_path: Path):
    from app.api.routes import trip as trip_routes

    store = ConversationService(str(tmp_path / "clarify.db"))
    conversation = store.create("device-1234")

    class FakeAssistant:
        def __init__(self, _store): pass
        def handle(self, *_args):
            return ConversationAction(reply="请补充出发日期", intent="clarify")

    monkeypatch.setattr(trip_routes, "get_conversation_service", lambda: store)
    monkeypatch.setattr(trip_routes, "ConversationAssistant", FakeAssistant)
    async def immediate(function, *args): return function(*args)
    monkeypatch.setattr(trip_routes, "run_in_threadpool", immediate)
    response = await trip_routes.stream_conversation_message(
        conversation.id, ConversationMessageRequest(content="想去杭州"), "device-1234"
    )
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    body = "".join(chunks)
    assert "还需要补充旅行要求，等待你的回复" in body
    assert '"outcome": "awaiting_input"' in body
    assert '"outcome": "plan_ready"' not in body


@pytest.mark.asyncio
async def test_standalone_recommendation_endpoint(monkeypatch):
    from app.api.routes import travel as travel_routes

    expected = TravelRecommendationService(FakeFliggy(), FakeAmap()).recommend(request())
    monkeypatch.setattr(travel_routes, "get_travel_recommendation_service", lambda: SimpleNamespace(recommend=lambda _request: expected))
    async def immediate(function, *args): return function(*args)
    monkeypatch.setattr(travel_routes, "run_in_threadpool", immediate)
    response = await travel_routes.recommend_travel(request())
    assert [card.strategy for card in response.cards] == ["budget", "balanced", "fast"]
