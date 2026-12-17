import pytest
import sys
from types import SimpleNamespace
from pydantic import ValidationError

from app.config import Settings
from app.models.schemas import TripRequest
from app.services.amap_service import AmapService, _AmapRequestLimiter
from app.services.rag_service import BGEEmbedder, _is_cuda_oom


def test_trip_request_requires_matching_dates_and_days():
    with pytest.raises(ValidationError, match="travel_days"):
        TripRequest(city="北京", start_date="2026-11-01", end_date="2026-11-03", travel_days=1,
                    transportation="公共交通", accommodation="经济型酒店")


def test_trip_request_normalizes_structured_constraints():
    request = TripRequest(
        city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
        transportation="公共交通", accommodation="经济型酒店",
        adults=2, children=1, budget_limit=3000, must_visit=["故宫"],
        dietary_requirements=["素食"], arrival_time="9:05",
    )
    assert request.arrival_time == "09:05"
    assert request.adults + request.children == 3
    assert request.budget_limit == 3000


def test_trip_request_rejects_conflicting_poi_constraints():
    with pytest.raises(ValidationError, match="必去地点与排除地点"):
        TripRequest(
            city="北京", start_date="2026-11-01", end_date="2026-11-01", travel_days=1,
            transportation="公共交通", accommodation="经济型酒店",
            must_visit=["故宫"], avoid_pois=[" 故 宫 "],
        )


def test_local_cors_origins_remain_available_when_env_overrides():
    settings = Settings(cors_origins="https://example.test")
    assert "https://example.test" in settings.get_cors_origins_list()
    assert "http://127.0.0.1:5173" in settings.get_cors_origins_list()


def test_only_web_service_key_is_used_for_amap_mcp(monkeypatch):
    monkeypatch.delenv("AMAP_WEB_SERVICE_KEY", raising=False)
    settings = Settings(amap_web_service_key="web-service", amap_api_key="legacy-key", _env_file=None)
    assert settings.amap_service_key == "web-service"
    assert Settings(amap_api_key="legacy-key", _env_file=None).amap_service_key == ""


def test_amap_request_limiter_spaces_concurrent_requests(monkeypatch):
    clock = [100.0]
    sleeps = []
    monkeypatch.setattr("app.services.amap_service.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "app.services.amap_service.time.sleep",
        lambda seconds: (sleeps.append(seconds), clock.__setitem__(0, clock[0] + seconds)),
    )
    limiter = _AmapRequestLimiter()
    limiter.acquire(2)
    limiter.acquire(2)
    limiter.acquire(2)
    assert sleeps == [0.5, 0.5]


def test_amap_poi_parser_normalizes_coordinates():
    result = AmapService._payload('{"pois":[{"id":"1","name":"故宫","type":"风景名胜","address":"北京","location":"116.397,39.916"}]}')
    item = AmapService._items(result, "pois")[0]
    location = AmapService._location(item)
    assert (location.longitude, location.latitude) == (116.397, 39.916)


def test_amap_poi_search_normalizes_non_string_phone_numbers(monkeypatch):
    """Amap may return tel as [] instead of a string for valid POIs."""
    monkeypatch.setattr(
        "app.services.amap_service._amap_web_get",
        lambda *_args, **_kwargs: {
            "pois": [
                {"id": "empty", "name": "无电话景点", "type": "风景名胜", "address": "黄山", "location": "118.15,30.13", "tel": []},
                {"id": "many", "name": "多电话景点", "type": "风景名胜", "address": "黄山", "location": "118.16,30.14", "tel": ["0559-123", "0559-456"]},
            ]
        },
    )
    service = AmapService.__new__(AmapService)
    pois = service.search_poi("景点", "黄山")
    assert [poi.tel for poi in pois] == [None, "0559-123; 0559-456"]


def test_amap_parser_rejects_non_json():
    with pytest.raises(ValueError, match="JSON"):
        AmapService._payload("not a mcp response")


def test_amap_parser_supports_real_return_wrapper_and_hides_upstream_errors():
    payload = AmapService._payload('{"return":[{"location":"116.378,39.868"}]}')
    assert AmapService._items(payload, "return")[0]["location"] == "116.378,39.868"
    with pytest.raises(ValueError, match="请稍后重试") as error:
        AmapService._payload('{"error":"https://restapi.amap.com/x?key=should-not-leak"}')
    assert "should-not-leak" not in str(error.value)


def test_rag_embedding_retries_on_cpu_after_cuda_oom(monkeypatch):
    class FailingGpuModel:
        def encode(self, *_args, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    class CpuModel:
        def __init__(self, *_args, **kwargs):
            assert kwargs["devices"] == "cpu"

        def encode(self, texts, **_kwargs):
            return {"dense_vecs": [[0.1, 0.2] for _ in texts], "lexical_weights": [{} for _ in texts]}

    monkeypatch.setitem(sys.modules, "FlagEmbedding", SimpleNamespace(BGEM3FlagModel=CpuModel))
    monkeypatch.setattr("app.services.rag_service._release_cuda_model", lambda _model: None)
    embedder = BGEEmbedder()
    embedder._model = FailingGpuModel()
    embedder._devices = ["cuda:0"]
    dense, sparse = embedder.encode(["故宫预约"])
    assert dense == [[0.1, 0.2]]
    assert sparse == [{}]
    assert embedder._devices == "cpu"
    assert _is_cuda_oom(RuntimeError("CUDA out of memory"))
