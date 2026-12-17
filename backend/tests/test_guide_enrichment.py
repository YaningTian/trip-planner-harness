from types import SimpleNamespace

import pytest

from app.agents.trip_planner_agent import GuideRetrievalResult, MultiAgentTripPlanner, _guide_progress
from app.models.schemas import KnowledgeSource, TripPlan
from app.services.conversation_service import ConversationService
from app.services.guide_enrichment_service import GuideEnrichmentError, GuideEnrichmentResult, GuideEnrichmentService
from app.services.rag_service import RAGService, city_filter_values


def _plan() -> TripPlan:
    return TripPlan.model_validate({
        "city": "北京", "start_date": "2026-11-01", "end_date": "2026-11-01",
        "days": [{
            "date": "2026-11-01", "day_index": 0, "description": "历史文化",
            "transportation": "公共交通", "accommodation": "返程日退房，不再住宿",
            "attractions": [{
                "poi_id": "a1", "name": "故宫博物院", "address": "北京市东城区",
                "location": {"longitude": 116.397, "latitude": 39.916},
                "visit_duration": 180, "description": "明清宫殿建筑群", "category": "博物馆",
            }],
            "meals": [],
        }],
        "overall_suggestions": "提前确认预约要求。",
    })


def _source() -> KnowledgeSource:
    return KnowledgeSource(
        document_id="doc-gugong", title="故宫博物院攻略",
        source_url="https://example.com/gugong", source_dataset="china-travel-kit",
        record_type="attraction", license="CC BY-SA 4.0", rights_status="verified",
        reliability="verified", verified_at="2026-10-01T00:00:00+00:00",
        updated_at="2026-10-01T00:00:00+00:00", excerpt="建议沿中轴线游览。",
    )


def _planner():
    planner = object.__new__(MultiAgentTripPlanner)
    planner.llm = SimpleNamespace(complete_json=lambda _messages: {
        "guides": [{
            "poi_id": "a1", "summary": "沿中轴线游览主要宫殿。",
            "highlights": ["太和殿"], "visit_order": ["午门", "太和殿"],
            "recommended_time": "上午", "opening_hours_note": "出行前通过官方渠道确认",
            "reservation_note": "出行前通过官方渠道确认", "transport_tip": "地铁到达",
            "practical_tips": ["穿舒适鞋"], "source_document_ids": ["doc-gugong"],
        }]
    })
    return planner


class FakeRag:
    def __init__(self, sources=None, ready=True):
        self.sources = sources or []
        self.ready = ready
        self.conversations = []

    def health(self):
        return {"status": "ready" if self.ready else "degraded", "message": "ok" if self.ready else "offline"}

    def search(self, _query, conversation_id, _city, _intent):
        self.conversations.append(conversation_id)
        return self.sources


def test_city_filter_includes_short_and_administrative_names():
    assert set(city_filter_values("北京")) == {"北京", "北京市", "__global__"}
    assert set(city_filter_values("杭州市")) == {"杭州", "杭州市", "__global__"}


def test_guide_progress_distinguishes_failure_from_normal_no_match():
    failed_message, failed_state = _guide_progress(
        GuideRetrievalResult({}, failed_count=2), matched=0, total=2,
    )
    empty_message, empty_state = _guide_progress(
        GuideRetrievalResult({}, no_match_count=2), matched=0, total=2,
    )
    assert "查询失败" in failed_message and failed_state == "degraded"
    assert "暂无匹配" in empty_message and empty_state == "degraded"


def test_rag_health_checks_alias_and_non_empty_collection(monkeypatch):
    client = SimpleNamespace(
        collection_exists=lambda _name: True,
        get_collection=lambda _name: SimpleNamespace(points_count=123),
        get_aliases=lambda: SimpleNamespace(aliases=[SimpleNamespace(
            alias_name="travel_knowledge_current", collection_name="travel_knowledge_v4"
        )]),
    )
    service = RAGService(client=client)
    settings = SimpleNamespace(qdrant_url="http://127.0.0.1:6333", qdrant_expected_collection="travel_knowledge_v4")
    monkeypatch.setattr("app.services.rag_service.get_settings", lambda: settings)
    assert service.health()["status"] == "ready"

    client.get_aliases = lambda: SimpleNamespace(aliases=[])
    assert service.health()["status"] == "degraded"
    client.get_aliases = lambda: SimpleNamespace(aliases=[SimpleNamespace(
        alias_name="travel_knowledge_current", collection_name="travel_knowledge_v4"
    )])
    client.get_collection = lambda _name: SimpleNamespace(points_count=0)
    assert service.health()["status"] == "degraded"

    client.collection_exists = lambda _name: False
    assert "不存在" in service.health()["message"]
    client.collection_exists = lambda _name: (_ for _ in ()).throw(ConnectionError("offline"))
    assert "无法连接" in service.health()["message"]


def test_existing_plan_enrichment_saves_one_version_and_is_idempotent(tmp_path, monkeypatch):
    store = ConversationService(str(tmp_path / "conversations.db"))
    conversation = store.create("device-test-123")
    store.save_plan(conversation.id, _plan(), "初始计划")
    rag = FakeRag([_source()])
    monkeypatch.setattr(
        "app.services.guide_enrichment_service.get_trip_planner_agent", _planner,
    )
    service = GuideEnrichmentService(store, rag)

    result = service.enrich(conversation.id)

    assert result.saved is True and result.version == 2 and result.matched_count == 1
    assert rag.conversations == [conversation.id]
    guide = result.plan.days[0].attractions[0].guide
    assert guide and guide.content_level == "mixed"
    assert guide.sources[0].reference_id == "doc-gugong"

    repeated = service.enrich(conversation.id)
    assert repeated.saved is False and repeated.version == 2
    assert store.get(conversation.id).current_plan_version == 2


def test_existing_plan_enrichment_does_not_save_on_unavailable_or_no_match(tmp_path):
    store = ConversationService(str(tmp_path / "conversations.db"))
    conversation = store.create()
    store.save_plan(conversation.id, _plan(), "初始计划")

    with pytest.raises(GuideEnrichmentError, match="offline") as unavailable:
        GuideEnrichmentService(store, FakeRag(ready=False)).enrich(conversation.id)
    assert unavailable.value.code == "RAG_UNAVAILABLE"

    with pytest.raises(GuideEnrichmentError) as no_match:
        GuideEnrichmentService(store, FakeRag()).enrich(conversation.id)
    assert no_match.value.code == "RAG_NO_MATCH"
    assert store.get(conversation.id).current_plan_version == 1


@pytest.mark.asyncio
async def test_guide_enrichment_sse_orders_sources_plan_message_and_done(tmp_path, monkeypatch):
    from app.api.routes import trip as trip_routes

    store = ConversationService(str(tmp_path / "sse.db"))
    conversation = store.create("device-test-123")
    store.save_plan(conversation.id, _plan(), "初始计划")

    class FakeService:
        def __init__(self, _store): pass

        def enrich(self, _conversation_id, progress):
            progress("guides", "资料匹配完成", "completed")
            return GuideEnrichmentResult(
                plan=_plan(), version=2, sources=[_source()],
                matched_count=1, target_count=1, saved=True,
            )

    monkeypatch.setattr(trip_routes, "get_conversation_service", lambda: store)
    monkeypatch.setattr(trip_routes, "GuideEnrichmentService", FakeService)

    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(trip_routes, "run_in_threadpool", immediate)
    response = await trip_routes.enrich_conversation_plan_guides(
        conversation.id, "device-test-123"
    )
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    body = "".join(chunks)
    assert body.index("event: plan") < body.index("event: sources") < body.index("event: message") < body.index("event: done")
    assert '"version": 2' in body
