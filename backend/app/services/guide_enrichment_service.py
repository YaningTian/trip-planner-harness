"""Explicit, source-aware guide enrichment for an existing saved plan."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

from ..agents.trip_planner_agent import get_trip_planner_agent
from ..models.schemas import KnowledgeSource, POIInfo, TripPlan
from .conversation_service import ConversationService
from .rag_service import RAGService, RetrievalIntent, get_rag_service


class GuideEnrichmentError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class GuideEnrichmentResult:
    plan: TripPlan
    version: int
    sources: list[KnowledgeSource]
    matched_count: int
    target_count: int
    saved: bool


class GuideEnrichmentService:
    def __init__(self, store: ConversationService, rag: RAGService | None = None) -> None:
        self.store = store
        self.rag = rag or get_rag_service()

    @staticmethod
    def _needs_upgrade(plan: TripPlan) -> list:
        return [
            attraction
            for day in plan.days
            for attraction in day.attractions
            if not attraction.guide
            or attraction.guide.content_level != "mixed"
            or not attraction.guide.sources
        ]

    def enrich(
        self,
        conversation_id: str,
        progress: Callable[[str, str, str], None] | None = None,
    ) -> GuideEnrichmentResult:
        report = progress or (lambda _stage, _message, _state="running": None)
        detail = self.store.get(conversation_id)
        if detail.current_plan is None:
            raise GuideEnrichmentError("NO_CURRENT_PLAN", "当前会话还没有可补全的旅行计划。")

        plan = detail.current_plan.model_copy(deep=True)
        targets = self._needs_upgrade(plan)
        if not targets:
            return GuideEnrichmentResult(
                plan=plan, version=detail.current_plan_version, sources=[],
                matched_count=0, target_count=0, saved=False,
            )

        health = self.rag.health()
        if health["status"] != "ready":
            raise GuideEnrichmentError("RAG_UNAVAILABLE", health["message"])

        report("guides", f"正在为 {len(targets)} 个景点检索可靠资料", "running")
        source_map: dict[str, list[KnowledgeSource]] = {}
        failures = 0
        candidates = [
            POIInfo(
                id=item.poi_id or item.name,
                name=item.name,
                type=item.category or "景点",
                address=item.address,
                location=item.location,
            )
            for item in targets
        ]
        with ThreadPoolExecutor(max_workers=min(3, max(1, len(candidates)))) as pool:
            futures = {
                pool.submit(
                    self.rag.search,
                    f"{plan.city} {item.name} 景点攻略 预约 开放时间 游览注意事项",
                    conversation_id,
                    plan.city,
                    RetrievalIntent.RULES,
                ): item
                for item in candidates
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    source_map[item.id] = future.result()[:3]
                except Exception:
                    failures += 1
                    source_map[item.id] = []

        if failures == len(candidates):
            raise GuideEnrichmentError("RAG_UNAVAILABLE", "知识库查询失败，请检查 Qdrant 后重试。")
        matched_ids = {poi_id for poi_id, items in source_map.items() if items}
        if not matched_ids:
            raise GuideEnrichmentError("RAG_NO_MATCH", "知识库暂时没有这些景点的可靠攻略资料。")

        report("guides", f"已匹配 {len(matched_ids)}/{len(targets)} 个景点，正在整理攻略", "running")
        planner = get_trip_planner_agent()
        planner._enrich_attraction_guides(
            plan, source_map, target_poi_ids={item.id for item in candidates},
        )
        sources: list[KnowledgeSource] = []
        seen: set[str] = set()
        for items in source_map.values():
            for source in items:
                if source.document_id not in seen:
                    seen.add(source.document_id)
                    sources.append(source)

        report("saving", "正在保存补全后的计划版本", "running")
        version = self.store.save_plan(conversation_id, plan, "补全逐景点攻略")
        self.store.add_message(
            conversation_id,
            "assistant",
            f"已补全逐景点攻略，其中 {len(matched_ids)} 个景点使用了可追溯资料。",
            metadata={"change_summary": "补全逐景点攻略"},
            plan_version=version,
        )
        report("saving", "攻略已保存为新版本", "completed")
        return GuideEnrichmentResult(
            plan=plan, version=version, sources=sources,
            matched_count=len(matched_ids), target_count=len(targets), saved=True,
        )
