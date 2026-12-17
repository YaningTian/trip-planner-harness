from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .models import ToolExecutionResult
from ..agents.trip_planner_agent import GuideRetrievalResult, get_trip_planner_agent
from ..models.schemas import (
    POIInfo, SourceInfo, TravelRecommendationRequest, TripPlan, TripRequest,
)
from ..services.amap_service import get_amap_service
from ..services.conversation_service import ConversationService
from ..services.guide_enrichment_service import GuideEnrichmentService
from ..services.rag_service import RetrievalIntent, get_rag_service, planning_knowledge_query
from ..services.travel_recommendation_service import get_travel_recommendation_service


class EmptyArgs(BaseModel):
    pass


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    city: str | None = Field(default=None, max_length=60)
    intent: Literal["general", "rules", "entity", "planning"] = "general"


class SearchPoiArgs(BaseModel):
    city: str = Field(min_length=1, max_length=60)
    keywords: str = Field(min_length=1, max_length=100)
    kind: Literal["attraction", "meal", "hotel"] = "attraction"


class WeatherArgs(BaseModel):
    city: str = Field(min_length=1, max_length=60)


class BuildPlanArgs(BaseModel):
    request: TripRequest


class RecommendArgs(BaseModel):
    request: TravelRecommendationRequest


class FinishRunArgs(BaseModel):
    outcome: Literal["awaiting_input", "answer_ready", "plan_ready", "recommendations_ready"]
    message: str = Field(min_length=1, max_length=4000)


@dataclass
class ToolContext:
    run_id: str
    conversation_id: str
    store: ConversationService
    artifacts: dict[str, Any]
    emit: Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], ToolExecutionResult]
    public_name: str
    parallel_safe: bool = True

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class TravelToolRegistry:
    def __init__(
        self,
        store: ConversationService,
        *,
        rag_provider: Callable[[], Any] = get_rag_service,
        amap_provider: Callable[[], Any] = get_amap_service,
        planner_provider: Callable[[], Any] = get_trip_planner_agent,
        recommendation_provider: Callable[[], Any] = get_travel_recommendation_service,
    ) -> None:
        self.store = store
        self.rag_provider = rag_provider
        self.amap_provider = amap_provider
        self.planner_provider = planner_provider
        self.recommendation_provider = recommendation_provider
        self._tools = {
            spec.name: spec for spec in [
                ToolSpec("inspect_conversation", "读取当前会话计划和版本。", EmptyArgs, self._inspect, "读取会话"),
                ToolSpec("search_knowledge", "检索可引用的稳定旅行知识。", SearchKnowledgeArgs, self._knowledge, "检索旅行知识"),
                ToolSpec("search_poi", "从高德搜索真实景点、餐厅或酒店。", SearchPoiArgs, self._poi, "搜索高德地点"),
                ToolSpec("get_weather", "查询高德近期天气预报。", WeatherArgs, self._weather, "查询天气"),
                ToolSpec("build_grounded_plan", "根据完整条件生成经过候选回填和校验的旅行计划。", BuildPlanArgs, self._build_plan, "生成可靠行程", False),
                ToolSpec("recommend_travel", "查询飞猪商品并用高德补齐门到门路线。", RecommendArgs, self._recommend, "生成出行推荐", False),
                ToolSpec("enrich_plan_guides", "为当前已保存计划补充可追溯攻略。", EmptyArgs, self._enrich, "补充景点攻略", False),
                ToolSpec("refresh_plan_weather", "刷新当前已保存计划的高德天气。", EmptyArgs, self._refresh_weather, "刷新计划天气", False),
                ToolSpec("finish_run", "完成本次运行并给出用户可见消息。", FinishRunArgs, self._finish, "完成运行", False),
            ]
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [item.schema() for item in self._tools.values()]

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def _inspect(self, ctx: ToolContext, _args: EmptyArgs) -> ToolExecutionResult:
        detail = ctx.store.get(ctx.conversation_id)
        payload = {"plan_version": detail.current_plan_version,
                   "current_plan": detail.current_plan.model_dump(mode="json") if detail.current_plan else None}
        return ToolExecutionResult(model_content=json.dumps(payload, ensure_ascii=False), public_summary="已读取当前计划和版本。")

    def _knowledge(self, ctx: ToolContext, args: SearchKnowledgeArgs) -> ToolExecutionResult:
        intent = RetrievalIntent(args.intent)
        items = self.rag_provider().search(args.query, ctx.conversation_id, args.city, intent)
        payload = [item.model_dump(mode="json") for item in items]
        return ToolExecutionResult(model_content=json.dumps(payload, ensure_ascii=False),
                                   public_summary=f"检索到 {len(items)} 条可引用资料。",
                                   artifact_type="sources", artifact=payload, degraded=not bool(items))

    def _poi(self, _ctx: ToolContext, args: SearchPoiArgs) -> ToolExecutionResult:
        items = self.amap_provider().search_poi(args.keywords, args.city)
        payload = [item.model_dump(mode="json") for item in items]
        return ToolExecutionResult(model_content=json.dumps(payload, ensure_ascii=False),
                                   public_summary=f"高德返回 {len(items)} 个{args.kind}候选。", degraded=not bool(items))

    def _weather(self, _ctx: ToolContext, args: WeatherArgs) -> ToolExecutionResult:
        items = self.amap_provider().get_weather(args.city)
        payload = [item.model_dump(mode="json") for item in items]
        return ToolExecutionResult(model_content=json.dumps(payload, ensure_ascii=False),
                                   public_summary=f"取得 {len(items)} 天天气预报。", degraded=not bool(items))

    def _guide_loader(self, conversation_id: str, city: str, items: list[POIInfo]) -> GuideRetrievalResult:
        rag, found, failed, no_match = self.rag_provider(), {}, 0, 0
        with ThreadPoolExecutor(max_workers=min(3, max(1, len(items)))) as pool:
            futures = {pool.submit(rag.search, f"{city} {item.name} 景点攻略 预约 开放时间 游览注意事项",
                                   conversation_id, city, RetrievalIntent.RULES): item for item in items}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    found[item.id] = future.result()[:3]
                    no_match += int(not found[item.id])
                except Exception:
                    found[item.id] = []
                    failed += 1
        return GuideRetrievalResult(found, failed_count=failed, no_match_count=no_match)

    def _build_plan(self, ctx: ToolContext, args: BuildPlanArgs) -> ToolExecutionResult:
        request, rag = args.request, self.rag_provider()
        sources: list[Any] = []

        def load_knowledge():
            found = rag.search(planning_knowledge_query(request.city, request.preferences, request.free_text_input or ""),
                               ctx.conversation_id, request.city, RetrievalIntent.PLANNING)
            sources.extend(found)
            return found

        def progress(stage: str, message: str, state: str = "running") -> None:
            ctx.emit("phase_changed", {"phase": stage, "message": message, "state": state})

        plan = self.planner_provider().plan_trip(
            request, knowledge_loader=load_knowledge,
            guide_knowledge_loader=lambda items: self._guide_loader(ctx.conversation_id, request.city, items),
            progress=progress,
        )
        payload = plan.model_dump(mode="json")
        return ToolExecutionResult(model_content=json.dumps({"plan_ready": True, "city": plan.city,
                                   "days": len(plan.days)}, ensure_ascii=False),
                                   public_summary=f"已生成并校验 {plan.city} {len(plan.days)} 天行程。",
                                   artifact_type="plan", artifact=payload)

    def _recommend(self, _ctx: ToolContext, args: RecommendArgs) -> ToolExecutionResult:
        result = self.recommendation_provider().recommend(args.request)
        payload = result.model_dump(mode="json")
        return ToolExecutionResult(model_content=json.dumps({"recommendations_ready": True,
                                   "cards": len(result.cards)}, ensure_ascii=False),
                                   public_summary=f"已生成 {len(result.cards)} 个门到门方案。",
                                   artifact_type="recommendations", artifact=payload)

    def _enrich(self, ctx: ToolContext, _args: EmptyArgs) -> ToolExecutionResult:
        result = GuideEnrichmentService(ctx.store).enrich(ctx.conversation_id)
        payload = result.plan.model_dump(mode="json")
        return ToolExecutionResult(model_content=json.dumps({"matched": result.matched_count,
                                   "targets": result.target_count}, ensure_ascii=False),
                                   public_summary=f"已为 {result.matched_count}/{result.target_count} 个景点补充资料。",
                                   artifact_type="plan", artifact=payload)

    def _refresh_weather(self, ctx: ToolContext, _args: EmptyArgs) -> ToolExecutionResult:
        detail = ctx.store.get(ctx.conversation_id)
        if not detail.current_plan:
            raise ValueError("当前会话没有可刷新天气的计划。")
        plan = detail.current_plan.model_copy(deep=True)
        wanted = {day.date for day in plan.days}
        weather = [item.model_copy(deep=True) for item in self.amap_provider().get_weather(plan.city) if item.date in wanted]
        if not weather:
            raise ValueError("高德近期预报尚未覆盖该行程。")
        fetched_at = datetime.now(timezone.utc).isoformat()
        for item in weather:
            item.source = SourceInfo(source_type="amap_weather", label="高德天气", fetched_at=fetched_at, data_level="live")
        plan.weather_info = weather
        version = ctx.store.save_plan(ctx.conversation_id, plan, "刷新高德天气预报")
        return ToolExecutionResult(model_content=json.dumps({"updated_days": len(weather), "version": version}),
                                   public_summary=f"已刷新 {len(weather)} 天天气。",
                                   artifact_type="plan", artifact=plan.model_dump(mode="json"))

    def _finish(self, _ctx: ToolContext, args: FinishRunArgs) -> ToolExecutionResult:
        return ToolExecutionResult(model_content=args.model_dump_json(), public_summary="Agent 已整理最终结果。",
                                   artifact_type="finish", artifact=args.model_dump())
