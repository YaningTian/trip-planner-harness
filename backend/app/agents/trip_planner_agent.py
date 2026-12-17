"""多智能体旅行规划系统"""

import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from ..agent_runtime import SimpleAgent
from ..agent_runtime.tools import MCPTool
from ..services.amap_service import AmapService, amap_mcp_env, get_amap_route_pool
from ..services.llm_service import get_llm
from ..services.ttl_cache import TTLCache
from ..models.schemas import (
    Budget,
    AttractionGuide,
    ItineraryRouteLeg,
    KnowledgeSource,
    POIInfo,
    SourceInfo,
    TripRequest,
    TripPlan,
    WeatherInfo,
)
from ..config import get_settings

AMAP_MCP_REQUIREMENTS = str(Path(__file__).resolve().parents[2] / "amap-mcp-requirements.txt")


@dataclass
class GuideRetrievalResult:
    sources_by_poi: dict[str, list[KnowledgeSource]]
    failed_count: int = 0
    no_match_count: int = 0


def _guide_result(value: GuideRetrievalResult | dict[str, list[KnowledgeSource]]) -> GuideRetrievalResult:
    return value if isinstance(value, GuideRetrievalResult) else GuideRetrievalResult(value)


def _guide_progress(result: GuideRetrievalResult, matched: int, total: int) -> tuple[str, str]:
    if result.failed_count:
        if result.failed_count >= total:
            return "知识库查询失败，已提供明确标记的通用攻略", "degraded"
        return (
            f"{matched} 个景点使用了知识资料，另有 {result.failed_count} 个查询失败",
            "degraded",
        )
    if matched:
        return f"逐景点攻略整理完成，{matched} 个景点使用了知识资料", "completed"
    return "知识库暂无匹配资料，已提供明确标记的通用攻略", "degraded"

# ============ Agent提示词 ============

ATTRACTION_AGENT_PROMPT = """你是景点搜索专家。你的任务是根据城市和用户偏好搜索合适的景点。

**重要提示:**
你必须使用工具来搜索景点!不要自己编造景点信息!

**工具调用格式:**
使用maps_text_search工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=景点关键词,city=城市名]`

**示例:**
用户: "搜索北京的历史文化景点"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=历史文化,city=北京]

用户: "搜索上海的公园"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=公园,city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 参数用逗号分隔
"""

WEATHER_AGENT_PROMPT = """你是天气查询专家。你的任务是查询指定城市的天气信息。

**重要提示:**
你必须使用工具来查询天气!不要自己编造天气信息!

**工具调用格式:**
使用maps_weather工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_weather:city=城市名]`

**示例:**
用户: "查询北京天气"
你的回复: [TOOL_CALL:amap_maps_weather:city=北京]

用户: "上海的天气怎么样"
你的回复: [TOOL_CALL:amap_maps_weather:city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
"""

HOTEL_AGENT_PROMPT = """你是酒店推荐专家。你的任务是根据城市和景点位置推荐合适的酒店。

**重要提示:**
你必须使用工具来搜索酒店!不要自己编造酒店信息!

**工具调用格式:**
使用maps_text_search工具搜索酒店时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=酒店,city=城市名]`

**示例:**
用户: "搜索北京的酒店"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=酒店,city=北京]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 关键词使用"酒店"或"宾馆"
"""

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息和天气信息,生成详细的旅行计划。

请严格按照以下JSON格式返回旅行计划:
```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "start_time": "09:00",
          "end_time": "11:00",
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "start_time": "07:30", "end_time": "08:15", "description": "早餐描述", "estimated_cost": 0},
        {"type": "lunch", "name": "午餐推荐", "start_time": "12:00", "end_time": "13:00", "description": "午餐描述", "estimated_cost": 0},
        {"type": "dinner", "name": "晚餐推荐", "start_time": "18:00", "end_time": "19:00", "description": "晚餐描述", "estimated_cost": 0}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
```

**重要提示:**
1. weather_info数组必须包含每一天的天气信息
2. 温度必须是纯数字(不要带°C等单位)
3. 每天安排2-3个景点
4. 考虑景点之间的距离和游览时间
5. 每天必须包含早中晚三餐
6. 提供实用的旅行建议
7. **必须包含预算信息**:
   - 景点门票价格(ticket_price)
   - 餐饮预估费用(estimated_cost)
   - 酒店预估费用(estimated_cost)
   - 预算汇总(budget)包含各项总费用
8. 景点、餐厅和酒店只能从候选列表中选择，并原样返回候选的 poi_id 与 name
9. 不得猜测门票、酒店或餐饮价格；候选未提供价格时数值填 0，服务端会将它标记为“未知”，不得宣称为免费
10. 稳定知识资料只用于预约、文化背景、季节与游览建议，不能覆盖实时 POI、天气或价格
11. 酒店只安排在需要过夜的日期；最后一天是返程日，hotel 必须为 null，住宿写“返程日退房，不再住宿”
12. 餐饮候选数量足够时，每一餐必须选择不同的 poi_id，不得在多天或同一天重复安排同一家餐厅
13. 每个景点和餐饮必须返回 start_time/end_time，同一天内不得重叠，并必须为连续活动预留交通时间
"""


class MultiAgentTripPlanner:
    """多智能体旅行规划系统"""

    def __init__(self):
        """初始化多智能体系统"""
        print("🔄 开始初始化多智能体旅行规划系统...")

        try:
            settings = get_settings()
            self.llm = get_llm()

            # 每个检索 Agent 有独立的长期 MCP 会话，允许并行访问 stdio 服务。
            def new_amap_tool() -> MCPTool:
                return MCPTool(name="amap", description="高德地图服务", server_command=["uvx", "--python", "3.11", "--with-requirements", AMAP_MCP_REQUIREMENTS, "amap-mcp-server"],
                               env=amap_mcp_env(), auto_expand=True,
                               request_timeout=settings.amap_mcp_timeout_seconds,
                               startup_timeout=settings.amap_mcp_startup_timeout_seconds)
            self.amap_tools = [new_amap_tool() for _ in range(4)]
            self.attraction_service = AmapService(self.amap_tools[0])
            self.food_service = AmapService(self.amap_tools[1])
            self.weather_service = AmapService(self.amap_tools[2])
            self.hotel_service = AmapService(self.amap_tools[3])
            self.provider_cache = TTLCache(max_entries=128)
            # 创建景点搜索Agent
            print("  - 创建景点搜索Agent...")
            self.attraction_agent = SimpleAgent(
                name="景点搜索专家",
                llm=self.llm,
                system_prompt=ATTRACTION_AGENT_PROMPT
            )
            self.attraction_agent.add_tool(self.amap_tools[0])

            # 创建天气查询Agent
            print("  - 创建天气查询Agent...")
            self.weather_agent = SimpleAgent(
                name="天气查询专家",
                llm=self.llm,
                system_prompt=WEATHER_AGENT_PROMPT
            )
            self.weather_agent.add_tool(self.amap_tools[2])

            # 创建酒店推荐Agent
            print("  - 创建酒店推荐Agent...")
            self.hotel_agent = SimpleAgent(
                name="酒店推荐专家",
                llm=self.llm,
                system_prompt=HOTEL_AGENT_PROMPT
            )
            self.hotel_agent.add_tool(self.amap_tools[3])

            # 创建行程规划Agent(不需要工具)
            print("  - 创建行程规划Agent...")
            self.planner_agent = SimpleAgent(
                name="行程规划专家",
                llm=self.llm,
                system_prompt=PLANNER_AGENT_PROMPT
            )

            print(f"✅ 多智能体系统初始化成功")
            print(f"   景点搜索Agent: {len(self.attraction_agent.list_tools())} 个工具")
            print(f"   天气查询Agent: {len(self.weather_agent.list_tools())} 个工具")
            print(f"   酒店推荐Agent: {len(self.hotel_agent.list_tools())} 个工具")

        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")
            if get_settings().debug:
                import traceback
                traceback.print_exc()
            raise

    def plan_trip(
        self,
        request: TripRequest,
        knowledge_sources: list[KnowledgeSource] | None = None,
        existing_plan: TripPlan | None = None,
        knowledge_loader: Callable[[], list[KnowledgeSource]] | None = None,
        guide_knowledge_loader: Callable[[list[POIInfo]], GuideRetrievalResult | dict[str, list[KnowledgeSource]]] | None = None,
        progress: Callable[[str, str, str], None] | None = None,
    ) -> TripPlan:
        """
        使用多智能体协作生成旅行计划

        Args:
            request: 旅行请求

        Returns:
            旅行计划
        """
        try:
            print(f"\n{'='*60}")
            print(f"🚀 开始多智能体协作规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'='*60}\n")

            report = progress or (lambda _stage, _message, _state="running": None)
            knowledge_sources = knowledge_sources or []
            if existing_plan and self._is_date_only_change(existing_plan, request):
                report("knowledge", "沿用已验证的旅行知识与地点", "completed")
                report("poi", "沿用当前计划中的景点与餐饮", "completed")
                report("weather_hotel", "正在刷新旅行日期对应的天气", "running")
                plan = self._update_dates_only(existing_plan, request, knowledge_sources)
                report("weather_hotel", "天气刷新完成", "completed")
                report("guides", "正在检查逐景点攻略", "running")
                missing_guides = [item for day in plan.days for item in day.attractions if item.guide is None]
                try:
                    if missing_guides and guide_knowledge_loader:
                        candidates = [
                            POIInfo(id=item.poi_id or item.name, name=item.name, type=item.category or "景点",
                                    address=item.address, location=item.location)
                            for item in missing_guides
                        ]
                        retrieved = _guide_result(guide_knowledge_loader(candidates))
                        self._enrich_attraction_guides(plan, retrieved.sources_by_poi)
                    else:
                        retrieved = GuideRetrievalResult({})
                        self._ensure_fallback_guides(plan)
                    matched = sum(
                        bool(item.guide and item.guide.sources)
                        for day in plan.days for item in day.attractions
                    )
                    message, state = (
                        _guide_progress(retrieved, matched, len(missing_guides))
                        if missing_guides else ("逐景点攻略已就绪", "completed")
                    )
                    report("guides", message, state)
                except Exception:
                    self._ensure_fallback_guides(plan)
                    report("guides", "详细资料暂不可用，已提供明确标记的通用攻略", "degraded")
                self._validate_guides(plan)
                report("day_routes", "正在刷新每日路线", "running")
                route_failures = self._enrich_day_routes(plan, report)
                report("day_routes", "每日路线已刷新" if not route_failures else "部分路线暂不可用", "completed" if not route_failures else "degraded")
                report("validating", "正在校验更新后的日期与天气", "running")
                report("validating", "行程约束校验通过", "completed")
                return plan

            # Stable knowledge and four live categories run concurrently. Each live
            # category owns a separate long-lived MCP session.
            print("📍 并发搜索知识、景点、餐饮、天气和酒店...")
            report("knowledge", "正在检索可引用的旅行知识", "running")
            report("poi", "正在查询景点与餐饮", "running")
            needs_hotel = request.travel_days > 1
            report("weather_hotel", "正在查询天气与住宿" if needs_hotel else "正在查询天气", "running")
            results: dict[str, Any] = {"knowledge": knowledge_sources}
            completed_groups = {"poi": 0, "weather_hotel": 0}
            weather_degraded = False
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = {
                    pool.submit(self._search_attractions, request): "attractions",
                    pool.submit(self._search_food, request): "meals",
                    pool.submit(self._cached_weather, request.city): "weather",
                }
                if needs_hotel:
                    futures[pool.submit(
                        self._cached_pois, "hotel", self.hotel_service,
                        f"{request.accommodation} 酒店", request.city, 900,
                    )] = "hotels"
                if knowledge_loader:
                    futures[pool.submit(knowledge_loader)] = "knowledge"
                else:
                    report("knowledge", "未配置额外知识资料，继续使用实时数据", "completed")
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        results[name] = future.result()
                    except Exception:
                        if name == "knowledge":
                            results[name] = []
                            report("knowledge", "知识库暂不可用，已使用实时数据继续规划", "degraded")
                            continue
                        if name == "weather":
                            # Weather is useful context but is not grounding for
                            # POIs/hotels.  A transient provider failure must not
                            # discard an otherwise valid itinerary.
                            results[name] = []
                            weather_degraded = True
                            completed_groups["weather_hotel"] += 1
                            report(
                                "weather_hotel",
                                "高德天气暂不可用，继续生成行程；可在预报窗口内稍后刷新",
                                "degraded",
                            )
                            continue
                        stage = "poi" if name in {"attractions", "meals"} else "weather_hotel"
                        report(stage, "实时数据查询失败", "failed")
                        raise
                    if name == "knowledge":
                        report("knowledge", "旅行知识检索完成", "completed")
                    elif name in {"attractions", "meals"}:
                        completed_groups["poi"] += 1
                        label = "景点" if name == "attractions" else "餐饮"
                        message = "景点与餐饮查询完成" if completed_groups["poi"] == 2 else f"{label}查询完成，正在等待另一类数据"
                        report("poi", message, "completed" if completed_groups["poi"] == 2 else "running")
                    else:
                        completed_groups["weather_hotel"] += 1
                        label = "天气" if name == "weather" else "住宿"
                        expected = 2 if needs_hotel else 1
                        message = ("天气与住宿查询完成" if needs_hotel else "天气查询完成") if completed_groups["weather_hotel"] == expected else f"{label}查询完成，正在等待另一类数据"
                        final_state = (
                            "degraded" if weather_degraded and completed_groups["weather_hotel"] == expected
                            else "completed" if completed_groups["weather_hotel"] == expected
                            else "running"
                        )
                        if final_state == "degraded":
                            message = "住宿查询完成；天气暂不可用，可稍后刷新"
                        report("weather_hotel", message, final_state)

            knowledge_sources = list(results.get("knowledge") or knowledge_sources)
            attractions = results["attractions"]
            meals = results["meals"]
            weather = results["weather"]
            hotels = results.get("hotels", [])

            if not attractions:
                report("poi", "未找到可用于规划的真实景点", "failed")
                raise RuntimeError("高德未返回可用于规划的景点候选。")
            if not meals:
                report("poi", "未找到可用于规划的真实餐饮", "failed")
                raise RuntimeError("高德未返回可用于规划的餐饮候选。")
            if needs_hotel and not hotels:
                report("weather_hotel", "未找到可用于规划的真实住宿", "failed")
                raise RuntimeError("高德未返回可用于规划的酒店候选。")

            report("composing", "正在根据真实候选编排行程", "running")
            print("📋 步骤4: 生成行程计划...")
            planner_query = self._build_planner_query(
                request,
                attractions,
                meals,
                weather,
                hotels,
                knowledge_sources,
            )
            planner_response = json.dumps(self.llm.complete_json([
                {"role": "system", "content": PLANNER_AGENT_PROMPT},
                {"role": "user", "content": planner_query},
            ]), ensure_ascii=False)
            print(f"行程规划结果: {planner_response[:300]}...\n")

            report("composing", "行程编排完成", "completed")
            # 解析最终计划
            trip_plan = self._parse_response(
                planner_response,
                request,
                attractions=attractions,
                meals=meals,
                weather=weather,
                hotels=hotels,
                knowledge_sources=knowledge_sources,
            )
            report("guides", "正在为每个景点整理可追溯攻略", "running")
            guide_sources: dict[str, list[KnowledgeSource]] = {}
            try:
                selected = [item for day in trip_plan.days for item in day.attractions]
                selected_pois = [
                    item for item in attractions
                    if any(chosen.poi_id == item.id for chosen in selected)
                ]
                if guide_knowledge_loader:
                    retrieved = _guide_result(guide_knowledge_loader(selected_pois))
                    guide_sources = retrieved.sources_by_poi
                else:
                    retrieved = GuideRetrievalResult({})
                self._enrich_attraction_guides(trip_plan, guide_sources)
                matched = sum(bool(value) for value in guide_sources.values())
                message, state = _guide_progress(retrieved, matched, len(selected_pois))
                report("guides", message, state)
            except Exception:
                self._ensure_fallback_guides(trip_plan)
                report("guides", "详细资料暂不可用，已提供明确标记的通用攻略", "degraded")

            report("day_routes", "正在计算每日景点间真实路线", "running")
            route_failures = self._enrich_day_routes(trip_plan, report)
            report(
                "day_routes",
                "每日路线计算完成" if not route_failures else "部分路线暂不可用，已保留导航入口",
                "completed" if not route_failures else "degraded",
            )
            report("validating", "正在校验日期、来源、餐饮、攻略与预算", "running")
            self._validate_plan(trip_plan, request)
            self._validate_guides(trip_plan)
            report("validating", "行程约束校验通过", "completed")

            print(f"{'='*60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'='*60}\n")

            return trip_plan

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")
            if get_settings().debug:
                import traceback
                traceback.print_exc()
            raise RuntimeError(f"旅行计划生成失败: {e}") from e
    
    @staticmethod
    def _dedupe_pois(groups: Iterable[list[POIInfo]]) -> list[POIInfo]:
        unique: dict[str, POIInfo] = {}
        for group in groups:
            for item in group:
                key = item.id or f"{item.name}|{item.address}"
                unique.setdefault(key, item)
        return list(unique.values())

    def _cached_pois(self, kind: str, service: AmapService, keyword: str, city: str, ttl: int = 900) -> list[POIInfo]:
        value, _hit = self.provider_cache.get_or_load(
            ("poi", kind, city.strip().lower(), keyword.strip().lower()),
            ttl,
            lambda: service.search_poi(keyword, city),
        )
        return value

    def _cached_weather(self, city: str) -> list[WeatherInfo]:
        value, _hit = self.provider_cache.get_or_load(
            ("weather", city.strip().lower()), 300,
            lambda: self.weather_service.get_weather(city),
        )
        return value

    def _search_attractions(self, request: TripRequest) -> list[POIInfo]:
        # A hard constraint must be represented by an actual provider candidate,
        # not merely handed to the planner as text.  Otherwise the model can
        # mention a must-visit place in its prose but cannot put its verified POI
        # into the structured itinerary (and correctly fails grounding later).
        # Search the exact names first so a broad preference query cannot crowd
        # them out of the candidate list.
        attraction_queries = [*request.must_visit, *request.preferences[:2], "景点"]
        attraction_groups = [
            self._cached_pois("attraction", self.attraction_service, keyword, request.city)
            for keyword in dict.fromkeys(attraction_queries)
        ]
        return self._dedupe_pois(attraction_groups)

    def _search_food(self, request: TripRequest) -> list[POIInfo]:
        food_queries = ["特色餐厅", "当地美食"]
        food_groups = [
            self._cached_pois("meal", self.food_service, keyword, request.city)
            for keyword in food_queries
        ]
        return self._dedupe_pois(food_groups)

    @staticmethod
    def _poi_payload(items: list[POIInfo]) -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in items]

    def _build_planner_query(
        self,
        request: TripRequest,
        attractions: list[POIInfo],
        meals: list[POIInfo],
        weather: list[WeatherInfo],
        hotels: list[POIInfo],
        knowledge_sources: list[KnowledgeSource],
    ) -> str:
        """构建行程规划查询"""
        stable_knowledge = [
            {
                "document_id": source.document_id,
                "title": source.title,
                "excerpt": source.excerpt,
                "updated_at": source.updated_at,
                "rights_status": source.rights_status,
                "reference_notice": source.reference_notice,
            }
            for source in knowledge_sources
        ]
        query = f"""请根据以下信息生成{request.city}的{request.travel_days}天旅行计划:

**基本信息:**
- 城市: {request.city}
- 日期: {request.start_date} 至 {request.end_date}
- 天数: {request.travel_days}天
- 交通方式: {request.transportation}
- 住宿: {request.accommodation}
- 偏好: {', '.join(request.preferences) if request.preferences else '无'}
- 出发地: {request.origin or '未提供'}
- 出行人数: {request.adults} 成人 + {request.children} 儿童
- 预算上限: {f'{request.budget_limit:g} 元' if request.budget_limit is not None else '未限定'}
- 抵达/离开时间: {request.arrival_time or '未限定'} / {request.departure_time or '未限定'}
- 必去地点: {', '.join(request.must_visit) if request.must_visit else '无'}
- 排除地点: {', '.join(request.avoid_pois) if request.avoid_pois else '无'}
- 饮食要求: {', '.join(request.dietary_requirements) if request.dietary_requirements else '无'}
- 行动/无障碍要求: {', '.join(request.accessibility_needs) if request.accessibility_needs else '无'}

**景点候选（只能从中选择，必须保留 poi_id）:**
{json.dumps(self._poi_payload(attractions), ensure_ascii=False)}

**餐饮候选（早中晚餐均只能从中选择，必须保留 poi_id）:**
{json.dumps(self._poi_payload(meals), ensure_ascii=False)}

**高德天气:**
{json.dumps([item.model_dump(mode="json") for item in weather], ensure_ascii=False)}

**酒店候选（只能从中选择，必须保留 poi_id）:**
{json.dumps(self._poi_payload(hotels), ensure_ascii=False)}

**可引用的稳定知识资料:**
{json.dumps(stable_knowledge, ensure_ascii=False)}

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 仅在需要过夜的日期推荐一个候选酒店；最后一天 hotel 必须为 null，accommodation 写“返程日退房，不再住宿”
4. 考虑景点之间的距离和交通方式
5. 返回完整的JSON格式数据
6. 坐标、地址和名称必须原样使用候选数据，禁止自己补写
7. 资料中的预约与游览建议可写入 description 或 overall_suggestions
8. rights_status=unverified 的资料只能表述为历史参考，不得称为官方、当前或已核实事实
9. 必须遵守上述必去、排除、时间、饮食与行动要求；无法满足时不得伪造已满足
10. 每个景点和餐饮都返回 HH:MM 的 start_time/end_time，活动不得重叠
"""
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"

        return query
    
    def _parse_response(
        self,
        response: str,
        request: TripRequest,
        *,
        attractions: list[POIInfo] | None = None,
        meals: list[POIInfo] | None = None,
        weather: list[WeatherInfo] | None = None,
        hotels: list[POIInfo] | None = None,
        knowledge_sources: list[KnowledgeSource] | None = None,
    ) -> TripPlan:
        """
        解析Agent响应
        
        Args:
            response: Agent响应文本
            request: 原始请求
            
        Returns:
            旅行计划
        """
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                # 直接查找JSON对象
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                raise ValueError("响应中未找到JSON数据")
            
            # 解析JSON
            data = json.loads(json_str)
            
            # 转换为TripPlan对象
            trip_plan = TripPlan(**data)
            trip_plan.adults = request.adults
            trip_plan.children = request.children
            trip_plan.requested_budget = request.budget_limit
            trip_plan.applied_constraints = [
                *([f"必去：{', '.join(request.must_visit)}"] if request.must_visit else []),
                *([f"排除：{', '.join(request.avoid_pois)}"] if request.avoid_pois else []),
                *([f"饮食：{', '.join(request.dietary_requirements)}"] if request.dietary_requirements else []),
                *([f"行动要求：{', '.join(request.accessibility_needs)}"] if request.accessibility_needs else []),
            ]
            trip_plan = self._hydrate_verified_facts(
                trip_plan,
                attractions or [],
                meals or [],
                weather or [],
                hotels or [],
                knowledge_sources or [],
            )
            trip_plan.budget = self._recompute_budget(trip_plan, request)
            self._validate_plan(trip_plan, request)
            return trip_plan
            
        except Exception as e:
            raise ValueError(f"模型未返回有效旅行计划: {e}") from e

    @staticmethod
    def _guide_source(source: KnowledgeSource) -> SourceInfo:
        return SourceInfo(
            source_type="rag_document",
            label=source.title,
            reference_id=source.document_id,
            source_url=source.source_url or (source.source_urls[0] if source.source_urls else None),
            fetched_at=source.verified_at or source.updated_at,
            data_level="historical_reference" if source.rights_status == "unverified" else "stable",
            license=source.license,
            rights_status=source.rights_status,
            reference_notice=source.reference_notice,
        )

    @staticmethod
    def _fallback_guide(attraction: Any) -> AttractionGuide:
        return AttractionGuide(
            summary=attraction.description or f"{attraction.name}的基础游览信息。",
            highlights=[attraction.category or "景点"],
            visit_order=["到达后先查看现场导览与开放区域，再按个人兴趣游览。"],
            recommended_time=f"建议预留约 {attraction.visit_duration} 分钟。",
            opening_hours_note="开放时间可能调整，请出行前通过景区官方渠道确认。",
            reservation_note="预约、实名与门票要求可能变化，请出行前通过景区官方渠道确认。",
            transport_tip="可使用卡片中的高德入口查看实时导航。",
            practical_tips=["根据天气准备防晒、雨具和饮水。", "节假日建议预留排队时间。"],
            content_level="ai_advice",
            sources=[],
            generation_notice="AI 通用建议，请结合现场和官方信息核实。",
        )

    def _ensure_fallback_guides(self, plan: TripPlan) -> None:
        for day in plan.days:
            for attraction in day.attractions:
                if attraction.guide is None:
                    attraction.guide = self._fallback_guide(attraction)

    def _guide_batch(
        self, attractions: list[Any], source_map: dict[str, list[KnowledgeSource]],
    ) -> dict[str, dict[str, Any]]:
        payload = []
        for attraction in attractions:
            allowed = source_map.get(attraction.poi_id or "", [])[:3]
            payload.append({
                "poi_id": attraction.poi_id,
                "name": attraction.name,
                "description": attraction.description,
                "category": attraction.category,
                "visit_duration": attraction.visit_duration,
                "sources": [{
                    "document_id": source.document_id,
                    "title": source.title,
                    "excerpt": source.excerpt,
                    "reliability": source.reliability,
                    "rights_status": source.rights_status,
                    "reference_notice": source.reference_notice,
                } for source in allowed],
            })
        result = self.llm.complete_json([
            {"role": "system", "content": """你是旅行景点攻略编辑。只返回 JSON 对象 {\"guides\":[...]}。每项必须保留 poi_id，并包含 summary、highlights、visit_order、recommended_time、opening_hours_note、reservation_note、transport_tip、practical_tips、source_document_ids。只能引用输入 sources 中的 document_id。资料没有明确支持开放时间、票价或预约规则时，不得给出确定事实，必须写成出行前通过官方渠道确认。允许补充一般性游览建议，但不得伪装成官方事实。"""},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        guides = result.get("guides") if isinstance(result, dict) else None
        if not isinstance(guides, list):
            raise ValueError("攻略模型未返回 guides 数组")
        return {
            str(item.get("poi_id")): item
            for item in guides if isinstance(item, dict) and item.get("poi_id")
        }

    def _enrich_attraction_guides(
        self, plan: TripPlan, source_map: dict[str, list[KnowledgeSource]],
        target_poi_ids: set[str] | None = None,
    ) -> None:
        attractions = [
            item for day in plan.days for item in day.attractions
            if target_poi_ids is None or (item.poi_id or "") in target_poi_ids
        ]
        batches = [attractions[index:index + 8] for index in range(0, len(attractions), 8)]
        generated: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(2, max(1, len(batches)))) as pool:
            futures = [pool.submit(self._guide_batch, batch, source_map) for batch in batches]
            for future in as_completed(futures):
                try:
                    generated.update(future.result())
                except Exception:
                    continue

        for attraction in attractions:
            poi_id = attraction.poi_id or ""
            raw = generated.get(poi_id)
            allowed = {source.document_id: source for source in source_map.get(poi_id, [])[:3]}
            if not raw:
                attraction.guide = self._fallback_guide(attraction)
                continue
            requested_ids = raw.get("source_document_ids") or []
            valid_sources = [allowed[item] for item in requested_ids if item in allowed]
            reliable = any(source.reliability in {"verified", "private"} for source in valid_sources)
            opening_note = str(raw.get("opening_hours_note") or "").strip()
            reservation_note = str(raw.get("reservation_note") or "").strip()
            if not reliable:
                opening_note = "开放时间可能调整，请出行前通过景区官方渠道确认。"
                reservation_note = "预约、实名与门票要求可能变化，请出行前通过景区官方渠道确认。"
            attraction.guide = AttractionGuide(
                summary=str(raw.get("summary") or attraction.description),
                highlights=[str(item) for item in (raw.get("highlights") or [])[:5] if str(item).strip()],
                visit_order=[str(item) for item in (raw.get("visit_order") or [])[:6] if str(item).strip()],
                recommended_time=str(raw.get("recommended_time") or f"建议预留约 {attraction.visit_duration} 分钟。"),
                opening_hours_note=opening_note,
                reservation_note=reservation_note,
                transport_tip=str(raw.get("transport_tip") or "可使用高德地图查看实时导航。"),
                practical_tips=[str(item) for item in (raw.get("practical_tips") or [])[:6] if str(item).strip()],
                content_level="mixed" if valid_sources else "ai_advice",
                sources=[self._guide_source(source) for source in valid_sources],
                generation_notice=(
                    "资料内容由 AI 整理；实时规则请以官方渠道为准。"
                    if valid_sources else "AI 通用建议，请结合现场和官方信息核实。"
                ),
            )
            for source in valid_sources:
                if not any(item.reference_id == source.document_id for item in plan.sources):
                    plan.sources.append(self._guide_source(source))
        self._ensure_fallback_guides(plan)

    @staticmethod
    def _route_mode(transportation: str) -> str:
        if any(token in transportation for token in ("驾车", "自驾", "出租", "打车")):
            return "driving"
        if "步行" in transportation:
            return "walking"
        return "transit"

    @staticmethod
    def _route_leg_from_data(
        origin: Any, destination: Any, mode: str, data: dict[str, Any] | None,
    ) -> ItineraryRouteLeg:
        if data is None:
            return ItineraryRouteLeg(
                origin=origin.name, destination=destination.name,
                origin_location=origin.location, destination_location=destination.location,
                mode=mode, status="unavailable", description="高德路线暂不可用，请打开地图确认实时导航。",
            )
        return ItineraryRouteLeg(
            origin=origin.name, destination=destination.name,
            origin_location=origin.location, destination_location=destination.location,
            mode=mode, status="available",
            distance_meters=float(data.get("distance") or 0),
            duration_minutes=max(0, round(float(data.get("duration") or 0) / 60)),
            transfers=int(data.get("transfers") or 0),
            walking_distance_meters=float(data.get("walking_distance") or 0),
            description=str(data.get("description") or "路线规划成功"),
            steps=[str(item) for item in (data.get("steps") or [])],
            source=SourceInfo(source_type="amap_route", label="高德地图路线", data_level="live",
                              fetched_at=datetime.now(timezone.utc).isoformat()),
        )

    def _enrich_day_routes(
        self, plan: TripPlan, report: Callable[[str, str, str], None],
    ) -> bool:
        route_refs: list[tuple[Any, Any, Any, tuple[str, str, str, str]]] = []
        unique: dict[tuple[str, str, str, str], tuple[Any, Any]] = {}
        for index, day in enumerate(plan.days):
            nodes: list[Any] = []
            if index > 0 and plan.days[index - 1].hotel:
                nodes.append(plan.days[index - 1].hotel)
            scheduled = [*day.attractions, *day.meals]
            if any(getattr(item, "start_time", None) for item in scheduled):
                scheduled.sort(key=lambda item: getattr(item, "start_time", None) or "99:99")
                nodes.extend(item for item in scheduled if getattr(item, "location", None))
            else:
                # Backward compatibility for plans created before meal time slots.
                nodes.extend(day.attractions)
            if day.hotel:
                nodes.append(day.hotel)
            mode = self._route_mode(day.transportation)
            for origin, destination in zip(nodes, nodes[1:]):
                origin_address = origin.address or origin.name
                destination_address = destination.address or destination.name
                key = (origin_address, destination_address, plan.city, mode)
                route_refs.append((day, origin, destination, key))
                unique.setdefault(key, (origin, destination))

        if not unique:
            return False
        try:
            route_pool = get_amap_route_pool()
        except Exception:
            route_pool = None
        deadline = time.monotonic() + get_settings().amap_route_stage_timeout_seconds

        def load(key: tuple[str, str, str, str]) -> dict[str, Any]:
            origin, destination = unique[key]
            value, _hit = self.provider_cache.get_or_load(
                ("itinerary-route", *key), 900,
                lambda: route_pool.call(
                    "plan_route_by_locations", origin.location, destination.location,
                    key[2], key[3],
                ),
            )
            return value

        results: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        if route_pool is not None:
            executor = ThreadPoolExecutor(max_workers=max(1, min(get_settings().amap_route_max_concurrency, 4)))
            pending = {executor.submit(load, key): key for key in unique}
            try:
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    done, _ = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                    if not done:
                        break
                    for future in done:
                        key = pending.pop(future)
                        try:
                            results[key] = future.result()
                        except Exception:
                            pass
                    report("day_routes", f"正在计算每日路线，已完成 {len(results)}/{len(unique)} 条", "running")
            finally:
                for future in pending:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)

        failed = False
        for day in plan.days:
            day.route_legs = []
            day.route_warnings = []
        for day, origin, destination, key in route_refs:
            leg = self._route_leg_from_data(origin, destination, key[3], results.get(key))
            day.route_legs.append(leg)
            if leg.status == "unavailable":
                failed = True
                day.route_warnings.append(f"{origin.name} → {destination.name} 的实时路线暂不可用。")
        if results and not any(source.source_type == "amap_route" for source in plan.sources):
            plan.sources.append(SourceInfo(
                source_type="amap_route", label="高德地图路线",
                fetched_at=datetime.now(timezone.utc).isoformat(), data_level="live",
            ))
        return failed

    @staticmethod
    def _validate_plan(plan: TripPlan, request: TripRequest) -> None:
        if plan.city != request.city:
            raise ValueError("行程城市与用户请求不一致")
        if len(plan.days) != request.travel_days:
            raise ValueError("每日行程数量与旅行天数不一致")
        expected_dates = [(datetime.strptime(request.start_date, "%Y-%m-%d").date()).toordinal() + index for index in range(request.travel_days)]
        for index, day in enumerate(plan.days):
            if day.day_index != index or datetime.strptime(day.date, "%Y-%m-%d").date().toordinal() != expected_dates[index]:
                raise ValueError("每日行程日期或序号不连续")
            if not day.attractions:
                raise ValueError("每天至少需要一个真实景点")
            required_meals = {"breakfast", "lunch", "dinner"}
            if index == 0 and request.arrival_time:
                if request.arrival_time >= "10:00":
                    required_meals.discard("breakfast")
                if request.arrival_time >= "14:00":
                    required_meals.discard("lunch")
                if request.arrival_time >= "20:00":
                    required_meals.discard("dinner")
            if index == len(plan.days) - 1 and request.departure_time:
                if request.departure_time <= "20:00":
                    required_meals.discard("dinner")
                if request.departure_time <= "14:00":
                    required_meals.discard("lunch")
                if request.departure_time <= "08:00":
                    required_meals.discard("breakfast")
            if not {meal.type for meal in day.meals}.issuperset(required_meals):
                raise ValueError("每天必须包含早、中、晚餐")

            slots = []
            for item in [*day.attractions, *day.meals]:
                start, end = getattr(item, "start_time", None), getattr(item, "end_time", None)
                if bool(start) != bool(end):
                    raise ValueError(f"活动 {item.name} 的开始和结束时间必须同时提供")
                if start and end:
                    if end <= start:
                        raise ValueError(f"活动 {item.name} 的结束时间必须晚于开始时间")
                    slots.append((start, end, item.name))
            slots.sort()
            for previous, current in zip(slots, slots[1:]):
                if current[0] < previous[1]:
                    raise ValueError(f"活动时间重叠：{previous[2]} 与 {current[2]}")
            if index == 0 and request.arrival_time and slots and slots[0][0] < request.arrival_time:
                raise ValueError("首日活动早于用户抵达时间")
            if index == len(plan.days) - 1 and request.departure_time and slots and slots[-1][1] > request.departure_time:
                raise ValueError("末日活动晚于用户离开时间")

            for item in day.attractions:
                if not item.poi_id or not item.source or item.source.source_type != "amap_poi":
                    raise ValueError(f"景点 {item.name} 缺少可验证的高德来源")
            for item in day.meals:
                if not item.poi_id or not item.source or item.source.source_type != "amap_poi":
                    raise ValueError(f"餐饮 {item.name} 缺少可验证的高德来源")
            is_return_day = day.date == request.end_date
            if is_return_day and day.hotel is not None:
                raise ValueError("返程日不应重复安排酒店")
            if not is_return_day and (not day.hotel or not day.hotel.poi_id or not day.hotel.source):
                raise ValueError("每个过夜日必须包含一个可验证来源的酒店候选")

        selected = [
            "".join(item.name.lower().split())
            for day in plan.days for item in day.attractions
        ]

        def selected_name(name: str) -> bool:
            wanted = "".join(name.lower().split())
            return any(wanted == item or wanted in item or item in wanted for item in selected)

        missing = [name for name in request.must_visit if not selected_name(name)]
        if missing:
            raise ValueError(f"行程未包含必去地点：{', '.join(missing)}")
        forbidden = [name for name in request.avoid_pois if selected_name(name)]
        if forbidden:
            raise ValueError(f"行程包含已排除地点：{', '.join(forbidden)}")

    @staticmethod
    def _validate_guides(plan: TripPlan) -> None:
        for day in plan.days:
            for item in day.attractions:
                if item.guide is None or not item.guide.summary.strip():
                    raise ValueError(f"景点 {item.name} 缺少攻略或降级攻略")

    @staticmethod
    def _amap_source(item: POIInfo, fetched_at: str) -> SourceInfo:
        reference_id = item.id or f"{item.name}|{item.address}"
        return SourceInfo(
            source_type="amap_poi",
            label="高德地图 POI",
            reference_id=reference_id,
            fetched_at=fetched_at,
            data_level="live",
        )

    @staticmethod
    def _find_candidate(
        poi_id: str | None, name: str, candidates: list[POIInfo]
    ) -> POIInfo | None:
        if poi_id:
            match = next((item for item in candidates if item.id == poi_id), None)
            if match:
                return match
        normalized = "".join(name.lower().split())
        return next(
            (
                item
                for item in candidates
                if "".join(item.name.lower().split()) == normalized
            ),
            None,
        )

    def _hydrate_verified_facts(
        self,
        plan: TripPlan,
        attractions: list[POIInfo],
        meals: list[POIInfo],
        weather: list[WeatherInfo],
        hotels: list[POIInfo],
        knowledge_sources: list[KnowledgeSource],
    ) -> TripPlan:
        """Replace model-produced facts with exact provider records and provenance."""
        fetched_at = datetime.now(timezone.utc).isoformat()
        used_attractions: set[str] = set()
        used_meals: set[str] = set()
        meal_slots = sum(len(item.meals) for item in plan.days)
        unique_meal_candidates = {
            item.id or item.name for item in meals
        }
        meal_adjusted = False
        unmatched_meal_adjusted = False
        meal_candidates_exhausted = False

        for day in plan.days:
            if day.date == plan.end_date:
                day.hotel = None
                day.accommodation = "返程日退房，不再住宿"
            for attraction in day.attractions:
                candidate = self._find_candidate(
                    attraction.poi_id, attraction.name, attractions
                )
                if candidate is None:
                    raise ValueError(f"模型选择了候选列表外的景点：{attraction.name}")
                if candidate.id and candidate.id in used_attractions:
                    raise ValueError(f"行程包含重复景点：{candidate.name}")
                used_attractions.add(candidate.id or candidate.name)
                attraction.poi_id = candidate.id or f"{candidate.name}|{candidate.address}"
                attraction.name = candidate.name
                attraction.address = candidate.address
                attraction.location = candidate.location
                attraction.category = candidate.type or attraction.category
                attraction.ticket_price = 0
                attraction.source = self._amap_source(candidate, fetched_at)

            for meal in day.meals:
                candidate = self._find_candidate(meal.poi_id, meal.name, meals)
                if candidate is None:
                    # A meal is not a user-specified hard destination.  When the
                    # model hallucinates a restaurant name, retain source
                    # integrity by replacing it with an unused *real* Amap meal
                    # candidate rather than rejecting the entire otherwise valid
                    # itinerary.  This never accepts the invented POI; its name,
                    # address, coordinates and source are all overwritten below.
                    candidate = next(
                        (item for item in meals if (item.id or item.name) not in used_meals),
                        None,
                    )
                    if candidate is None:
                        candidate = next(iter(meals), None)
                    if candidate is None:
                        raise ValueError("高德餐饮候选为空，无法回填餐次")
                    unmatched_meal_adjusted = True
                key = candidate.id or candidate.name
                if key in used_meals:
                    replacement = next(
                        (
                            item for item in meals
                            if (item.id or item.name) not in used_meals
                        ),
                        None,
                    )
                    if replacement is not None:
                        candidate = replacement
                        key = candidate.id or candidate.name
                        meal_adjusted = True
                    elif len(unique_meal_candidates) < meal_slots:
                        # Provider candidates are insufficient for every meal to
                        # be unique. Keep a verified POI rather than failing the
                        # whole plan or inventing a restaurant.
                        meal_candidates_exhausted = True
                used_meals.add(key)
                meal.poi_id = candidate.id or f"{candidate.name}|{candidate.address}"
                meal.name = candidate.name
                meal.address = candidate.address
                meal.location = candidate.location
                meal.estimated_cost = 0
                meal.source = self._amap_source(candidate, fetched_at)

            if day.hotel:
                candidate = self._find_candidate(day.hotel.poi_id, day.hotel.name, hotels)
                if candidate is None:
                    raise ValueError(f"模型选择了候选列表外的酒店：{day.hotel.name}")
                day.hotel.poi_id = candidate.id or f"{candidate.name}|{candidate.address}"
                day.hotel.name = candidate.name
                day.hotel.address = candidate.address
                day.hotel.location = candidate.location
                day.hotel.type = candidate.type or day.hotel.type
                day.hotel.price_range = "价格待确认"
                day.hotel.rating = ""
                day.hotel.estimated_cost = 0
                day.hotel.source = self._amap_source(candidate, fetched_at)

        dates = {day.date for day in plan.days}
        normalized_weather: list[WeatherInfo] = []
        for item in weather:
            if item.date not in dates:
                continue
            copy = item.model_copy(deep=True)
            copy.source = SourceInfo(
                source_type="amap_weather",
                label="高德天气",
                fetched_at=fetched_at,
                data_level="live",
            )
            normalized_weather.append(copy)
        plan.weather_info = normalized_weather

        plan.sources = [
            SourceInfo(
                source_type="amap_poi",
                label="高德地图 POI",
                fetched_at=fetched_at,
                data_level="live",
            )
        ]
        if normalized_weather:
            plan.sources.append(
                SourceInfo(
                    source_type="amap_weather",
                    label="高德天气",
                    fetched_at=fetched_at,
                    data_level="live",
                )
            )
        plan.sources.extend(
            SourceInfo(
                source_type="rag_document",
                label=source.title,
                reference_id=source.document_id,
                source_url=source.source_url,
                fetched_at=source.updated_at,
                data_level="historical_reference" if source.rights_status == "unverified" else "stable",
                license=source.license,
                rights_status=source.rights_status,
                reference_notice=source.reference_notice,
            )
            for source in knowledge_sources
        )
        if not normalized_weather:
            plan.validation_issues.append("当前日期不在天气预报范围内，未展示推测天气。")
        if meal_adjusted:
            plan.validation_issues.append("模型重复选择的餐厅已自动替换为未使用的高德餐饮候选。")
        if unmatched_meal_adjusted:
            plan.validation_issues.append("模型给出的餐厅不在高德候选中，已替换为可验证的高德餐饮候选。")
        if meal_candidates_exhausted:
            plan.validation_issues.append("高德餐饮候选数量不足，部分餐次可能重复，请按营业情况调整。")
        plan.validation_issues.extend(
            [
                "高德 POI 不提供统一门票价格，门票费用暂未计入。",
                "酒店与餐饮实时价格需在预订或到店前确认。",
            ]
        )
        return plan

    @staticmethod
    def _recompute_budget(plan: TripPlan, request: TripRequest | None = None) -> Budget:
        attractions = sum(
            item.ticket_price for day in plan.days for item in day.attractions
        )
        hotels = sum(
            day.hotel.estimated_cost for day in plan.days if day.hotel is not None
        )
        meals = sum(item.estimated_cost for day in plan.days for item in day.meals)
        transportation = 0
        unknown_items = []
        if any(item.ticket_price <= 0 for day in plan.days for item in day.attractions):
            unknown_items.append("景点门票/预约费用")
        if any(day.hotel is not None and day.hotel.estimated_cost <= 0 for day in plan.days):
            unknown_items.append("酒店实时价格")
        if any(item.estimated_cost <= 0 for day in plan.days for item in day.meals):
            unknown_items.append("餐饮费用")
        if transportation <= 0:
            unknown_items.append("市内交通费用")
        total = attractions + hotels + meals + transportation
        complete = not unknown_items
        budget_limit = request.budget_limit if request else plan.requested_budget
        return Budget(
            total_attractions=attractions,
            total_hotels=hotels,
            total_meals=meals,
            total_transportation=transportation,
            total=total,
            is_complete=complete,
            unknown_items=unknown_items,
            user_budget_limit=budget_limit,
            within_budget=(total <= budget_limit) if complete and budget_limit is not None else None,
        )

    @staticmethod
    def _is_date_only_change(plan: TripPlan, request: TripRequest) -> bool:
        if len(plan.days) != request.travel_days or plan.city != request.city:
            return False
        first = plan.days[0] if plan.days else None
        grounded = all(
            item.poi_id and item.source
            for day in plan.days
            for item in [*day.attractions, *day.meals]
        ) and all(
            (day.date == plan.end_date and day.hotel is None)
            or (day.date != plan.end_date and day.hotel and day.hotel.poi_id and day.hotel.source)
            for day in plan.days
        )
        return bool(
            first
            and grounded
            and first.transportation == request.transportation
            and first.accommodation == request.accommodation
            and plan.adults == request.adults
            and plan.children == request.children
            and plan.requested_budget == request.budget_limit
            and not request.must_visit
            and not request.avoid_pois
            and not request.dietary_requirements
            and not request.accessibility_needs
            and not request.arrival_time
            and not request.departure_time
            and (plan.start_date != request.start_date or plan.end_date != request.end_date)
        )

    def _update_dates_only(
        self,
        existing: TripPlan,
        request: TripRequest,
        knowledge_sources: list[KnowledgeSource],
    ) -> TripPlan:
        """Preserve accepted POIs and only refresh dates plus live weather."""
        plan = existing.model_copy(deep=True)
        start = datetime.strptime(request.start_date, "%Y-%m-%d").date()
        plan.start_date = request.start_date
        plan.end_date = request.end_date
        plan.adults = request.adults
        plan.children = request.children
        plan.requested_budget = request.budget_limit
        for index, day in enumerate(plan.days):
            day.date = (start + timedelta(days=index)).isoformat()
            if day.date == request.end_date:
                day.hotel = None
                day.accommodation = "返程日退房，不再住宿"
        weather = self.weather_service.get_weather(request.city)
        fetched_at = datetime.now(timezone.utc).isoformat()
        dates = {day.date for day in plan.days}
        plan.weather_info = []
        for item in weather:
            if item.date in dates:
                copy = item.model_copy(deep=True)
                copy.source = SourceInfo(
                    source_type="amap_weather",
                    label="高德天气",
                    fetched_at=fetched_at,
                    data_level="live",
                )
                plan.weather_info.append(copy)
        plan.sources = [source for source in plan.sources if source.source_type != "amap_weather"]
        if plan.weather_info:
            plan.sources.append(
                SourceInfo(
                    source_type="amap_weather",
                    label="高德天气",
                    fetched_at=fetched_at,
                    data_level="live",
                )
            )
        for source in knowledge_sources:
            if not any(item.reference_id == source.document_id for item in plan.sources):
                plan.sources.append(
                    SourceInfo(
                        source_type="rag_document",
                        label=source.title,
                        reference_id=source.document_id,
                        source_url=source.source_url,
                        fetched_at=source.updated_at,
                        data_level=(
                            "historical_reference"
                            if source.rights_status == "unverified" else "stable"
                        ),
                    )
                )
        plan.validation_issues = [
            issue
            for issue in plan.validation_issues
            if "天气预报范围" not in issue
        ]
        if not plan.weather_info:
            plan.validation_issues.append("当前日期不在天气预报范围内，未展示推测天气。")
        plan.budget = self._recompute_budget(plan, request)
        self._validate_plan(plan, request)
        return plan

    def close(self) -> None:
        for tool in getattr(self, "amap_tools", []):
            tool.close()

# 全局多智能体系统实例
_multi_agent_planner = None


def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """获取多智能体旅行规划系统实例(单例模式)"""
    global _multi_agent_planner

    if _multi_agent_planner is None:
        _multi_agent_planner = MultiAgentTripPlanner()

    return _multi_agent_planner

