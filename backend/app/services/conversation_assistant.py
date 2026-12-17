"""Intent-aware conversational layer built on the existing reliable planner."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Callable

from ..agents.trip_planner_agent import GuideRetrievalResult, get_trip_planner_agent
from ..models.schemas import TripPlan, TripRequest, TravelRecommendationRequest, TravelRecommendationResponse, UserLocation
from ..models.schemas import KnowledgeSource
from .conversation_service import ConversationService
from .date_resolver import DateResolutionError, china_today, resolve_conversation_dates
from .llm_service import get_llm
from .memory_service import MemoryService
from .rag_service import RetrievalIntent, RAGService, get_rag_service, planning_knowledge_query
from .travel_recommendation_service import get_travel_recommendation_service


INTENT_PROMPT = """你是中文旅行管家。根据对话上下文和用户最新输入，只返回 JSON 对象：
{
  "intent":"plan|update_plan|travel_recommendation|question|clarify",
  "request":{"city":"", "start_date":"YYYY-MM-DD", "end_date":"YYYY-MM-DD", "travel_days":0, "transportation":"", "accommodation":"", "preferences":[], "free_text_input":""},
  "travel_request":{"origin":{"text":"","city":""},"destination":"","departure_date":"YYYY-MM-DD","return_date":"YYYY-MM-DD或空","adults":1,"children":0,"preferences":{"intercity_modes":["flight","train"],"budget":null,"departure_time":"","return_time":"","direct_only":false,"cabin_or_seat":"","hotel_stars":[],"accommodation":"","interests":[]}},
  "reply":"给用户的简洁中文回复"
}
规则：
1. 用户要求首份行程或修改已有行程时 intent 为 plan/update_plan，并尽可能提取 request；未提及字段保持为空或沿用当前计划。
2. 只有目的地、起止日期、交通、住宿齐全时才可建议生成计划。日期必须是 YYYY-MM-DD。
3. 用户询问如何从出发地前往目的地、比较机票/火车/酒店/门票，或修改已有出行推荐时，使用 travel_recommendation。
4. “只看高铁”映射 intercity_modes=["train"]，“只看飞机”映射为 ["flight"]；省略字段保持空，不猜测地址和价格。
5. 一般问答使用 question，不能把没有实时数据的内容说成已查询。
6. 需要补充关键信息时使用 clarify，并说明下一项需要什么。
7. 只提供搜索推荐和官方跳转，不提供站内预订、支付或代表用户下单服务。
8. 如果上下文包含“当前正在补充的出行查询条件”，用户是在回答缺失条件；继续使用 travel_recommendation，不要改为普通 clarify。
9. “都不限”表示 departure_time 和 return_time 都为“不限”；“上午去、晚上回”等表达分别写入两个时间字段。"""

ANSWER_PROMPT = """你是中文旅行管家。基于提供的对话摘要、当前计划和最近消息回答用户。简洁、实用、诚实；不能将未查询的实时信息当事实，不可代用户预订或支付。若需要修改计划，提示用户明确要修改的条件。"""


@dataclass
class ConversationAction:
    reply: str
    plan: TripPlan | None = None
    change_summary: str = ""
    intent: str = "question"
    sources: list[KnowledgeSource] | None = None
    travel_recommendations: TravelRecommendationResponse | None = None


class ConversationAssistant:
    def __init__(self, store: ConversationService, rag: RAGService | None = None) -> None:
        self.store = store
        self.llm = get_llm()
        self.rag = rag or get_rag_service()
        self.memory = MemoryService(store)

    @staticmethod
    def _request_from_plan(plan: TripPlan | None) -> dict[str, Any]:
        if plan is None:
            return {"city": "", "start_date": "", "end_date": "", "travel_days": 0, "transportation": "", "accommodation": "", "preferences": [], "free_text_input": ""}
        first = plan.days[0] if plan.days else None
        return {
            "city": plan.city, "start_date": plan.start_date, "end_date": plan.end_date,
            "travel_days": len(plan.days), "transportation": first.transportation if first else "公共交通",
            "accommodation": first.accommodation if first else "经济型酒店", "preferences": [], "free_text_input": "",
        }

    @staticmethod
    def _merge_request(base: dict[str, Any], incoming: Any) -> dict[str, Any]:
        incoming = incoming if isinstance(incoming, dict) else {}
        merged = dict(base)
        for key in merged:
            value = incoming.get(key)
            if value not in (None, "", [], 0):
                merged[key] = value
        if merged.get("start_date") and merged.get("end_date"):
            try:
                start = datetime.strptime(merged["start_date"], "%Y-%m-%d").date()
                end = datetime.strptime(merged["end_date"], "%Y-%m-%d").date()
                merged["travel_days"] = (end - start).days + 1
            except ValueError:
                pass
        return merged

    @staticmethod
    def _missing(request: dict[str, Any]) -> list[str]:
        labels = {"city": "目的地", "start_date": "出发日期", "end_date": "结束日期", "transportation": "出行方式", "accommodation": "住宿偏好"}
        return [label for key, label in labels.items() if not request.get(key)]

    def _classify(self, context: list[dict[str, str]], current_plan: TripPlan | None, plan_version: int = 0) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": INTENT_PROMPT},
            {"role": "system", "content": f"当前中国标准日期是 {china_today().isoformat()}。未写年份的月日先原样提取，系统会确定最终年份。"},
        ]
        if current_plan:
            first = current_plan.days[0] if current_plan.days else None
            compact = {
                "version": plan_version, "city": current_plan.city,
                "start_date": current_plan.start_date, "end_date": current_plan.end_date,
                "transportation": first.transportation if first else "",
                "accommodation": first.accommodation if first else "",
            }
            import json
            messages.append({"role": "system", "content": "当前计划摘要：" + json.dumps(compact, ensure_ascii=False)})
        messages.extend(context)
        result = self.llm.complete_json(messages)
        if result.get("intent") not in {"plan", "update_plan", "travel_recommendation", "question", "clarify"}:
            raise RuntimeError("LLM 返回了未知对话意图。")
        return result

    @staticmethod
    def _latest_travel_request(detail: Any) -> dict[str, Any]:
        for message in reversed(detail.messages):
            if not message.metadata:
                continue
            pending = message.metadata.get("pending_travel_request")
            if isinstance(pending, dict):
                return pending
            value = message.metadata.get("travel_recommendations")
            if isinstance(value, dict) and isinstance(value.get("criteria"), dict):
                return value["criteria"]
        base: dict[str, Any] = {
            "origin": {"text": "", "city": ""}, "destination": "", "departure_date": "",
            "return_date": None, "adults": 1, "children": 0,
            "preferences": {"intercity_modes": ["flight", "train"], "hotel_stars": [], "interests": []},
        }
        if detail.current_plan:
            base.update({"destination": detail.current_plan.city, "departure_date": detail.current_plan.start_date, "return_date": detail.current_plan.end_date})
        return base

    @staticmethod
    def _pending_travel_request(detail: Any) -> dict[str, Any] | None:
        for message in reversed(detail.messages):
            if not message.metadata:
                continue
            if isinstance(message.metadata.get("travel_recommendations"), dict):
                return None
            pending = message.metadata.get("pending_travel_request")
            if isinstance(pending, dict):
                return pending
        return None

    @staticmethod
    def _normalize_time_preference(value: Any) -> str | None:
        text = str(value or "").strip()
        if not text:
            return None
        compact = text.replace(" ", "")
        aliases = {
            "上午": "06:00-12:00", "早上": "06:00-12:00", "早晨": "06:00-12:00",
            "中午": "11:00-14:00", "下午": "12:00-18:00",
            "晚上": "18:00-24:00", "夜间": "18:00-24:00", "晚间": "18:00-24:00",
            "不限": "不限", "都可以": "不限", "全天": "不限", "任意": "不限",
        }
        return aliases.get(compact, text)

    @staticmethod
    def _travel_context(detail: Any) -> str:
        for message in reversed(detail.messages):
            value = message.metadata.get("travel_recommendations") if message.metadata else None
            if not isinstance(value, dict):
                continue
            try:
                response = TravelRecommendationResponse.model_validate(value)
            except Exception:
                return ""
            snapshot = {
                "criteria": response.criteria.model_dump(mode="json"), "fetched_at": response.fetched_at,
                "cards": [{
                    "strategy": card.strategy, "intercity": card.intercity.model_dump(mode="json"),
                    "return_intercity": card.return_intercity.model_dump(mode="json") if card.return_intercity else None,
                    "hotel": card.hotel.model_dump(mode="json") if card.hotel else None,
                    "hotel_nights": card.hotel_nights,
                    "known_total_price": card.known_total_price,
                    "outbound_total_duration_minutes": card.outbound_total_duration_minutes,
                    "return_total_duration_minutes": card.return_total_duration_minutes,
                    "warnings": card.warnings,
                } for card in response.cards],
            }
            import json
            return json.dumps(snapshot, ensure_ascii=False)
        return ""

    @staticmethod
    def _merge_travel_request(base: dict[str, Any], incoming: Any, location: UserLocation | None) -> dict[str, Any]:
        incoming = incoming if isinstance(incoming, dict) else {}
        merged = dict(base)
        for key in ("destination", "departure_date", "return_date", "adults", "children"):
            if incoming.get(key) not in (None, "", [], {}):
                merged[key] = incoming[key]
        origin = dict(base.get("origin") or {})
        if isinstance(incoming.get("origin"), dict):
            origin.update({key: value for key, value in incoming["origin"].items() if value not in (None, "")})
        if location:
            origin.update(location.model_dump(exclude_none=True))
        merged["origin"] = origin
        preferences = dict(base.get("preferences") or {})
        if isinstance(incoming.get("preferences"), dict):
            preferences.update({key: value for key, value in incoming["preferences"].items() if value not in (None, "", [])})
        for key in ("departure_time", "return_time"):
            normalized = ConversationAssistant._normalize_time_preference(preferences.get(key))
            if normalized:
                preferences[key] = normalized
        merged["preferences"] = preferences
        return merged

    def handle(self, conversation_id: str, content: str, device_id: str, location: UserLocation | None = None,
               progress: Callable[[str, str, str], None] | None = None) -> ConversationAction:
        report = progress or (lambda _stage, _message, _state="running": None)
        user_message = self.store.add_message(conversation_id, "user", content)
        self.memory.extract(device_id, content, user_message.id)
        detail, context = self.store.context(conversation_id, include_plan=False)
        pending_request = self._pending_travel_request(detail)
        if pending_request:
            import json
            context.insert(0, {"role": "system", "content": "当前正在补充的出行查询条件：" + json.dumps(pending_request, ensure_ascii=False)})
        travel_context = self._travel_context(detail)
        if travel_context:
            context.insert(0, {"role": "system", "content": "最近一次实时出行推荐快照（普通追问可直接引用；只有条件变化才重新查询）：" + travel_context})
        memory_context = self.memory.context(device_id)
        if memory_context:
            context.insert(0, {"role": "system", "content": "设备级长期偏好（仅在不与最新用户输入冲突时使用）：" + memory_context})
        try:
            decision = self._classify(context, detail.current_plan, detail.current_plan_version)
            report("understanding", "旅行需求已确认", "completed")
        except Exception as exc:
            raise RuntimeError(f"暂时无法理解这条旅行需求：{exc}") from exc

        intent = decision["intent"]
        resolved_dates: dict[str, str] = {}
        if intent in {"plan", "update_plan", "travel_recommendation"}:
            try:
                resolved_dates = resolve_conversation_dates(content)
            except DateResolutionError as exc:
                reply = str(exc)
                self.store.add_message(conversation_id, "assistant", reply)
                return ConversationAction(reply=reply, intent="clarify")
        if intent == "travel_recommendation":
            request_data = self._merge_travel_request(self._latest_travel_request(detail), decision.get("travel_request"), location)
            if "return_date" in resolved_dates and "departure_date" not in resolved_dates and request_data.get("departure_date"):
                try:
                    resolved_dates = resolve_conversation_dates(
                        content, departure_anchor=datetime.strptime(request_data["departure_date"], "%Y-%m-%d").date()
                    )
                except (DateResolutionError, ValueError) as exc:
                    reply = str(exc)
                    self.store.add_message(conversation_id, "assistant", reply)
                    return ConversationAction(reply=reply, intent="clarify")
            if resolved_dates.get("departure_date"):
                request_data["departure_date"] = resolved_dates["departure_date"]
            if resolved_dates.get("return_date"):
                request_data["return_date"] = resolved_dates["return_date"]
            missing: list[str] = []
            origin = request_data.get("origin") or {}
            if not (origin.get("city") or origin.get("text")):
                missing.append("出发城市")
            if not request_data.get("destination"):
                missing.append("目的地")
            if not request_data.get("departure_date"):
                missing.append("出发日期")
            preferences = request_data.setdefault("preferences", {})
            if not preferences.get("departure_time"):
                missing.append("去程时间偏好（可填不限）")
            if request_data.get("return_date") and not preferences.get("return_time"):
                missing.append("返程时间偏好（可填不限）")
            if missing:
                if all("时间偏好" in item for item in missing):
                    understood = request_data["departure_date"]
                    if request_data.get("return_date"):
                        understood += f" 去、{request_data['return_date']} 回"
                        reply = f"已按 {understood} 理解。希望去程和返程分别什么时段？可回答上午、下午、晚上、具体区间或不限。"
                    else:
                        reply = f"已按 {understood} 出发理解。希望去程什么时段？可回答上午、下午、晚上、具体区间或不限。"
                else:
                    reply = f"要查询真实交通与商品，还需要：{'、'.join(missing)}。详细出发地址可稍后补充，用于计算第一程接驳。"
                self.store.add_message(
                    conversation_id, "assistant", reply,
                    metadata={"pending_travel_request": request_data},
                )
                return ConversationAction(reply=reply, intent="clarify")
            try:
                travel_request = TravelRecommendationRequest.model_validate(request_data)
            except Exception as exc:
                reply = f"出行信息格式还不正确：{exc}。请修正后再试。"
                self.store.add_message(conversation_id, "assistant", reply)
                return ConversationAction(reply=reply, intent="clarify")
            recommendations = get_travel_recommendation_service().recommend(travel_request, progress=report)
            reply = "已整理省钱、均衡和省时三种门到门方案。价格与余量可能变化，请通过卡片中的飞猪链接确认后再预订。"
            self.store.add_message(conversation_id, "assistant", reply, metadata={"travel_recommendations": recommendations.model_dump(mode="json")})
            self.store.update_title(conversation_id, f"{travel_request.origin.city or travel_request.origin.text} → {travel_request.destination} · {travel_request.departure_date}")
            return ConversationAction(reply=reply, intent=intent, travel_recommendations=recommendations)

        if intent in {"plan", "update_plan"}:
            request_data = self._merge_request(self._request_from_plan(detail.current_plan), decision.get("request"))
            if "return_date" in resolved_dates and "departure_date" not in resolved_dates and request_data.get("start_date"):
                try:
                    resolved_dates = resolve_conversation_dates(
                        content, departure_anchor=datetime.strptime(request_data["start_date"], "%Y-%m-%d").date()
                    )
                except (DateResolutionError, ValueError) as exc:
                    reply = str(exc)
                    self.store.add_message(conversation_id, "assistant", reply)
                    return ConversationAction(reply=reply, intent="clarify")
            if resolved_dates.get("departure_date"):
                request_data["start_date"] = resolved_dates["departure_date"]
            if resolved_dates.get("return_date"):
                request_data["end_date"] = resolved_dates["return_date"]
            if request_data.get("start_date") and request_data.get("end_date"):
                try:
                    start = datetime.strptime(request_data["start_date"], "%Y-%m-%d").date()
                    end = datetime.strptime(request_data["end_date"], "%Y-%m-%d").date()
                    request_data["travel_days"] = (end - start).days + 1
                except ValueError:
                    pass
            if request_data.get("travel_days") == 1:
                request_data["accommodation"] = "无需住宿"
            missing = self._missing(request_data)
            if missing:
                reply = decision.get("reply") or f"为了生成可靠的计划，还需要：{'、'.join(missing)}。"
                self.store.add_message(conversation_id, "assistant", reply)
                return ConversationAction(reply=reply, intent="clarify")
            try:
                request = TripRequest.model_validate(request_data)
            except Exception as exc:
                reply = f"行程信息还不完整或日期不正确：{exc}。请补充或修正后再试。"
                self.store.add_message(conversation_id, "assistant", reply)
                return ConversationAction(reply=reply, intent="clarify")
            # Planning retrieves stable, citable knowledge separately from live
            # POI/weather/hotel data. RAG failure must not make planning unavailable.
            rag_query = planning_knowledge_query(
                request.city,
                request.preferences,
                request.free_text_input or "",
            )
            sources: list[KnowledgeSource] = []
            def load_knowledge() -> list[KnowledgeSource]:
                embedder = getattr(self.rag, "embedder", None)
                if embedder is not None and getattr(embedder, "_model", None) is None:
                    report("knowledge", "首次加载知识检索模型，后续请求会更快", "running")
                found = self.rag.search(
                    rag_query, conversation_id, request.city, RetrievalIntent.PLANNING
                )
                sources.extend(found)
                return found

            def load_guides(items: list[Any]) -> GuideRetrievalResult:
                found_by_poi: dict[str, list[KnowledgeSource]] = {}
                failed = 0
                no_match = 0
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = {
                        pool.submit(
                            self.rag.search,
                            f"{request.city} {item.name} 景点攻略 预约 开放时间 游览注意事项",
                            conversation_id, request.city, RetrievalIntent.RULES,
                        ): item
                        for item in items
                    }
                    for future in as_completed(futures):
                        item = futures[future]
                        try:
                            found = future.result()[:3]
                        except Exception:
                            found = []
                            failed += 1
                            found_by_poi[item.id] = found
                            continue
                        if not found:
                            no_match += 1
                        found_by_poi[item.id] = found
                        for source in found:
                            if not any(existing.document_id == source.document_id for existing in sources):
                                sources.append(source)
                return GuideRetrievalResult(
                    found_by_poi, failed_count=failed, no_match_count=no_match,
                )
            plan = get_trip_planner_agent().plan_trip(
                request,
                existing_plan=detail.current_plan if intent == "update_plan" else None,
                knowledge_loader=load_knowledge,
                guide_knowledge_loader=load_guides,
                progress=report,
            )
            changes = self._change_summary(detail.current_plan, request)
            report("saving", "正在保存计划版本", "running")
            version = self.store.save_plan(conversation_id, plan, changes)
            reply = ("已为你生成第一版行程。" if version == 1 else f"已更新行程：{changes}。") + " 你可以继续追问，或直接说想调整什么。"
            self.store.add_message(conversation_id, "assistant", reply, metadata={"change_summary": changes}, plan_version=version)
            report("saving", "计划已保存", "completed")
            return ConversationAction(
                reply=reply,
                plan=plan,
                change_summary=changes,
                intent=intent,
                sources=sources,
            )

        if intent == "clarify":
            reply = decision.get("reply") or "请告诉我目的地、出发和结束日期、交通方式及住宿偏好。"
        else:
            if detail.current_plan:
                context.insert(0, {"role": "system", "content": "当前旅行计划（JSON）：" + detail.current_plan.model_dump_json()})
            report("knowledge", "正在检索可引用的旅行知识", "running")
            try:
                sources = self.rag.search(content, conversation_id, detail.current_plan.city if detail.current_plan else None)
            except Exception:
                sources = []  # Knowledge retrieval must not make ordinary chat unavailable.
                report("knowledge", "知识库暂不可用，继续基于当前计划回答", "degraded")
            else:
                report("knowledge", "旅行知识检索完成", "completed")
            if sources:
                context.append({"role": "system", "content": "可引用的旅行知识资料：\n" + "\n".join(
                    f"[{index + 1}] {source.title}（{source.reference_notice or '已验证稳定资料'}）：{source.excerpt}"
                    for index, source in enumerate(sources)
                ) + "\n许可未确认的资料只能作为历史参考，不得表述为官方或实时事实。"})
            try:
                report("composing", "正在整理回答", "running")
                reply = self.llm.complete([{"role": "system", "content": ANSWER_PROMPT}, *context])
                report("composing", "回答整理完成", "completed")
            except Exception as exc:
                raise RuntimeError(f"暂时无法回答：{exc}") from exc
        self.store.add_message(conversation_id, "assistant", reply)
        return ConversationAction(reply=reply, intent=intent, sources=sources if intent != "clarify" else [])

    @staticmethod
    def _change_summary(old_plan: TripPlan | None, request: TripRequest) -> str:
        if old_plan is None:
            return ""
        changes: list[str] = []
        old_transport = old_plan.days[0].transportation if old_plan.days else ""
        old_accommodation = old_plan.days[0].accommodation if old_plan.days else ""
        values = [("目的地", old_plan.city, request.city), ("日期", f"{old_plan.start_date} 至 {old_plan.end_date}", f"{request.start_date} 至 {request.end_date}"), ("交通", old_transport, request.transportation), ("住宿", old_accommodation, request.accommodation)]
        for label, before, after in values:
            if before != after:
                changes.append(f"{label}从“{before}”改为“{after}”")
        return "；".join(changes) or "按最新偏好重新编排"
