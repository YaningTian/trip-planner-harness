"""旅行规划API路由"""

import asyncio
import json
import secrets
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from ...models.schemas import (
    TripRequest,
    TripPlanResponse,
    ErrorResponse,
    SourceInfo,
)
from ...agents.trip_planner_agent import GuideRetrievalResult, get_trip_planner_agent
from ...models.schemas import ConversationCreateResponse, ConversationDetail, ConversationMessageRequest, ConversationSummary, KnowledgeDocument, KnowledgeDocumentCreate, MemoryItem
from ...services.conversation_assistant import ConversationAssistant
from ...services.conversation_service import ConversationNotFoundError, get_conversation_service
from ...services.guide_enrichment_service import GuideEnrichmentError, GuideEnrichmentService
from ...services.rag_service import RetrievalIntent, get_rag_service, planning_knowledge_query
from ...services.travel_recommendation_service import TravelRecommendationError
from ...services.llm_service import get_llm
from ...services.amap_service import get_amap_service
from ...config import get_settings

router = APIRouter(prefix="/trip", tags=["旅行规划"])


def _generate_grounded_plan(request: TripRequest, progress=None):
    """Use global stable knowledge for the stateless planning endpoints."""
    def load_knowledge():
        rag = get_rag_service()
        embedder = getattr(rag, "embedder", None)
        if progress and embedder is not None and getattr(embedder, "_model", None) is None:
            progress("knowledge", "首次加载知识检索模型，后续请求会更快", "running")
        return rag.search(
            planning_knowledge_query(
                request.city, request.preferences, request.free_text_input or ""
            ),
            "__stateless_plan__",
            request.city,
            RetrievalIntent.PLANNING,
        )

    def load_guides(items):
        rag = get_rag_service()
        found = {}
        failed = 0
        no_match = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(
                    rag.search,
                    f"{request.city} {item.name} 景点攻略 预约 开放时间 游览注意事项",
                    "__stateless_plan__", request.city, RetrievalIntent.RULES,
                ): item
                for item in items
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    found[item.id] = future.result()[:3]
                except Exception:
                    found[item.id] = []
                    failed += 1
                    continue
                if not found[item.id]:
                    no_match += 1
        return GuideRetrievalResult(found, failed_count=failed, no_match_count=no_match)

    return get_trip_planner_agent().plan_trip(
        request, knowledge_loader=load_knowledge,
        guide_knowledge_loader=load_guides, progress=progress,
    )


@router.post(
    "/plan",
    response_model=TripPlanResponse,
    summary="生成旅行计划",
    description="根据用户输入的旅行需求,生成详细的旅行计划"
)
async def plan_trip(request: TripRequest):
    """
    生成旅行计划

    Args:
        request: 旅行请求参数

    Returns:
        旅行计划响应
    """
    try:
        print(f"\n{'='*60}")
        print(f"📥 收到旅行规划请求:")
        print(f"   城市: {request.city}")
        print(f"   日期: {request.start_date} - {request.end_date}")
        print(f"   天数: {request.travel_days}")
        print(f"{'='*60}\n")

        # 获取Agent实例
        print("🔄 获取多智能体系统实例...")
        # 生成旅行计划
        print("🚀 开始生成旅行计划...")
        trip_plan = await run_in_threadpool(_generate_grounded_plan, request)

        print("✅ 旅行计划生成成功,准备返回响应\n")

        return TripPlanResponse(
            success=True,
            message="旅行计划生成成功",
            data=trip_plan
        )

    except Exception as e:
        print(f"❌ 生成旅行计划失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"生成旅行计划失败: {str(e)}"
        )


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _conversation_or_404(conversation_id: str, device_id: str | None = None) -> ConversationDetail:
    try:
        if device_id is not None:
            get_conversation_service().authorize(conversation_id, _device_id(device_id))
        return get_conversation_service().get(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="会话不存在或已删除") from exc


@router.post("/conversations", response_model=ConversationCreateResponse, status_code=status.HTTP_201_CREATED, summary="创建匿名旅行会话（兼容接口）", deprecated=True)
async def create_conversation(x_device_id: str | None = Header(default=None)):
    store = get_conversation_service()
    return ConversationCreateResponse(
        conversation=await run_in_threadpool(store.create, _device_id(x_device_id))
    )


@router.get("/conversations", response_model=list[ConversationSummary], summary="列出最近匿名会话（兼容接口）", deprecated=True)
async def list_conversations(x_device_id: str | None = Header(default=None)):
    return await run_in_threadpool(get_conversation_service().list, _device_id(x_device_id))


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail, summary="读取匿名会话（兼容接口）", deprecated=True)
async def get_conversation(conversation_id: str, x_device_id: str | None = Header(default=None)):
    return await run_in_threadpool(_conversation_or_404, conversation_id, x_device_id)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除匿名会话（兼容接口）", deprecated=True)
async def delete_conversation(conversation_id: str, x_device_id: str | None = Header(default=None)):
    await run_in_threadpool(_conversation_or_404, conversation_id, x_device_id)
    try:
        await run_in_threadpool(get_rag_service().delete_conversation_documents, conversation_id)
        await run_in_threadpool(get_conversation_service().delete, conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="会话不存在或已删除") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/conversations/{conversation_id}/messages/stream", summary="流式处理旅行对话（兼容接口）", deprecated=True)
async def stream_conversation_message(conversation_id: str, request: ConversationMessageRequest, x_device_id: str = Header(..., min_length=8)):
    """Stream only user-facing phase, reply and optional validated plan events."""
    _conversation_or_404(conversation_id, x_device_id)

    async def events():
        started = time.monotonic()
        last_stage = "understanding"
        try:
            yield _sse("status", {"stage": "understanding", "message": "正在理解你的旅行需求", "state": "running", "elapsed_ms": 0})
            loop = asyncio.get_running_loop()
            progress_queue: asyncio.Queue[tuple[str, str, str, int]] = asyncio.Queue()
            def report(stage: str, message: str, state: str = "running") -> None:
                loop.call_soon_threadsafe(progress_queue.put_nowait, (stage, message, state, _elapsed_ms(started)))
            action_task = asyncio.create_task(run_in_threadpool(ConversationAssistant(get_conversation_service()).handle, conversation_id, request.content, x_device_id, request.location, report))
            while not action_task.done():
                queue_task = asyncio.create_task(progress_queue.get())
                finished, _pending = await asyncio.wait(
                    {action_task, queue_task}, timeout=10, return_when=asyncio.FIRST_COMPLETED
                )
                if queue_task in finished:
                    stage, message, state, elapsed = queue_task.result()
                    last_stage = stage
                    yield _sse("status", {"stage": stage, "message": message, "state": state, "elapsed_ms": elapsed})
                else:
                    queue_task.cancel()
                    await asyncio.gather(queue_task, return_exceptions=True)
                if not finished:
                    yield f": heartbeat {_elapsed_ms(started)}\n\n"
            while not progress_queue.empty():
                stage, message, state, elapsed = progress_queue.get_nowait()
                last_stage = stage
                yield _sse("status", {"stage": stage, "message": message, "state": state, "elapsed_ms": elapsed})
            action = await action_task
            if action.intent == "clarify":
                yield _sse("status", {
                    "stage": "understanding",
                    "message": "还需要补充旅行要求，等待你的回复",
                    "state": "completed",
                    "elapsed_ms": _elapsed_ms(started),
                })
            if action.plan is not None:
                yield _sse("plan", {"data": action.plan.model_dump(mode="json"), "change_summary": action.change_summary})
            if action.travel_recommendations is not None:
                yield _sse("travel_recommendations", action.travel_recommendations.model_dump(mode="json"))
            yield _sse("message", {"content": action.reply, "intent": action.intent})
            if action.sources:
                yield _sse("sources", {"items": [item.model_dump() for item in action.sources]})
            outcome = (
                "plan_ready" if action.plan is not None else
                "recommendations_ready" if action.travel_recommendations is not None else
                "awaiting_input" if action.intent == "clarify" else
                "answer_ready"
            )
            yield _sse("done", {"success": True, "outcome": outcome, "total_elapsed_ms": _elapsed_ms(started)})
        except TravelRecommendationError as exc:
            yield _sse("status", {"stage": last_stage, "message": "当前阶段未完成", "state": "failed", "elapsed_ms": _elapsed_ms(started)})
            yield _sse("error", {"success": False, "message": str(exc), "error_code": exc.code})
        except Exception:
            yield _sse("status", {"stage": last_stage, "message": "当前阶段未完成", "state": "failed", "elapsed_ms": _elapsed_ms(started)})
            yield _sse("error", {"success": False, "message": "本次对话暂未完成，请检查服务配置后重试。", "error_code": "CONVERSATION_FAILED"})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(get_conversation_service().maybe_summarize, conversation_id, get_llm()),
    )


@router.post("/conversations/{conversation_id}/plan/guides/stream", summary="补全历史计划的逐景点攻略")
async def enrich_conversation_plan_guides(conversation_id: str,
                                          x_device_id: str | None = Header(default=None)):
    detail = _conversation_or_404(conversation_id, x_device_id)
    if detail.current_plan is None:
        raise HTTPException(
            status_code=409,
            detail={"message": "当前会话还没有可补全的旅行计划。", "error_code": "NO_CURRENT_PLAN"},
        )

    async def events():
        started = time.monotonic()
        last_stage = "guides"
        try:
            yield _sse("status", {
                "stage": "guides", "message": "正在检查知识库与历史计划",
                "state": "running", "elapsed_ms": 0,
            })
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, str, str, int]] = asyncio.Queue()

            def report(stage: str, message: str, state: str = "running") -> None:
                loop.call_soon_threadsafe(
                    queue.put_nowait, (stage, message, state, _elapsed_ms(started))
                )

            service = GuideEnrichmentService(get_conversation_service())
            task = asyncio.create_task(
                run_in_threadpool(service.enrich, conversation_id, report)
            )
            while not task.done():
                queue_task = asyncio.create_task(queue.get())
                finished, _pending = await asyncio.wait(
                    {task, queue_task}, timeout=10, return_when=asyncio.FIRST_COMPLETED
                )
                if queue_task in finished:
                    stage, message, state, elapsed = queue_task.result()
                    last_stage = stage
                    yield _sse("status", {
                        "stage": stage, "message": message,
                        "state": state, "elapsed_ms": elapsed,
                    })
                else:
                    queue_task.cancel()
                    await asyncio.gather(queue_task, return_exceptions=True)
                if not finished:
                    yield f": heartbeat {_elapsed_ms(started)}\n\n"
            while not queue.empty():
                stage, message, state, elapsed = queue.get_nowait()
                last_stage = stage
                yield _sse("status", {
                    "stage": stage, "message": message,
                    "state": state, "elapsed_ms": elapsed,
                })
            result = await task
            message = (
                f"已补全攻略，{result.matched_count}/{result.target_count} 个景点使用了可追溯资料。"
                if result.saved else "当前计划的逐景点攻略已经补全，无需重复生成。"
            )
            yield _sse("plan", {
                "data": result.plan.model_dump(mode="json"),
                "change_summary": "补全逐景点攻略" if result.saved else "",
                "version": result.version,
            })
            if result.sources:
                yield _sse("sources", {"items": [item.model_dump(mode="json") for item in result.sources]})
            yield _sse("message", {"content": message, "intent": "enrich_guides"})
            yield _sse("done", {
                "success": True, "outcome": "plan_ready",
                "total_elapsed_ms": _elapsed_ms(started),
            })
        except GuideEnrichmentError as exc:
            yield _sse("status", {
                "stage": last_stage, "message": "攻略补全未完成",
                "state": "failed", "elapsed_ms": _elapsed_ms(started),
            })
            yield _sse("error", {
                "success": False, "message": str(exc), "error_code": exc.code,
            })
        except Exception:
            yield _sse("status", {
                "stage": last_stage, "message": "攻略补全未完成",
                "state": "failed", "elapsed_ms": _elapsed_ms(started),
            })
            yield _sse("error", {
                "success": False, "message": "攻略补全失败，请稍后重试。",
                "error_code": "GUIDE_ENRICHMENT_FAILED",
            })

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/conversations/{conversation_id}/plan/weather", summary="刷新当前计划的高德天气")
async def refresh_conversation_plan_weather(conversation_id: str,
                                            x_device_id: str | None = Header(default=None)):
    detail = _conversation_or_404(conversation_id, x_device_id)
    if detail.current_plan is None:
        raise HTTPException(
            status_code=409,
            detail={"message": "当前会话还没有可刷新天气的旅行计划。", "error_code": "NO_CURRENT_PLAN"},
        )
    plan = detail.current_plan.model_copy(deep=True)
    weather = await run_in_threadpool(get_amap_service().get_weather, plan.city)
    wanted_dates = {day.date for day in plan.days}
    fetched_at = datetime.now(timezone.utc).isoformat()
    matched = []
    for item in weather:
        if item.date in wanted_dates:
            copy = item.model_copy(deep=True)
            copy.source = SourceInfo(
                source_type="amap_weather", label="高德天气",
                fetched_at=fetched_at, data_level="live",
            )
            matched.append(copy)
    if not matched:
        available = "、".join(item.date for item in weather) or "暂无"
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"高德近期预报尚未覆盖该行程（当前可用日期：{available}）。请临近出发时再刷新。",
                "error_code": "WEATHER_OUT_OF_RANGE",
            },
        )
    plan.weather_info = matched
    plan.sources = [item for item in plan.sources if item.source_type != "amap_weather"]
    plan.sources.append(SourceInfo(
        source_type="amap_weather", label="高德天气",
        fetched_at=fetched_at, data_level="live",
    ))
    plan.validation_issues = [
        issue for issue in plan.validation_issues if "天气预报范围" not in issue
    ]
    if len(matched) != len(wanted_dates):
        plan.validation_issues.append("高德近期预报仅覆盖部分旅行日期，请稍后再次刷新。")
    version = get_conversation_service().save_plan(conversation_id, plan, "刷新高德天气预报")
    return {
        "plan": plan.model_dump(mode="json"), "version": version,
        "message": f"已更新 {len(matched)}/{len(wanted_dates)} 天的高德天气预报。",
    }


def _device_id(value: str | None) -> str:
    if not value or len(value) < 8:
        raise HTTPException(status_code=400, detail="缺少匿名设备标识。")
    return value


def _require_admin(token: str | None) -> None:
    configured = get_settings().rag_admin_token
    if not configured or not token or not secrets.compare_digest(configured, token):
        raise HTTPException(status_code=403, detail="需要有效的知识库管理员令牌。")


@router.get("/memories", response_model=list[MemoryItem], summary="读取设备级偏好记忆")
async def list_memories(x_device_id: str | None = Header(default=None)):
    return await run_in_threadpool(get_conversation_service().memories, _device_id(x_device_id))


@router.delete("/memories", status_code=status.HTTP_204_NO_CONTENT, summary="清空设备级偏好记忆")
async def clear_memories(x_device_id: str | None = Header(default=None)):
    await run_in_threadpool(get_conversation_service().delete_memory, _device_id(x_device_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除单条偏好记忆")
async def delete_memory(memory_id: str, x_device_id: str | None = Header(default=None)):
    await run_in_threadpool(get_conversation_service().delete_memory, _device_id(x_device_id), memory_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/knowledge/documents", response_model=KnowledgeDocument, summary="导入全局授权知识")
async def import_global_knowledge(request: KnowledgeDocumentCreate, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    return await run_in_threadpool(
        get_rag_service().import_document,
        title=request.title, content=request.content, scope="global", license=request.license,
        city=request.city, source_url=request.source_url, source_urls=request.source_urls,
        expiry_at=request.expiry_at, source_dataset=request.source_dataset or "manual",
        record_type=request.record_type or "guide", rights_status=request.rights_status,
        published_at=request.published_at, verified_at=request.verified_at,
        dataset_revision=request.dataset_revision,
    )


@router.get("/knowledge/documents", response_model=list[KnowledgeDocument], summary="列出全局知识资料")
async def list_global_knowledge(x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    return await run_in_threadpool(get_rag_service().list_documents, scope="global")


@router.delete("/knowledge/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除全局知识资料")
async def delete_global_knowledge(document_id: str, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    await run_in_threadpool(get_rag_service().delete_document, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/conversations/{conversation_id}/attachments", response_model=KnowledgeDocument, summary="上传会话私有资料")
async def upload_attachment(conversation_id: str, file: UploadFile = File(...),
                            x_device_id: str | None = Header(default=None)):
    _conversation_or_404(conversation_id, x_device_id)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".md", ".markdown", ".pdf"}:
        raise HTTPException(status_code=415, detail="仅支持 Markdown 或 PDF 文件。")
    raw = await file.read()
    if not raw or len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="文件必须介于 1 字节和 10MB 之间。")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            import io
            content = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="无法解析该 PDF。") from exc
    else:
        content = raw.decode("utf-8", errors="replace")
    upload_dir = Path(get_settings().rag_upload_dir) / conversation_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{secrets.token_hex(8)}{suffix}"
    path = upload_dir / safe_name
    path.write_bytes(raw)
    try:
        return await run_in_threadpool(get_rag_service().import_document, title=Path(file.filename or "旅行资料").stem, content=content, scope="conversation", license="用户上传，仅本会话使用", conversation_id=conversation_id, storage_path=str(path))
    except Exception:
        path.unlink(missing_ok=True)
        raise


@router.get("/conversations/{conversation_id}/attachments", response_model=list[KnowledgeDocument], summary="查看会话私有资料")
async def list_attachments(conversation_id: str, x_device_id: str | None = Header(default=None)):
    _conversation_or_404(conversation_id, x_device_id)
    return await run_in_threadpool(get_rag_service().list_documents, conversation_id=conversation_id)


@router.delete("/conversations/{conversation_id}/attachments/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除会话私有资料")
async def delete_attachment(conversation_id: str, document_id: str,
                            x_device_id: str | None = Header(default=None)):
    _conversation_or_404(conversation_id, x_device_id)
    await run_in_threadpool(get_rag_service().delete_document, document_id, conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/plan/stream", summary="流式生成旅行计划")
async def plan_trip_stream(request: TripRequest):
    """Send user-facing progress events followed by one complete typed result."""
    async def events():
        started = time.monotonic()
        try:
            yield _sse("status", {"stage": "understanding", "message": "旅行参数已确认", "state": "completed", "elapsed_ms": 0})
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, str, str, int]] = asyncio.Queue()
            def report(stage: str, message: str, state: str = "running") -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (stage, message, state, _elapsed_ms(started)))
            task = asyncio.create_task(run_in_threadpool(_generate_grounded_plan, request, report))
            while not task.done():
                queue_task = asyncio.create_task(queue.get())
                finished, _pending = await asyncio.wait(
                    {task, queue_task}, timeout=10, return_when=asyncio.FIRST_COMPLETED
                )
                if queue_task in finished:
                    stage, message, state, elapsed = queue_task.result()
                    yield _sse("status", {"stage": stage, "message": message, "state": state, "elapsed_ms": elapsed})
                else:
                    queue_task.cancel()
                    await asyncio.gather(queue_task, return_exceptions=True)
                if not finished:
                    yield f": heartbeat {_elapsed_ms(started)}\n\n"
            while not queue.empty():
                stage, message, state, elapsed = queue.get_nowait()
                yield _sse("status", {"stage": stage, "message": message, "state": state, "elapsed_ms": elapsed})
            trip_plan = await task
            yield _sse("result", TripPlanResponse(success=True, message="旅行计划生成成功", data=trip_plan).model_dump(mode="json"))
        except Exception as exc:
            yield _sse("error", {"success": False, "message": "旅行计划生成失败，请重试", "error_code": "PLAN_GENERATION_FAILED"})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get(
    "/health",
    summary="健康检查",
    description="检查旅行规划服务是否正常"
)
async def health_check():
    """健康检查"""
    try:
        # 检查Agent是否可用
        agent = get_trip_planner_agent()
        rag_health = await run_in_threadpool(get_rag_service().health)
        
        return {
            "status": "healthy" if rag_health["status"] == "ready" else "degraded",
            "service": "trip-planner",
            "agent_name": agent.planner_agent.name,
            "tools_count": sum(
                len(item.list_tools())
                for item in (agent.attraction_agent, agent.weather_agent, agent.hotel_agent, agent.planner_agent)
            ),
            "components": {"rag": rag_health},
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"服务不可用: {str(e)}"
        )

