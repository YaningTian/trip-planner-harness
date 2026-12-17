from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Header, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ...harness.models import RunCreateRequest, RunCreatedResponse, RunResumeRequest, RunStatus
from ...harness.guardrails import REFUSAL, reject_user_input
from ...harness.registry import FinishRunArgs
from ...harness.runtime import get_harness_manager, get_harness_runtime
from ...harness.storage import RunNotFoundError
from ...config import get_settings
from ...services.conversation_service import ConversationNotFoundError, get_conversation_service
from ...services.memory_service import MemoryService
from ...services.rag_service import get_rag_service


router = APIRouter(prefix="/harness", tags=["Agent Harness"])


@router.get("/health")
async def harness_health():
    rag_health, runtime_health, worker_health = await asyncio.gather(
        run_in_threadpool(get_rag_service().health),
        run_in_threadpool(get_harness_runtime().health),
        run_in_threadpool(get_harness_manager().health),
    )
    components = {"rag": rag_health, "runtime": runtime_health, "workers": worker_health}
    return {
        "status": "healthy" if all(item["status"] == "ready" for item in components.values()) else "degraded",
        "components": components,
    }


def _run_or_404(run_id: str):
    try:
        return get_harness_runtime().store.get_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="运行不存在") from exc


def _device_id(value: str | None) -> str:
    if not value or len(value) < 8 or len(value) > 128:
        raise HTTPException(status_code=400, detail="缺少有效的匿名设备标识。")
    return value


def _conversation_or_404(conversation_id: str, device_id: str):
    try:
        get_conversation_service().authorize(conversation_id, device_id)
        return get_conversation_service().get(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc


def _owned_run_or_404(run_id: str, device_id: str):
    run = _run_or_404(run_id)
    if get_harness_runtime().store.device_id(run_id) != device_id:
        raise HTTPException(status_code=404, detail="运行不存在")
    return run


@router.post("/conversations", status_code=status.HTTP_201_CREATED)
async def create_conversation(x_device_id: str | None = Header(default=None)):
    return await run_in_threadpool(get_conversation_service().create, _device_id(x_device_id))


@router.get("/conversations")
async def list_conversations(x_device_id: str | None = Header(default=None)):
    return await run_in_threadpool(get_conversation_service().list, _device_id(x_device_id))


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, x_device_id: str | None = Header(default=None)):
    detail = await run_in_threadpool(_conversation_or_404, conversation_id, _device_id(x_device_id))
    latest = await run_in_threadpool(get_harness_runtime().store.latest_run, conversation_id)
    payload = detail.model_dump(mode="json")
    payload["latest_run"] = latest.model_dump(mode="json") if latest else None
    return payload


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: str, x_device_id: str | None = Header(default=None)):
    await run_in_threadpool(_conversation_or_404, conversation_id, _device_id(x_device_id))
    try:
        await run_in_threadpool(get_rag_service().delete_conversation_documents, conversation_id)
        await run_in_threadpool(get_harness_runtime().store.delete_conversation_runs, conversation_id)
        await run_in_threadpool(get_conversation_service().delete, conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc


@router.post("/conversations/{conversation_id}/runs", response_model=RunCreatedResponse,
             status_code=status.HTTP_202_ACCEPTED)
async def create_run(conversation_id: str, request: RunCreateRequest,
                     x_device_id: str | None = Header(default=None)):
    conversations, runtime = get_conversation_service(), get_harness_runtime()
    device_id = _device_id(x_device_id)
    await run_in_threadpool(_conversation_or_404, conversation_id, device_id)
    if request.device_id is not None and request.device_id != device_id:
        raise HTTPException(status_code=400, detail="请求体设备标识与请求头不一致。")
    if reject_user_input(request.content):
        run = await run_in_threadpool(runtime.store.create_run, conversation_id, device_id, None,
                                      get_settings().harness_tool_protocol)
        await run_in_threadpool(runtime._finish, run.id,
                                FinishRunArgs(outcome="answer_ready", message=REFUSAL), {})
        return RunCreatedResponse(run_id=run.id, status=RunStatus.completed)
    metadata = {"location": request.location.model_dump(mode="json") if request.location else None}
    message = await run_in_threadpool(conversations.add_message, conversation_id, "user", request.content,
                                      metadata=metadata)
    await run_in_threadpool(MemoryService(conversations).extract, device_id, request.content, message.id)
    run = await run_in_threadpool(runtime.store.create_run, conversation_id, device_id, message.id,
                                  get_settings().harness_tool_protocol)
    get_harness_manager().submit(run.id)
    return RunCreatedResponse(run_id=run.id, status=run.status)


@router.get("/runs/{run_id}")
async def get_run(run_id: str, x_device_id: str | None = Header(default=None)):
    return _owned_run_or_404(run_id, _device_id(x_device_id))


@router.get("/runs/{run_id}/events")
async def stream_events(run_id: str, after: int = Query(default=0, ge=0),
                        x_device_id: str | None = Header(default=None)):
    _owned_run_or_404(run_id, _device_id(x_device_id))

    async def events():
        cursor, idle_ticks = after, 0
        while True:
            rows = await run_in_threadpool(get_harness_runtime().store.events_after, run_id, cursor)
            if rows:
                idle_ticks = 0
                for event in rows:
                    cursor = event.seq
                    yield f"event: {event.type}\ndata: {json.dumps(event.model_dump(mode='json'), ensure_ascii=False)}\n\n"
            else:
                idle_ticks += 1
            run = await run_in_threadpool(get_harness_runtime().store.get_run, run_id)
            if run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed, RunStatus.waiting_input} and not rows:
                break
            if idle_ticks >= 20:
                idle_ticks = 0
                yield f": heartbeat {cursor}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, x_device_id: str | None = Header(default=None)):
    _owned_run_or_404(run_id, _device_id(x_device_id))
    return await run_in_threadpool(get_harness_runtime().store.request_cancel, run_id)


@router.post("/runs/{run_id}/resume", response_model=RunCreatedResponse,
             status_code=status.HTTP_202_ACCEPTED)
async def resume_run(run_id: str, request: RunResumeRequest,
                     x_device_id: str | None = Header(default=None)):
    runtime = get_harness_runtime()
    run = _owned_run_or_404(run_id, _device_id(x_device_id))
    if request.content and reject_user_input(request.content):
        raise HTTPException(status_code=400, detail=REFUSAL)
    if request.content:
        message = await run_in_threadpool(runtime.conversations.add_message, run.conversation_id, "user", request.content)
        await run_in_threadpool(MemoryService(runtime.conversations).extract, runtime.store.device_id(run_id),
                                request.content, message.id)
    try:
        resumed = await run_in_threadpool(runtime.store.prepare_resume, run_id,
                                          rebuild_context=bool(request.content) or run.status == RunStatus.waiting_input)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="该运行当前不能恢复") from exc
    get_harness_manager().submit(run_id)
    return RunCreatedResponse(run_id=run_id, status=resumed.status)
