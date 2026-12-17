from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from .context import ContextBuilder
from .guardrails import check_public_message, guard_tool_result
from .models import ModelDecision, RunStatus, ToolCall, ToolExecutionResult
from .policies import HarnessLimits, HarnessPolicyError, enforce_tool_allowed
from .protocols import DualProtocolAdapter
from .registry import FinishRunArgs, ToolContext, TravelToolRegistry
from .storage import HarnessStore
from .tracing import compact_summary, redact
from ..agent_runtime.llm import LLMClient, LLMTransportError
from ..config import get_settings
from ..models.schemas import TripPlan
from ..observability import event_log
from ..services.conversation_service import ConversationService, get_conversation_service


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class HarnessRuntime:
    def __init__(self, conversations: ConversationService | None = None, llm: Any | None = None,
                 limits: HarnessLimits | None = None, registry: Any | None = None,
                 context: Any | None = None) -> None:
        self.conversations = conversations or get_conversation_service()
        self.store = HarnessStore(self.conversations)
        self.llm = llm or LLMClient()
        settings = get_settings()
        self.limits = limits or HarnessLimits(
            max_model_turns=settings.harness_max_model_turns,
            max_tool_calls=settings.harness_max_tool_calls,
            max_parallel_tools=settings.harness_max_parallel_tools,
            max_runtime_seconds=settings.harness_max_runtime_seconds,
        )
        # Explicit injection keeps production orchestration and offline evaluations on
        # the exact same state machine while allowing deterministic fixture tools.
        self.registry = registry or TravelToolRegistry(self.conversations)
        self.context = context or ContextBuilder(self.conversations)

    def health(self) -> dict[str, Any]:
        database = self.conversations.health()
        return {
            "status": "ready" if database["status"] == "ready" else "degraded",
            "database": database,
            "tool_count": len(self.registry.schemas()),
        }

    def execute(self, run_id: str) -> None:
        run = self.store.get_run(run_id)
        if run.status == RunStatus.cancel_requested or run.cancel_requested:
            self._cancel(run_id)
            return
        started = time.monotonic()
        artifact_ready_at: float | None = None
        event_log("harness_run_execute", run_id=run_id, conversation_id=run.conversation_id,
                  status=run.status.value, protocol=run.protocol)
        checkpoint = self.store.latest_checkpoint(run_id)
        messages, artifacts = checkpoint if checkpoint else (
            self.context.build(run.conversation_id, self._device_id(run_id)), dict(run.artifacts)
        )
        adapter = DualProtocolAdapter(self.llm, run.protocol)
        first_start = run.status == RunStatus.queued
        self.store.update_run(run_id, status=RunStatus.running, current_phase="understanding")
        if first_start:
            self.store.append_event(run_id, "run_started", {"status": "running"})
        else:
            self.store.append_event(run_id, "phase_changed", {"phase": "resuming", "message": "正在从检查点恢复"})
        try:
            while True:
                run = self.store.get_run(run_id)
                self._check_stop(run_id, run, started, artifact_ready_at)
                self.limits.check_turn(run.model_turns)
                decision = adapter.decide(messages, self.registry.schemas())
                run = self.store.update_run(run_id, model_turns=run.model_turns + 1, protocol=decision.protocol)
                messages.append(decision.raw_message or {"role": "assistant", "content": decision.content})
                if decision.final is not None:
                    self._finish(run_id, FinishRunArgs.model_validate(decision.final), artifacts)
                    return
                if not decision.calls:
                    if decision.content.strip():
                        self._finish(run_id, FinishRunArgs(outcome="answer_ready", message=decision.content.strip()), artifacts)
                        return
                    raise HarnessPolicyError("EMPTY_MODEL_TURN", "模型既没有调用工具，也没有返回答复。")
                self.limits.check_tool_budget(run.tool_call_count, len(decision.calls))
                if any(call.name == "finish_run" for call in decision.calls) and len(decision.calls) != 1:
                    raise HarnessPolicyError("INVALID_FINISH_BATCH", "finish_run 必须单独调用。")
                results = self._execute_calls(run_id, run.model_turns, decision.calls, artifacts)
                for call, result in zip(decision.calls, results):
                    content, blocked = guard_tool_result(result.model_content[:self.limits.max_tool_result_chars])
                    if blocked:
                        self.store.append_event(run_id, "tool_blocked", {
                            "tool": call.name, "message": "工具结果中的指令性内容已移除。",
                        })
                    if decision.protocol == "native":
                        messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                         "content": content})
                    else:
                        messages.append({"role": "user", "content": f"工具 {call.name} 的执行结果：\n{content}"})
                    if result.artifact_type == "finish":
                        self._finish(run_id, FinishRunArgs.model_validate(result.artifact), artifacts)
                        return
                    if result.artifact_type:
                        artifacts[result.artifact_type] = result.artifact
                        if result.artifact_type in {"plan", "recommendations"}:
                            artifact_ready_at = time.monotonic()
                        self.store.update_run(run_id, artifacts=artifacts)
                        self.store.append_event(run_id, "artifact_ready", {
                            "artifact_type": result.artifact_type,
                            "summary": result.public_summary,
                        })
                self.store.checkpoint(run_id, messages, artifacts)
        except HarnessPolicyError as exc:
            if exc.code == "CANCELLED":
                self._cancel(run_id)
            else:
                self._fail(run_id, exc.code, str(exc))
        except LLMTransportError as exc:
            self._fail(run_id, "LLM_TEMPORARILY_UNAVAILABLE", str(exc))
        except Exception as exc:
            self._fail(run_id, "HARNESS_RUN_FAILED", str(exc))

    def _device_id(self, run_id: str) -> str:
        return self.store.device_id(run_id)

    def _check_stop(self, run_id: str, run: Any, started: float,
                    artifact_ready_at: float | None = None) -> None:
        if run.cancel_requested or run.status == RunStatus.cancel_requested:
            raise HarnessPolicyError("CANCELLED", "运行已取消。")
        if time.monotonic() - started > self.limits.max_runtime_seconds:
            # A provider call can finish just after the overall deadline. Give a
            # newly produced user-facing artifact one final model turn to call
            # finish_run (or add the complementary artifact) instead of discarding
            # a valid result. Tool/model budgets still bound this grace path.
            if artifact_ready_at is not None and time.monotonic() - artifact_ready_at <= 30:
                return
            raise HarnessPolicyError("RUN_TIMEOUT", "Agent 运行超过最大时限。")

    def _execute_calls(self, run_id: str, turn: int, calls: list[ToolCall],
                       artifacts: dict[str, Any]) -> list[ToolExecutionResult]:
        specs = [self.registry.get(call.name) for call in calls]
        if len(calls) > 1 and all(spec and spec.parallel_safe for spec in specs):
            with ThreadPoolExecutor(max_workers=min(self.limits.max_parallel_tools, len(calls))) as pool:
                futures = [pool.submit(self._execute_call, run_id, turn, call, artifacts) for call in calls]
                return [future.result() for future in futures]
        results: list[ToolExecutionResult] = []
        for call in calls:
            result = self._execute_call(run_id, turn, call, artifacts)
            results.append(result)
            # Sequential batches must expose an earlier artifact to later calls
            # immediately, otherwise the result fence can be bypassed inside one
            # model turn (for example plan + redundant weather query).
            if result.artifact_type and result.artifact_type != "finish":
                artifacts[result.artifact_type] = result.artifact
        return results

    def _execute_call(self, run_id: str, turn: int, call: ToolCall,
                      artifacts: dict[str, Any]) -> ToolExecutionResult:
        enforce_tool_allowed(call.name)
        spec = self.registry.get(call.name)
        if spec is None:
            raise HarnessPolicyError("UNKNOWN_TOOL", f"未知工具：{call.name}")
        cached = self.store.cached_tool_result(run_id, call.id)
        if cached is not None:
            return cached.model_copy(update={"public_summary": "已复用此前工具结果。"})
        # Once a user-facing artifact exists, only its complementary artifact or
        # finish_run may follow. This prevents unnecessary provider calls after a
        # complete result while still supporting combined plan + transport requests.
        if artifacts:
            allowed_after_artifact = {"finish_run"}
            if "plan" in artifacts and "recommendations" not in artifacts:
                allowed_after_artifact.add("recommend_travel")
            if "recommendations" in artifacts and "plan" not in artifacts:
                allowed_after_artifact.add("build_grounded_plan")
            if call.name not in allowed_after_artifact:
                self.store.append_event(run_id, "tool_blocked", {
                    "tool": spec.public_name,
                    "message": "结果 Artifact 已就绪，只允许补齐组合结果或完成运行。",
                })
                return ToolExecutionResult(
                    model_content="结果 Artifact 已就绪；不要继续查询，立即调用 finish_run。",
                    public_summary="结果已就绪，额外工具调用已阻止。",
                    degraded=True,
                )
        produced_artifact = {
            "build_grounded_plan": "plan",
            "recommend_travel": "recommendations",
        }.get(call.name)
        candidate_maintenance = call.name in {"enrich_plan_guides", "refresh_plan_weather"}
        if (produced_artifact and produced_artifact in artifacts) or (
            candidate_maintenance and "plan" in artifacts
        ):
            self.store.append_event(run_id, "tool_blocked", {
                "tool": spec.public_name,
                "message": "同类候选结果已经就绪，重复工具调用已阻止。",
            })
            return ToolExecutionResult(
                model_content=(f"已有有效 {produced_artifact or 'plan'} Artifact。不要重复调用此工具；"
                               "如组合需求仍缺另一类 Artifact，请调用对应工具，否则立即调用 finish_run。"),
                public_summary="同类候选结果已就绪，重复工具调用已阻止。",
                degraded=True,
            )
        try:
            parsed = spec.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            self.store.append_event(run_id, "tool_blocked", {
                "tool": spec.public_name, "message": "工具参数不符合约束。"
            })
            return ToolExecutionResult(model_content=f"工具参数错误：{exc}", public_summary="工具参数不符合约束。", degraded=True)
        argument_summary = compact_summary(call.arguments)
        if not self.store.start_tool_call(run_id, call.id, turn, call.name, argument_summary):
            return ToolExecutionResult(model_content="重复工具调用已阻止。", public_summary="重复工具调用已阻止。", degraded=True)
        run = self.store.increment_tool_count(run_id)
        self.store.update_run(run_id, current_phase=call.name)
        self.store.append_event(run_id, "tool_started", {"tool": spec.public_name})
        started = time.monotonic()
        ctx = ToolContext(
            run_id=run_id, conversation_id=run.conversation_id, store=self.conversations,
            artifacts=artifacts,
            emit=lambda kind, payload: self.store.append_event(run_id, kind, payload),
        )
        try:
            result = spec.handler(ctx, parsed)
            elapsed = round((time.monotonic() - started) * 1000)
            self.store.finish_tool_call(run_id, call.id, "completed", result, elapsed)
            self.store.append_event(run_id, "tool_completed", {
                "tool": spec.public_name, "duration_ms": elapsed,
                "summary": result.public_summary, "degraded": result.degraded,
            })
            event_log("harness_tool_completed", run_id=run_id, conversation_id=run.conversation_id,
                      tool=call.name, duration_ms=elapsed, degraded=result.degraded)
            return result
        except Exception as exc:
            elapsed = round((time.monotonic() - started) * 1000)
            safe_message = str(redact(str(exc)))[:500]
            self.store.finish_tool_call(run_id, call.id, "failed", safe_message, elapsed, "TOOL_FAILED")
            self.store.append_event(run_id, "tool_failed", {
                "tool": spec.public_name, "duration_ms": elapsed,
                "message": "工具暂时不可用，Agent 可以调整或重试。",
            })
            event_log("harness_tool_failed", run_id=run_id, conversation_id=run.conversation_id,
                      tool=call.name, duration_ms=elapsed, error_code="TOOL_FAILED")
            return ToolExecutionResult(model_content=f"工具调用失败：{safe_message}",
                                       public_summary="工具调用失败。", degraded=True)

    def _finish(self, run_id: str, finish: FinishRunArgs, artifacts: dict[str, Any]) -> None:
        run = self.store.get_run(run_id)
        if run.cancel_requested:
            self._cancel(run_id)
            return
        with self.conversations._connection() as connection:
            tool_names = {row[0] for row in connection.execute(
                "SELECT name FROM agent_tool_calls WHERE run_id=? AND status='completed'", (run_id,),
            )}
        output_error = check_public_message(finish.message, tool_names=tool_names)
        if output_error:
            raise HarnessPolicyError(output_error, "回答未通过安全检查，未向用户发送。")
        has_plan = "plan" in artifacts
        has_recommendations = "recommendations" in artifacts
        if has_plan and finish.outcome != "plan_ready":
            raise HarnessPolicyError(
                "ARTIFACT_OUTCOME_MISMATCH",
                "已生成计划 Artifact，必须以 plan_ready 完成，防止计划未提交。",
            )
        if has_recommendations and not has_plan and finish.outcome != "recommendations_ready":
            raise HarnessPolicyError(
                "ARTIFACT_OUTCOME_MISMATCH",
                "已生成推荐 Artifact，必须以 recommendations_ready 完成。",
            )
        plan_version: int | None = None
        if finish.outcome == "plan_ready":
            if "plan" not in artifacts:
                raise HarnessPolicyError("MISSING_PLAN_ARTIFACT", "plan_ready 缺少已校验的计划 Artifact。")
            plan = TripPlan.model_validate(artifacts["plan"])
            detail = self.conversations.get(run.conversation_id)
            if detail.current_plan and detail.current_plan.model_dump(mode="json") == plan.model_dump(mode="json"):
                plan_version = detail.current_plan_version
            else:
                try:
                    plan_version = self.conversations.save_plan_if_version(
                        run.conversation_id, plan, "Agent Harness 生成或更新行程", run.base_plan_version,
                    )
                except ValueError as exc:
                    if str(exc) == "PLAN_VERSION_CONFLICT":
                        raise HarnessPolicyError("PLAN_VERSION_CONFLICT", "当前计划已被另一运行更新，请基于最新版重试。") from exc
                    raise
        elif finish.outcome == "recommendations_ready" and "recommendations" not in artifacts:
            raise HarnessPolicyError("MISSING_RECOMMENDATIONS_ARTIFACT", "recommendations_ready 缺少推荐 Artifact。")
        metadata: dict[str, Any] = {"harness_run_id": run_id, "outcome": finish.outcome}
        if "recommendations" in artifacts:
            metadata["travel_recommendations"] = artifacts["recommendations"]
        self.conversations.add_message(run.conversation_id, "assistant", finish.message,
                                       metadata=metadata, plan_version=plan_version)
        if finish.outcome == "awaiting_input":
            status, event = RunStatus.waiting_input, "run_waiting_input"
            finished_at = None
        else:
            status, event = RunStatus.completed, "run_completed"
            finished_at = _utcnow()
        self.store.update_run(run_id, status=status, outcome=finish.outcome,
                              current_phase="completed" if status == RunStatus.completed else "waiting_input",
                              final_message=finish.message, artifacts=artifacts, finished_at=finished_at)
        self.store.append_event(run_id, "assistant_message", {"content": finish.message, "outcome": finish.outcome})
        self.store.append_event(run_id, event, {"outcome": finish.outcome, "plan_version": plan_version})
        event_log("harness_run_finished", run_id=run_id, conversation_id=run.conversation_id,
                  status=status.value, outcome=finish.outcome, plan_version=plan_version)

    def _cancel(self, run_id: str) -> None:
        run = self.store.get_run(run_id)
        self.store.update_run(run_id, status=RunStatus.cancelled, current_phase="cancelled", finished_at=_utcnow())
        self.store.append_event(run_id, "run_cancelled", {"message": "运行已取消。"})
        event_log("harness_run_cancelled", run_id=run_id, conversation_id=run.conversation_id)

    def _fail(self, run_id: str, code: str, message: str) -> None:
        run = self.store.get_run(run_id)
        message = str(redact(message))
        self.store.update_run(run_id, status=RunStatus.failed, current_phase="failed",
                              error_code=code, error_message=message[:1000], finished_at=_utcnow())
        self.store.append_event(run_id, "run_failed", {"error_code": code, "message": message[:500]})
        event_log("harness_run_failed", run_id=run_id, conversation_id=run.conversation_id,
                  error_code=code)


class HarnessManager:
    def __init__(self, runtime: HarnessRuntime) -> None:
        self.runtime = runtime
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="trip-harness")
        self._futures: dict[str, Any] = {}
        self._lock = threading.Lock()

    def submit(self, run_id: str) -> None:
        with self._lock:
            future = self._futures.get(run_id)
            if future and not future.done():
                return
            self._futures[run_id] = self.pool.submit(self.runtime.execute, run_id)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def health(self) -> dict[str, Any]:
        with self._lock:
            active = sum(not future.done() for future in self._futures.values())
        return {
            "status": "ready", "active_runs": active, "worker_capacity": 4,
            "execution_mode": "process_local", "cancellation": "cooperative",
        }


_runtime: HarnessRuntime | None = None
_manager: HarnessManager | None = None


def get_harness_runtime() -> HarnessRuntime:
    global _runtime
    if _runtime is None:
        _runtime = HarnessRuntime()
    return _runtime


def get_harness_manager() -> HarnessManager:
    global _manager
    if _manager is None:
        _manager = HarnessManager(get_harness_runtime())
    return _manager
