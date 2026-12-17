from __future__ import annotations

from dataclasses import dataclass


class HarnessPolicyError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class HarnessLimits:
    max_model_turns: int = 12
    max_tool_calls: int = 24
    max_parallel_tools: int = 4
    max_runtime_seconds: int = 180
    max_tool_result_chars: int = 30000

    def check_turn(self, turns: int) -> None:
        if turns >= self.max_model_turns:
            raise HarnessPolicyError("MODEL_TURN_LIMIT", "Agent 已达到最大思考轮数。")

    def check_tool_budget(self, used: int, requested: int) -> None:
        if used + requested > self.max_tool_calls:
            raise HarnessPolicyError("TOOL_CALL_LIMIT", "Agent 已达到最大工具调用次数。")


ALLOWED_TOOLS = {
    "inspect_conversation", "search_knowledge", "search_poi", "get_weather",
    "build_grounded_plan", "recommend_travel", "enrich_plan_guides",
    "refresh_plan_weather", "finish_run",
}


def enforce_tool_allowed(name: str) -> None:
    if name not in ALLOWED_TOOLS:
        raise HarnessPolicyError("TOOL_NOT_ALLOWED", f"工具 {name} 不在旅行 Agent 白名单中。")
