from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from .models import ModelDecision, ToolCall


class ProtocolNotSupported(RuntimeError):
    pass


class _JsonCall(BaseModel):
    id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class _JsonAction(BaseModel):
    type: str
    calls: list[_JsonCall] = Field(default_factory=list)
    outcome: str | None = None
    message: str = ""


def _unsupported_native(exc: Exception) -> bool:
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code not in {400, 404, 422}:
        return False
    text = exc.response.text.casefold()
    return any(marker in text for marker in ("tool_choice", "tools is not", "function calling", "unknown field", "unsupported"))


class DualProtocolAdapter:
    def __init__(self, llm: Any, mode: str | None = None) -> None:
        self.llm = llm
        self.mode = (mode or os.getenv("HARNESS_TOOL_PROTOCOL", "auto")).lower()
        if self.mode not in {"auto", "native", "json"}:
            raise ValueError("HARNESS_TOOL_PROTOCOL 必须是 auto/native/json。")
        self._native_supported: bool | None = None

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelDecision:
        if self.mode != "json" and self._native_supported is not False:
            try:
                decision = self._native(messages, tools)
                self._native_supported = True
                return decision
            except Exception as exc:
                if self.mode == "native" or not _unsupported_native(exc):
                    raise
                self._native_supported = False
        return self._json(messages, tools)

    def _native(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelDecision:
        message = self.llm.tool_turn(messages, tools)
        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                raise RuntimeError("模型返回了无效的工具参数 JSON。") from exc
            calls.append(ToolCall(
                id=str(raw.get("id") or uuid.uuid4()), name=str(function.get("name") or ""),
                arguments=arguments,
            ))
        content = str(message.get("content") or "")
        return ModelDecision(calls=calls, content=content, raw_message=message, protocol="native")

    def _json(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelDecision:
        catalog = [{"name": item["function"]["name"], "description": item["function"].get("description", ""),
                    "parameters": item["function"].get("parameters", {})} for item in tools]
        prompt = {
            "role": "system",
            "content": "你当前使用 JSON action 工具协议。只返回对象："
            "调用工具时 {\"type\":\"tool_calls\",\"calls\":[{\"id\":\"唯一ID\",\"name\":\"工具名\",\"arguments\":{}}]}；"
            "直接回答时 {\"type\":\"final\",\"outcome\":\"answer_ready\",\"message\":\"用户可见回复\"}。"
            "可用工具：" + json.dumps(catalog, ensure_ascii=False),
        }
        raw = self.llm.complete_json([prompt, *messages])
        try:
            action = _JsonAction.model_validate(raw)
        except ValidationError as exc:
            raise RuntimeError("模型返回的 JSON action 不符合协议。") from exc
        if action.type not in {"tool_calls", "final"}:
            raise RuntimeError("JSON action.type 只能是 tool_calls 或 final。")
        calls = [ToolCall(id=item.id or str(uuid.uuid4()), name=item.name, arguments=item.arguments) for item in action.calls]
        final = {"outcome": action.outcome or "answer_ready", "message": action.message} if action.type == "final" else None
        return ModelDecision(calls=calls, content=action.message, raw_message={"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)}, protocol="json", final=final)
