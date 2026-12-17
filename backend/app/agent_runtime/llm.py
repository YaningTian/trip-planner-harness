"""OpenAI 兼容接口的轻量 LLM 客户端。"""

from __future__ import annotations

import os
import json
import time
import threading
from typing import Any

import httpx


class LLMTransportError(RuntimeError):
    """Retryable upstream/network failure with no credentials or URLs attached."""


class LLMConfigurationError(RuntimeError):
    """Non-retryable authentication, quota, or billing failure."""


class LLMClient:
    """读取环境变量并调用 OpenAI 兼容的 Chat Completions API。"""

    def __init__(self) -> None:
        self.api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = os.getenv("LLM_MODEL_ID") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.provider = "openai-compatible"
        self.timeout = float(os.getenv("LLM_TIMEOUT", "60"))
        self.retry_count = max(0, min(5, int(os.getenv("LLM_RETRY_COUNT", "2"))))
        self._client_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.response_models: set[str] = set()
        self._client = self._make_client()

    def _make_client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    def _replace_client(self) -> None:
        with self._client_lock:
            old = self._client
            self._client = self._make_client()
            old.close()

    def _record_metadata(self, payload: dict[str, Any]) -> None:
        usage = payload.get("usage") or {}
        with self._usage_lock:
            self.usage["requests"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    self.usage[key] += value
            if isinstance(payload.get("model"), str):
                self.response_models.add(payload["model"])

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        """POST with bounded retries for TLS EOF, disconnects, timeouts and 5xx."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.retry_count + 1):
            try:
                response = self._client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                return response
            except httpx.TransportError as exc:
                if attempt >= self.retry_count:
                    raise LLMTransportError(
                        "LLM 连接被中断，已自动重试仍未恢复，请稍后重试本次运行。"
                    ) from exc
                # A TLS EOF often poisons the pooled keep-alive connection. Rebuild
                # the client so the retry performs a fresh handshake.
                self._replace_client()
                time.sleep(0.5 * (2 ** attempt))
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in {400, 404, 422}:
                    # The protocol adapter needs these statuses to detect providers
                    # that explicitly do not support native tool calling.
                    raise
                retryable = status == 429 or status >= 500
                if retryable and attempt < self.retry_count:
                    retry_after = exc.response.headers.get("Retry-After", "")
                    try:
                        delay = min(5.0, max(0.0, float(retry_after)))
                    except ValueError:
                        delay = 0.5 * (2 ** attempt)
                    time.sleep(delay)
                    continue
                if status in {401, 403}:
                    raise LLMConfigurationError("LLM 鉴权失败，请检查 API Key 配置。") from exc
                if status == 402:
                    raise LLMConfigurationError("LLM 额度或计费状态不可用，请补充额度后续跑。") from exc
                if retryable:
                    raise LLMTransportError(
                        "LLM 服务暂时不可用，已自动重试，请稍后重试本次运行。"
                    ) from exc
                raise RuntimeError(f"LLM 服务请求失败（HTTP {status}）。") from exc
        raise AssertionError("unreachable")

    def complete(self, messages: list[dict[str, str]], **extra: Any) -> str:
        """返回模型文本；密钥或上游错误会给出可操作的异常信息。"""
        if not self.api_key:
            raise RuntimeError("请设置 LLM_API_KEY（或 OPENAI_API_KEY）后再生成旅行计划。")

        payload = {"model": self.model, "messages": messages, "temperature": 0.3}
        payload.update(extra)
        response = self._post(payload)

        try:
            body = response.json()
            self._record_metadata(body)
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM 服务返回了无法识别的响应格式。") from exc
        if not content:
            raise RuntimeError("LLM 服务未返回文本内容。")
        return content

    def tool_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """Return one raw assistant message from an OpenAI-compatible tool turn."""
        if not self.api_key:
            raise RuntimeError("请设置 LLM_API_KEY（或 OPENAI_API_KEY）后再运行 Agent。")
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        response = self._post(payload)
        try:
            body = response.json()
            self._record_metadata(body)
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM 服务返回了无法识别的工具调用格式。") from exc
        if not isinstance(message, dict):
            raise RuntimeError("LLM 工具调用消息不是对象。")
        return message

    def complete_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Request JSON mode, with one repair pass for compatible providers."""
        try:
            content = self.complete(messages, response_format={"type": "json_object"})
            return json.loads(content)
        except (LLMTransportError, LLMConfigurationError):
            raise
        except (json.JSONDecodeError, RuntimeError) as first_error:
            repair_messages = messages + [{"role": "user", "content": "上一条输出不是有效 JSON。仅返回符合要求的 JSON 对象，不要 markdown。"}]
            try:
                return json.loads(self.complete(repair_messages, response_format={"type": "json_object"}))
            except Exception as exc:
                raise RuntimeError(f"LLM 未能生成有效 JSON：{first_error}") from exc

    def close(self) -> None:
        self._client.close()
