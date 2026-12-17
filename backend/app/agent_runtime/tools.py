"""Reusable stdio MCP client used by the travel services."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import re
from collections import deque
from typing import Any


class MCPTool:
    """A process-backed MCP client.

    A tool keeps one initialized server process for its lifetime.  Calls are
    serialized per instance because stdio has a single response stream; callers
    that need parallelism should use separate MCPTool instances.
    """

    def __init__(self, name: str, description: str = "", server_command: list[str] | None = None,
                 env: dict[str, str] | None = None, auto_expand: bool = False,
                 request_timeout: float = 30.0, startup_timeout: float = 45.0) -> None:
        self.name, self.description = name, description
        self.server_command, self.env = server_command or [], env or {}
        self.auto_expand = self.expandable = auto_expand
        self._available_tools: list[dict[str, Any]] = []
        self._process: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._lock = threading.RLock()
        self.request_timeout = max(0.1, float(request_timeout))
        # Starting an isolated uvx environment is materially slower than one
        # already-running API call.  Keeping these budgets separate prevents a
        # healthy cold start from being mistaken for a stuck Amap request.
        self.startup_timeout = max(self.request_timeout, float(startup_timeout))
        self._responses: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=20)

    def run(self, request: dict[str, Any]) -> str:
        if request.get("action") != "call_tool":
            raise ValueError("MCPTool 只支持 call_tool 操作。")
        tool_name = request.get("tool_name")
        if not tool_name:
            raise ValueError("MCP 工具名称不能为空。")
        result = self._request("tools/call", {"name": tool_name, "arguments": request.get("arguments", {})})
        texts = [part.get("text", "") for part in result.get("content", []) if part.get("type") == "text"]
        return "\n".join(texts) or json.dumps(result, ensure_ascii=False)

    def list_tools(self) -> list[dict[str, Any]]:
        self._available_tools = self._request("tools/list", {}).get("tools", [])
        return self._available_tools

    def close(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            if not process:
                return
            if process.stdin:
                process.stdin.close()
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()

    def _read_stdout(self, process: subprocess.Popen[str], responses: queue.Queue[dict[str, Any] | None]) -> None:
        assert process.stdout
        try:
            for line in process.stdout:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    responses.put(payload)
        finally:
            responses.put(None)

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        assert process.stderr
        for line in process.stderr:
            self._stderr_tail.append(line.rstrip())

    def _safe_error(self, value: Any) -> str:
        text = str(value)
        for secret in self.env.values():
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return re.sub(r"([?&](?:key|api_key|token|authorization)=)[^&\s]+", r"\1[REDACTED]", text, flags=re.IGNORECASE)

    def _start(self) -> None:
        if self._process and self._process.poll() is None:
            return
        if not self.server_command:
            raise RuntimeError("未配置 MCP 服务启动命令。")
        env = os.environ.copy(); env.update(self.env)
        try:
            self._process = subprocess.Popen(self.server_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env,
                                             bufsize=1)
        except FileNotFoundError as exc:
            raise RuntimeError(f"无法启动 MCP 服务：找不到 {self.server_command[0]}。") from exc
        self._responses = queue.Queue()
        self._stderr_tail.clear()
        threading.Thread(
            target=self._read_stdout, args=(self._process, self._responses), daemon=True,
            name=f"{self.name}-mcp-stdout",
        ).start()
        threading.Thread(
            target=self._read_stderr, args=(self._process,), daemon=True,
            name=f"{self.name}-mcp-stderr",
        ).start()
        self._send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                   "clientInfo": {"name": "trip-planner", "version": "1.0.0"}},
                   wait=True, timeout=self.startup_timeout)
        self._notify("notifications/initialized", {})

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            try:
                self._start()
                return self._send(method, params, wait=True)
            except Exception:
                self.close()
                raise

    def _send(self, method: str, params: dict[str, Any], wait: bool,
              timeout: float | None = None) -> dict[str, Any]:
        assert self._process and self._process.stdin
        request_id = self._next_id; self._next_id += 1
        self._process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
        self._process.stdin.flush()
        if not wait:
            return {}
        effective_timeout = self.request_timeout if timeout is None else max(0.1, float(timeout))
        deadline = time.monotonic() + effective_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"MCP 服务 {self.name} 请求超时（{effective_timeout:g} 秒）。")
            try:
                payload = self._responses.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"MCP 服务 {self.name} 请求超时（{effective_timeout:g} 秒）。") from exc
            if payload is None:
                stderr = "\n".join(self._stderr_tail)
                raise RuntimeError(f"MCP 服务在响应前退出。{self._safe_error(stderr)}")
            if payload.get("id") != request_id:
                continue
            if "error" in payload:
                raise RuntimeError(self._safe_error(payload["error"].get("message", "MCP 服务返回错误。")))
            return payload.get("result", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._process and self._process.stdin
        self._process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self._process.stdin.flush()
