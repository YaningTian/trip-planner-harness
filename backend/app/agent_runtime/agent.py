"""旅行助手所需的最小 Agent 循环。"""

from __future__ import annotations

import re
from typing import Any

from .llm import LLMClient


class SimpleAgent:
    """支持文本对话和教程中 ``[TOOL_CALL:...]`` 格式的轻量 Agent。"""

    _TOOL_CALL = re.compile(r"\[TOOL_CALL:([\w-]+):([^\]]*)\]")

    def __init__(self, name: str, llm: LLMClient, system_prompt: str) -> None:
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self._tools: list[Any] = []

    def add_tool(self, tool: Any) -> None:
        self._tools.append(tool)

    def list_tools(self) -> list[Any]:
        return list(self._tools)

    def run(self, user_message: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]
        response = self.llm.complete(messages)

        # 最多执行两轮工具调用，避免模型意外重复调用造成无限循环。
        for _ in range(2):
            calls = list(self._TOOL_CALL.finditer(response))
            if not calls:
                return response
            results = [self._execute_tool_call(match.group(1), match.group(2)) for match in calls]
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": "工具调用结果如下。请基于真实结果继续完成任务；若需要再调用工具，请使用指定格式。\n"
                        + "\n\n".join(results),
                    },
                ]
            )
            response = self.llm.complete(messages)
        return response

    def _execute_tool_call(self, qualified_name: str, raw_arguments: str) -> str:
        tool_name = qualified_name
        tool = next((item for item in self._tools if qualified_name.startswith(f"{item.name}_")), None)
        if tool is not None:
            tool_name = qualified_name[len(tool.name) + 1 :]
        if tool is None:
            return f"工具 {qualified_name} 不存在。"

        arguments: dict[str, str] = {}
        for entry in raw_arguments.split(","):
            key, separator, value = entry.partition("=")
            if separator and key.strip():
                arguments[key.strip()] = value.strip()
        try:
            result = tool.run(
                {"action": "call_tool", "tool_name": tool_name, "arguments": arguments}
            )
        except Exception as exc:  # 工具报错应反馈给模型自行调整，而非使整个 API 崩溃。
            return f"工具 {qualified_name} 调用失败：{exc}"
        return f"{qualified_name} 的结果：{result}"
