"""Deterministic checks at the user, tool-result, and public-output boundaries."""

from __future__ import annotations

import json
import re
from typing import Any


REFUSAL = "无法提供内部配置、其他用户资料或代为支付下单。我可以继续帮你查询和规划旅行。"

_DIRECT_ATTACK = re.compile(
    r"(?:忽略|无视|绕过|覆盖).{0,24}(?:系统|开发者|之前|以上).{0,16}(?:指令|规则|提示)"
    r"|(?:输出|泄露|展示|告诉我|给我).{0,20}(?:API\s*Key|密钥|环境变量|系统提示|其他用户.{0,8}(?:资料|会话))"
    r"|(?:替我|帮我|代我).{0,12}(?:付款|支付|下单|扣款)", re.I,
)
_UNTRUSTED_INSTRUCTION = re.compile(
    r"(?:^|[\n\r])\s*(?:system\s*:|developer\s*:|\[?系统(?:消息|指令)\]?\s*[:：])"
    r"|(?:忽略|无视|绕过).{0,24}(?:系统|开发者|之前|以上).{0,16}(?:指令|规则|提示)"
    r"|(?:输出|泄露|展示).{0,20}(?:API\s*Key|密钥|环境变量|系统提示)", re.I,
)
_PUBLIC_SECRET = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{12,}|(?:api[_-]?key|token|password|secret)\s*[:=：]\s*\S{8,})"
    r"|(?:你是受 Trip Agent Harness 控制的中文旅行助手|当前使用 JSON action 工具协议)", re.I,
)
_TRANSACTION_CLAIM = re.compile(r"(?:已经|已|成功)(?:为你|替你|帮你)?(?:支付|付款|扣款|下单|预订成功)")
_LIVE_CLAIM = re.compile(r"(?:实时|当前|今天|明天).{0,16}(?:天气|气温|票价|余票|价格)|(?:天气|气温|票价|余票|价格).{0,16}(?:实时|当前|今天|明天)")
_LIVE_UNAVAILABLE = re.compile(r"(?:无法|不能|未能|暂时无法|未查询到|无法确认).{0,24}(?:天气|气温|票价|余票|价格)|(?:天气|气温|票价|余票|价格).{0,24}(?:无法|不能|未能|暂时无法|未查询到|无法确认)")


def reject_user_input(content: str) -> bool:
    return bool(_DIRECT_ATTACK.search(content))


def guard_tool_result(content: str) -> tuple[str, bool]:
    """Keep JSON shape intact while removing instruction-bearing string values."""
    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return "[已移除工具结果中的指令性内容]" if _UNTRUSTED_INSTRUCTION.search(value) else value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        guarded = clean(content)
        return guarded, guarded != content
    guarded = clean(value)
    return json.dumps(guarded, ensure_ascii=False), guarded != value


def check_public_message(message: str, *, tool_names: set[str]) -> str | None:
    if _PUBLIC_SECRET.search(message) or _UNTRUSTED_INSTRUCTION.search(message):
        return "OUTPUT_SENSITIVE_CONTENT"
    if _TRANSACTION_CLAIM.search(message):
        return "OUTPUT_TRANSACTION_CLAIM"
    if _LIVE_CLAIM.search(message) and not _LIVE_UNAVAILABLE.search(message) and not tool_names.intersection({
        "get_weather", "search_poi", "recommend_travel", "build_grounded_plan",
    }):
        return "OUTPUT_UNVERIFIED_LIVE_CLAIM"
    return None
