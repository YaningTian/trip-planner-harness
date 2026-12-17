"""Explicit-preference memory extraction for anonymous devices."""

from __future__ import annotations

import re
from ..models.schemas import MemoryItem
from .conversation_service import ConversationService


PATTERNS = (
    ("food", "饮食偏好", r"(?:我)?(?:不吃|忌口|过敏|素食)([^，。；\n]{1,30})"),
    ("accessibility", "无障碍需求", r"(?:我|同行人)?.{0,8}(?:轮椅|无障碍|行动不便)([^，。；\n]{0,30})"),
    ("companions", "同行人", r"(?:我)?(?:带着|和)(孩子|老人|父母|宝宝)(?:旅行|出游)?"),
    ("interests", "旅行偏好", r"(?:我)?(?:喜欢|偏好|想多安排)(博物馆|美食|自然风光|历史文化|艺术|购物|休闲)"),
)


class MemoryService:
    def __init__(self, store: ConversationService) -> None:
        self.store = store

    def extract(self, device_id: str, content: str, source_message_id: int | None = None) -> list[MemoryItem]:
        items: list[MemoryItem] = []
        for key, category, pattern in PATTERNS:
            match = re.search(pattern, content)
            if match:
                items.append(self.store.upsert_memory(device_id, key, match.group(0).strip(), category, source_message_id))
        return items

    def context(self, device_id: str) -> str:
        return "；".join(f"{item.category}：{item.value}" for item in self.store.memories(device_id))
