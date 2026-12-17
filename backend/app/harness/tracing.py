from __future__ import annotations

import json
import re
from typing import Any


SECRET_KEYS = re.compile(r"key|token|secret|authorization|password", re.I)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: "[REDACTED]" if SECRET_KEYS.search(str(key)) else redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"([?&](?:key|token|api_key)=)[^&\s]+", r"\1[REDACTED]", value, flags=re.I)
    return value


def compact_summary(value: Any, limit: int = 600) -> str:
    text = json.dumps(redact(value), ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"
