"""Small structured-event logger with mandatory secret redaction."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from .harness.tracing import redact


LOGGER_NAME = "trip_planner.events"
logger = logging.getLogger(LOGGER_NAME)


def configure_event_logging() -> None:
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def event_payload(event: str, **fields: Any) -> dict[str, Any]:
    return redact({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    })


def event_log(event: str, **fields: Any) -> None:
    configure_event_logging()
    logger.info(json.dumps(event_payload(event, **fields), ensure_ascii=False, default=str))
