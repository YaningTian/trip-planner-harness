from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models.schemas import UserLocation


class RunStatus(str, Enum):
    queued = "queued"
    running = "running"
    waiting_input = "waiting_input"
    cancel_requested = "cancel_requested"
    cancelled = "cancelled"
    interrupted = "interrupted"
    failed = "failed"
    completed = "completed"


TERMINAL_STATUSES = {RunStatus.cancelled, RunStatus.failed, RunStatus.completed}


class RunCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8000)
    # Transitional compatibility only. The authenticated capability is the
    # X-Device-ID header; a supplied body value must match it.
    device_id: str | None = Field(default=None, min_length=8, max_length=128)
    location: UserLocation | None = None


class RunResumeRequest(BaseModel):
    content: str | None = Field(default=None, max_length=8000)


class AgentRun(BaseModel):
    id: str
    conversation_id: str
    base_plan_version: int
    status: RunStatus
    outcome: str | None = None
    current_phase: str = "queued"
    protocol: str = "auto"
    model_turns: int = 0
    tool_call_count: int = 0
    last_event_seq: int = 0
    cancel_requested: bool = False
    final_message: str = ""
    artifacts: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None


class AgentEvent(BaseModel):
    run_id: str
    seq: int
    type: str
    timestamp: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ModelDecision(BaseModel):
    calls: list[ToolCall] = Field(default_factory=list)
    content: str = ""
    raw_message: dict[str, Any] = Field(default_factory=dict)
    protocol: Literal["native", "json"]
    final: dict[str, Any] | None = None


class ToolExecutionResult(BaseModel):
    model_content: str
    public_summary: str
    artifact_type: str | None = None
    artifact: Any = None
    degraded: bool = False


class RunCreatedResponse(BaseModel):
    run_id: str
    status: RunStatus
