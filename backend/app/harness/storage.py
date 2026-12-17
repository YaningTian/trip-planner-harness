from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from .models import AgentEvent, AgentRun, RunStatus, ToolExecutionResult
from ..services.conversation_service import ConversationService


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunNotFoundError(ValueError):
    pass


class HarnessStore:
    def __init__(self, conversations: ConversationService) -> None:
        self.conversations = conversations
        self._event_lock = threading.Lock()
        self._initialize()

    def _connection(self) -> sqlite3.Connection:
        connection = self.conversations._connection()
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                    device_id TEXT NOT NULL, user_message_id INTEGER,
                    base_plan_version INTEGER NOT NULL,
                    status TEXT NOT NULL, outcome TEXT, current_phase TEXT NOT NULL,
                    protocol TEXT NOT NULL, model_turns INTEGER NOT NULL DEFAULT 0,
                    tool_call_count INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    artifacts TEXT NOT NULL DEFAULT '{}', final_message TEXT NOT NULL DEFAULT '',
                    error_code TEXT, error_message TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, finished_at TEXT,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                CREATE INDEX IF NOT EXISTS idx_agent_runs_conversation
                    ON agent_runs(conversation_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS agent_events (
                    run_id TEXT NOT NULL, seq INTEGER NOT NULL, type TEXT NOT NULL,
                    payload TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, seq),
                    FOREIGN KEY(run_id) REFERENCES agent_runs(id)
                );
                CREATE TABLE IF NOT EXISTS agent_tool_calls (
                    run_id TEXT NOT NULL, call_id TEXT NOT NULL, turn INTEGER NOT NULL,
                    name TEXT NOT NULL, status TEXT NOT NULL, arguments_summary TEXT NOT NULL,
                    result_summary TEXT NOT NULL DEFAULT '', duration_ms INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, call_id),
                    FOREIGN KEY(run_id) REFERENCES agent_runs(id)
                );
                CREATE TABLE IF NOT EXISTS agent_checkpoints (
                    run_id TEXT NOT NULL, seq INTEGER NOT NULL, messages TEXT NOT NULL,
                    artifacts TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, seq),
                    FOREIGN KEY(run_id) REFERENCES agent_runs(id)
                );
            """)
            tool_call_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(agent_tool_calls)")
            }
            if "result_payload" not in tool_call_columns:
                conn.execute(
                    "ALTER TABLE agent_tool_calls "
                    "ADD COLUMN result_payload TEXT NOT NULL DEFAULT '{}'"
                )

    def create_run(self, conversation_id: str, device_id: str, user_message_id: int, protocol: str) -> AgentRun:
        detail = self.conversations.get(conversation_id)
        run_id, now = str(uuid.uuid4()), _now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO agent_runs (id,conversation_id,device_id,user_message_id,base_plan_version,status,current_phase,protocol,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, conversation_id, device_id, user_message_id, detail.current_plan_version,
                 RunStatus.queued.value, "queued", protocol, now, now),
            )
        return self.get_run(run_id)

    @staticmethod
    def _run(row: sqlite3.Row) -> AgentRun:
        return AgentRun(
            id=row["id"], conversation_id=row["conversation_id"],
            base_plan_version=row["base_plan_version"], status=row["status"], outcome=row["outcome"],
            current_phase=row["current_phase"], protocol=row["protocol"],
            model_turns=row["model_turns"], tool_call_count=row["tool_call_count"],
            last_event_seq=row["last_event_seq"] if "last_event_seq" in row.keys() else 0,
            cancel_requested=bool(row["cancel_requested"]), final_message=row["final_message"],
            artifacts=json.loads(row["artifacts"]), error_code=row["error_code"],
            error_message=row["error_message"], created_at=row["created_at"],
            updated_at=row["updated_at"], finished_at=row["finished_at"],
        )

    def get_run(self, run_id: str) -> AgentRun:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT r.*,COALESCE((SELECT MAX(e.seq) FROM agent_events e "
                "WHERE e.run_id=r.id),0) AS last_event_seq "
                "FROM agent_runs r WHERE r.id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return self._run(row)

    def latest_run(self, conversation_id: str) -> AgentRun | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT r.*,COALESCE((SELECT MAX(e.seq) FROM agent_events e "
                "WHERE e.run_id=r.id),0) AS last_event_seq FROM agent_runs r "
                "WHERE r.conversation_id=? ORDER BY r.created_at DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        return self._run(row) if row else None

    def device_id(self, run_id: str) -> str:
        with self._connection() as conn:
            row = conn.execute("SELECT device_id FROM agent_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return str(row["device_id"])

    def update_run(self, run_id: str, **values: Any) -> AgentRun:
        allowed = {
            "status", "outcome", "current_phase", "protocol", "model_turns", "tool_call_count",
            "cancel_requested", "artifacts", "final_message", "error_code", "error_message", "finished_at",
        }
        clean = {key: value for key, value in values.items() if key in allowed}
        if "status" in clean and isinstance(clean["status"], RunStatus):
            clean["status"] = clean["status"].value
        if "artifacts" in clean:
            clean["artifacts"] = json.dumps(clean["artifacts"], ensure_ascii=False, default=str)
        if "cancel_requested" in clean:
            clean["cancel_requested"] = int(bool(clean["cancel_requested"]))
        clean["updated_at"] = _now()
        if not clean:
            return self.get_run(run_id)
        assignments = ",".join(f"{key}=?" for key in clean)
        with self._connection() as conn:
            result = conn.execute(
                f"UPDATE agent_runs SET {assignments} WHERE id=?", (*clean.values(), run_id)
            )
            if result.rowcount == 0:
                raise RunNotFoundError(run_id)
        return self.get_run(run_id)

    def increment_tool_count(self, run_id: str) -> AgentRun:
        with self._connection() as conn:
            result = conn.execute(
                "UPDATE agent_runs SET tool_call_count=tool_call_count+1,updated_at=? WHERE id=?",
                (_now(), run_id),
            )
            if result.rowcount == 0:
                raise RunNotFoundError(run_id)
        return self.get_run(run_id)

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any] | None = None) -> AgentEvent:
        with self._event_lock, self._connection() as conn:
            exists = conn.execute("SELECT 1 FROM agent_runs WHERE id=?", (run_id,)).fetchone()
            if not exists:
                raise RunNotFoundError(run_id)
            seq = int(conn.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM agent_events WHERE run_id=?", (run_id,)
            ).fetchone()[0])
            now = _now()
            conn.execute(
                "INSERT INTO agent_events (run_id,seq,type,payload,created_at) VALUES (?,?,?,?,?)",
                (run_id, seq, event_type, json.dumps(payload or {}, ensure_ascii=False, default=str), now),
            )
        return AgentEvent(run_id=run_id, seq=seq, type=event_type, timestamp=now, payload=payload or {})

    def events_after(self, run_id: str, after: int = 0) -> list[AgentEvent]:
        self.get_run(run_id)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_events WHERE run_id=? AND seq>? ORDER BY seq", (run_id, after)
            ).fetchall()
        return [AgentEvent(run_id=row["run_id"], seq=row["seq"], type=row["type"],
                           timestamp=row["created_at"], payload=json.loads(row["payload"])) for row in rows]

    def start_tool_call(self, run_id: str, call_id: str, turn: int, name: str, arguments_summary: str) -> bool:
        now = _now()
        try:
            with self._connection() as conn:
                conn.execute(
                    "INSERT INTO agent_tool_calls (run_id,call_id,turn,name,status,arguments_summary,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, call_id, turn, name, "running", arguments_summary, now, now),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def finish_tool_call(self, run_id: str, call_id: str, status: str,
                         result: ToolExecutionResult | str, duration_ms: int,
                         error_code: str | None = None) -> None:
        if isinstance(result, ToolExecutionResult):
            result_summary = result.model_content
            result_payload = result.model_dump_json()
        else:
            result_summary = result
            result_payload = ToolExecutionResult(
                model_content=result,
                public_summary="工具调用失败。",
                degraded=True,
            ).model_dump_json()
        with self._connection() as conn:
            conn.execute(
                "UPDATE agent_tool_calls SET status=?,result_summary=?,result_payload=?,"
                "duration_ms=?,error_code=?,updated_at=? WHERE run_id=? AND call_id=?",
                (status, result_summary, result_payload, duration_ms, error_code,
                 _now(), run_id, call_id),
            )
            # Persist the complete artifact in the same transaction as the tool result.
            # A process crash can therefore never leave a completed tool call whose
            # plan/recommendation artifact only existed in Python memory.
            if status == "completed" and isinstance(result, ToolExecutionResult) \
                    and result.artifact_type and result.artifact_type != "finish":
                row = conn.execute(
                    "SELECT artifacts FROM agent_runs WHERE id=?", (run_id,)
                ).fetchone()
                if row is None:
                    raise RunNotFoundError(run_id)
                artifacts = json.loads(row["artifacts"])
                artifacts[result.artifact_type] = result.artifact
                conn.execute(
                    "UPDATE agent_runs SET artifacts=?,updated_at=? WHERE id=?",
                    (json.dumps(artifacts, ensure_ascii=False, default=str), _now(), run_id),
                )

    def cached_tool_result(self, run_id: str, call_id: str) -> ToolExecutionResult | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT result_summary,result_payload,status FROM agent_tool_calls "
                "WHERE run_id=? AND call_id=?",
                (run_id, call_id),
            ).fetchone()
        if not row or row["status"] != "completed":
            return None
        try:
            return ToolExecutionResult.model_validate_json(row["result_payload"])
        except (ValueError, TypeError):
            # Compatibility with databases created before result_payload existed.
            return ToolExecutionResult(
                model_content=row["result_summary"],
                public_summary="已复用此前工具结果。",
            )

    def checkpoint(self, run_id: str, messages: list[dict[str, Any]], artifacts: dict[str, Any]) -> None:
        with self._connection() as conn:
            seq = int(conn.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM agent_checkpoints WHERE run_id=?", (run_id,)
            ).fetchone()[0])
            conn.execute(
                "INSERT INTO agent_checkpoints (run_id,seq,messages,artifacts,created_at) VALUES (?,?,?,?,?)",
                (run_id, seq, json.dumps(messages, ensure_ascii=False, default=str),
                 json.dumps(artifacts, ensure_ascii=False, default=str), _now()),
            )

    def latest_checkpoint(self, run_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT messages,artifacts FROM agent_checkpoints WHERE run_id=? ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        return (json.loads(row["messages"]), json.loads(row["artifacts"])) if row else None

    def request_cancel(self, run_id: str) -> AgentRun:
        run = self.get_run(run_id)
        if run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed}:
            return run
        return self.update_run(run_id, status=RunStatus.cancel_requested, cancel_requested=True)

    def interrupt_stale_runs(self) -> int:
        now = _now()
        with self._connection() as conn:
            result = conn.execute(
                "UPDATE agent_runs SET status=?,current_phase=?,updated_at=? WHERE status IN (?,?)",
                (RunStatus.interrupted.value, "interrupted", now,
                 RunStatus.running.value, RunStatus.cancel_requested.value),
            )
        return result.rowcount

    def prepare_resume(self, run_id: str, *, rebuild_context: bool = False) -> AgentRun:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if rebuild_context:
                # Delete only after the conditional state transition succeeds.
                checkpoint_delete = True
            else:
                checkpoint_delete = False
            result = conn.execute(
                "UPDATE agent_runs SET status=?,current_phase=?,cancel_requested=0,"
                "error_code=NULL,error_message=NULL,finished_at=NULL,updated_at=? "
                "WHERE id=? AND status IN (?,?,?)",
                (RunStatus.queued.value, "queued", _now(), run_id,
                 RunStatus.interrupted.value, RunStatus.failed.value,
                 RunStatus.waiting_input.value),
            )
            if result.rowcount != 1:
                raise ValueError("RUN_NOT_RESUMABLE")
            if checkpoint_delete:
                conn.execute("DELETE FROM agent_checkpoints WHERE run_id=?", (run_id,))
        return self.get_run(run_id)

    def delete_conversation_runs(self, conversation_id: str) -> None:
        with self._connection() as conn:
            run_ids = [row[0] for row in conn.execute(
                "SELECT id FROM agent_runs WHERE conversation_id=?", (conversation_id,)
            ).fetchall()]
            for run_id in run_ids:
                conn.execute("DELETE FROM agent_events WHERE run_id=?", (run_id,))
                conn.execute("DELETE FROM agent_tool_calls WHERE run_id=?", (run_id,))
                conn.execute("DELETE FROM agent_checkpoints WHERE run_id=?", (run_id,))
            conn.execute("DELETE FROM agent_runs WHERE conversation_id=?", (conversation_id,))
