"""SQLite-backed anonymous conversation storage and orchestration."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import get_settings
from ..models.schemas import ConversationDetail, ConversationMessage, ConversationSummary, MemoryItem, TripPlan, TripRequest


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationNotFoundError(ValueError):
    pass


class ConversationAccessError(ConversationNotFoundError):
    """Deliberately indistinguishable from a missing capability."""


class ConversationService:
    """Keeps durable raw history while passing a compact context to the model."""

    SUMMARY_AFTER_MESSAGES = 20
    RECENT_MESSAGE_LIMIT = 12

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or get_settings().conversation_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._summary_locks: dict[str, threading.Lock] = {}
        self._summary_locks_guard = threading.Lock()
        self._initialize()

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def health(self) -> dict[str, Any]:
        """Check durable storage without exposing its filesystem location."""
        try:
            with self._connection() as connection:
                connection.execute("SELECT 1").fetchone()
                version = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
                ).fetchone()[0]
                journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            return {
                "status": "ready",
                "schema_version": int(version),
                "journal_mode": str(journal_mode).lower(),
            }
        except sqlite3.Error as exc:
            return {"status": "unavailable", "error": type(exc).__name__}

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY, description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
                    owner_device_id TEXT,
                    current_plan TEXT, current_plan_version INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
                    plan_version INTEGER, created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                CREATE TABLE IF NOT EXISTS plan_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    version INTEGER NOT NULL, plan TEXT NOT NULL, change_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL, UNIQUE(conversation_id, version)
                );
                CREATE TABLE IF NOT EXISTS device_memories (
                    id TEXT PRIMARY KEY, device_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                    category TEXT NOT NULL, source_message_id INTEGER, updated_at TEXT NOT NULL,
                    UNIQUE(device_id, key)
                );
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    id TEXT PRIMARY KEY, conversation_id TEXT, title TEXT NOT NULL, scope TEXT NOT NULL,
                    city TEXT, source_url TEXT, license TEXT NOT NULL, content_hash TEXT NOT NULL,
                    storage_path TEXT, updated_at TEXT NOT NULL, expiry_at TEXT, chunk_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT NOT NULL, subject_id TEXT NOT NULL,
                    detail TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS data_sync_runs (
                    id TEXT PRIMARY KEY, source_dataset TEXT NOT NULL, dataset_revision TEXT,
                    status TEXT NOT NULL, record_count INTEGER NOT NULL DEFAULT 0,
                    manifest TEXT NOT NULL DEFAULT '{}', started_at TEXT NOT NULL, finished_at TEXT
                );
                CREATE TABLE IF NOT EXISTS trajectory_profiles (
                    document_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    features TEXT NOT NULL,
                    quality TEXT NOT NULL,
                    source_queries TEXT NOT NULL DEFAULT '[]',
                    source_lists TEXT NOT NULL DEFAULT '[]',
                    facet_hash TEXT NOT NULL,
                    profile_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES knowledge_documents(id) ON DELETE CASCADE
                );
            """)
            # Lightweight numbered migrations are deliberately additive so existing
            # anonymous conversations and indexed documents remain readable.
            existing = {
                row[1] for row in conn.execute("PRAGMA table_info(knowledge_documents)")
            }
            conversation_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(conversations)")
            }
            if "owner_device_id" not in conversation_columns:
                conn.execute("ALTER TABLE conversations ADD COLUMN owner_device_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated "
                "ON conversations(owner_device_id, updated_at DESC)"
            )
            additions = {
                "external_id": "TEXT",
                "source_dataset": "TEXT",
                "record_type": "TEXT",
                "source_urls": "TEXT NOT NULL DEFAULT '[]'",
                "rights_status": "TEXT NOT NULL DEFAULT 'verified'",
                "published_at": "TEXT",
                "verified_at": "TEXT",
                "dataset_revision": "TEXT",
                "metadata_hash": "TEXT",
            }
            for column, declaration in additions.items():
                if column not in existing:
                    conn.execute(
                        f"ALTER TABLE knowledge_documents ADD COLUMN {column} {declaration}"
                    )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_knowledge_external "
                "ON knowledge_documents(source_dataset, external_id) "
                "WHERE source_dataset IS NOT NULL AND external_id IS NOT NULL"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_knowledge_scope_city "
                "ON knowledge_documents(scope, city)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trajectory_quality "
                "ON trajectory_profiles(quality)"
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version,description,applied_at) "
                "VALUES (1,?,?)",
                ("baseline conversation, knowledge and harness schema", _now()),
            )

    def create(self, device_id: str | None = None) -> ConversationDetail:
        conversation_id, now = str(uuid.uuid4()), _now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO conversations (id,title,owner_device_id,created_at,updated_at) "
                "VALUES (?,?,?,?,?)",
                (conversation_id, "新的旅行对话", device_id, now, now),
            )
        return self.get(conversation_id)

    def list(self, device_id: str | None = None) -> list[ConversationSummary]:
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT c.id,c.title,c.updated_at,COUNT(m.id) AS message_count
                FROM conversations c LEFT JOIN messages m ON c.id=m.conversation_id
                WHERE (? IS NULL AND c.owner_device_id IS NULL) OR c.owner_device_id=?
                GROUP BY c.id ORDER BY c.updated_at DESC LIMIT 50
            """, (device_id, device_id)).fetchall()
        return [ConversationSummary(**dict(row)) for row in rows]

    def authorize(self, conversation_id: str, device_id: str) -> None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT owner_device_id FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
        if row is None or row["owner_device_id"] != device_id:
            raise ConversationAccessError(conversation_id)

    def claim_legacy(self, conversation_id: str, device_id: str) -> bool:
        """Offline migration hook; never exposed as an HTTP endpoint."""
        with self._connection() as conn:
            result = conn.execute(
                "UPDATE conversations SET owner_device_id=?,updated_at=? "
                "WHERE id=? AND owner_device_id IS NULL",
                (device_id, _now(), conversation_id),
            )
        return result.rowcount == 1

    def delete(self, conversation_id: str) -> None:
        with self._connection() as conn:
            if not conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
                raise ConversationNotFoundError(conversation_id)
            conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            conn.execute("DELETE FROM plan_versions WHERE conversation_id=?", (conversation_id,))
            conn.execute("DELETE FROM knowledge_documents WHERE conversation_id=?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))

    def get(self, conversation_id: str) -> ConversationDetail:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            messages = conn.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,)).fetchall()
        if row is None:
            raise ConversationNotFoundError(conversation_id)
        plan = TripPlan.model_validate_json(row["current_plan"]) if row["current_plan"] else None
        return ConversationDetail(
            id=row["id"], title=row["title"], summary=row["summary"],
            messages=[self._message(item) for item in messages], current_plan=plan,
            current_plan_version=row["current_plan_version"],
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> ConversationMessage:
        return ConversationMessage(id=row["id"], role=row["role"], content=row["content"], created_at=row["created_at"], plan_version=row["plan_version"], metadata=json.loads(row["metadata"]))

    def add_message(self, conversation_id: str, role: str, content: str, *, metadata: dict[str, Any] | None = None, plan_version: int | None = None) -> ConversationMessage:
        now = _now()
        with self._connection() as conn:
            if not conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
                raise ConversationNotFoundError(conversation_id)
            result = conn.execute("INSERT INTO messages (conversation_id,role,content,metadata,plan_version,created_at) VALUES (?,?,?,?,?,?)", (conversation_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), plan_version, now))
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conversation_id))
            row = conn.execute("SELECT * FROM messages WHERE id=?", (result.lastrowid,)).fetchone()
        return self._message(row)

    def context(self, conversation_id: str, *, include_plan: bool = True) -> tuple[ConversationDetail, list[dict[str, str]]]:
        detail = self.get(conversation_id)
        recent = detail.messages[-self.RECENT_MESSAGE_LIMIT:]
        context: list[dict[str, str]] = []
        if detail.summary:
            context.append({"role": "system", "content": f"此前对话摘要：{detail.summary}"})
        if detail.current_plan and include_plan:
            context.append({"role": "system", "content": "当前旅行计划（JSON）：" + detail.current_plan.model_dump_json()})
        context.extend({"role": message.role, "content": message.content} for message in recent if message.role in {"user", "assistant"})
        return detail, context

    def update_title(self, conversation_id: str, title: str) -> None:
        with self._connection() as conn:
            conn.execute("UPDATE conversations SET title=?,updated_at=? WHERE id=?", (title[:60], _now(), conversation_id))

    def save_plan(self, conversation_id: str, plan: TripPlan, change_summary: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT current_plan_version FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            if row is None:
                raise ConversationNotFoundError(conversation_id)
            version = row["current_plan_version"] + 1
            now = _now()
            serialized = plan.model_dump_json()
            conn.execute("INSERT INTO plan_versions (conversation_id,version,plan,change_summary,created_at) VALUES (?,?,?,?,?)", (conversation_id, version, serialized, change_summary, now))
            conn.execute("UPDATE conversations SET current_plan=?,current_plan_version=?,title=?,updated_at=? WHERE id=?", (serialized, version, f"{plan.city} · {plan.start_date}", now, conversation_id))
        return version

    def save_plan_if_version(self, conversation_id: str, plan: TripPlan, change_summary: str,
                             expected_version: int) -> int:
        """Atomically save a Harness artifact only if its base plan is still current."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT current_plan_version FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if row is None:
                raise ConversationNotFoundError(conversation_id)
            if int(row["current_plan_version"]) != int(expected_version):
                raise ValueError("PLAN_VERSION_CONFLICT")
            version = expected_version + 1
            now, serialized = _now(), plan.model_dump_json()
            conn.execute(
                "INSERT INTO plan_versions (conversation_id,version,plan,change_summary,created_at) VALUES (?,?,?,?,?)",
                (conversation_id, version, serialized, change_summary, now),
            )
            conn.execute(
                "UPDATE conversations SET current_plan=?,current_plan_version=?,title=?,updated_at=? WHERE id=?",
                (serialized, version, f"{plan.city} · {plan.start_date}", now, conversation_id),
            )
        return version

    def maybe_summarize(self, conversation_id: str, llm: Any) -> None:
        with self._summary_locks_guard:
            lock = self._summary_locks.setdefault(conversation_id, threading.Lock())
        if not lock.acquire(blocking=False):
            return
        try:
            detail = self.get(conversation_id)
            if len(detail.messages) < self.SUMMARY_AFTER_MESSAGES or len(detail.messages) % 10:
                return
            older = detail.messages[:-self.RECENT_MESSAGE_LIMIT]
            if not older:
                return
            transcript = "\n".join(f"{item.role}: {item.content}" for item in older)
            try:
                summary = llm.complete([{"role": "system", "content": "请将以下旅行对话压缩为简洁、准确的中文记忆。保留目的地、日期、偏好、限制、已确认决定和未决问题；不要编造信息。"}, {"role": "user", "content": transcript}])
            except Exception:
                summary = transcript[-3000:]
            with self._connection() as conn:
                conn.execute("UPDATE conversations SET summary=?,updated_at=? WHERE id=?", (summary[:6000], _now(), conversation_id))
        finally:
            lock.release()

    def memories(self, device_id: str) -> list[MemoryItem]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM device_memories WHERE device_id=? ORDER BY updated_at DESC", (device_id,)).fetchall()
        return [MemoryItem(id=row["id"], key=row["key"], value=row["value"], category=row["category"], source_message_id=row["source_message_id"], updated_at=row["updated_at"]) for row in rows]

    def upsert_memory(self, device_id: str, key: str, value: str, category: str, source_message_id: int | None = None) -> MemoryItem:
        now = _now()
        with self._connection() as conn:
            row = conn.execute("SELECT id FROM device_memories WHERE device_id=? AND key=?", (device_id, key)).fetchone()
            item_id = row["id"] if row else str(uuid.uuid4())
            conn.execute("INSERT INTO device_memories (id,device_id,key,value,category,source_message_id,updated_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT(device_id,key) DO UPDATE SET value=excluded.value,category=excluded.category,source_message_id=excluded.source_message_id,updated_at=excluded.updated_at", (item_id, device_id, key, value, category, source_message_id, now))
            conn.execute("INSERT INTO audit_events (action,subject_id,detail,created_at) VALUES (?,?,?,?)", ("memory_upsert", item_id, key, now))
        return MemoryItem(id=item_id, key=key, value=value, category=category, source_message_id=source_message_id, updated_at=now)

    def delete_memory(self, device_id: str, memory_id: str | None = None) -> None:
        with self._connection() as conn:
            if memory_id:
                conn.execute("DELETE FROM device_memories WHERE device_id=? AND id=?", (device_id, memory_id))
            else:
                conn.execute("DELETE FROM device_memories WHERE device_id=?", (device_id,))


_conversation_service: ConversationService | None = None


def get_conversation_service() -> ConversationService:
    global _conversation_service
    if _conversation_service is None:
        _conversation_service = ConversationService()
    return _conversation_service
