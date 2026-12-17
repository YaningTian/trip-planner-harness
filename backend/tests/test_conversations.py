from pathlib import Path

from app.models.schemas import TripPlan
import pytest

from app.services.conversation_service import ConversationAccessError, ConversationService


def _plan() -> TripPlan:
    return TripPlan.model_validate({
        "city": "北京", "start_date": "2026-11-01", "end_date": "2026-11-01",
        "days": [{"date": "2026-11-01", "day_index": 0, "description": "游览", "transportation": "公共交通", "accommodation": "经济型酒店", "attractions": [], "meals": []}],
        "overall_suggestions": "提前预约",
    })


def test_conversation_persists_messages_and_plan_versions(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    conversation = store.create()
    store.add_message(conversation.id, "user", "我想去北京")
    version = store.save_plan(conversation.id, _plan(), "")
    store.add_message(conversation.id, "assistant", "已生成计划", plan_version=version)

    restored = store.get(conversation.id)
    assert restored.current_plan and restored.current_plan.city == "北京"
    assert restored.current_plan_version == 1
    assert [item.role for item in restored.messages] == ["user", "assistant"]
    assert store.list()[0].message_count == 2


def test_context_uses_summary_current_plan_and_recent_messages(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    conversation = store.create()
    store.save_plan(conversation.id, _plan(), "")
    for number in range(14):
        store.add_message(conversation.id, "user", f"消息 {number}")
    detail, context = store.context(conversation.id)
    assert detail.current_plan_version == 1
    assert any("当前旅行计划" in item["content"] for item in context)
    assert len([item for item in context if item["role"] == "user"]) == store.RECENT_MESSAGE_LIMIT


def test_summary_is_created_after_long_conversation(tmp_path: Path):
    class FakeLLM:
        def complete(self, _messages):
            return "北京三日游，偏好博物馆。"

    store = ConversationService(str(tmp_path / "conversation.db"))
    conversation = store.create()
    for number in range(20):
        store.add_message(conversation.id, "user", f"消息 {number}")
    store.maybe_summarize(conversation.id, FakeLLM())
    assert "北京三日游" in store.get(conversation.id).summary


def test_device_capability_filters_and_authorizes_conversations(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    first = store.create("device-first-123")
    second = store.create("device-second-456")

    assert [item.id for item in store.list("device-first-123")] == [first.id]
    assert [item.id for item in store.list("device-second-456")] == [second.id]
    store.authorize(first.id, "device-first-123")
    with pytest.raises(ConversationAccessError):
        store.authorize(first.id, "device-second-456")


def test_legacy_unowned_conversations_are_not_exposed_to_new_devices(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    legacy = store.create()
    assert store.list("device-first-123") == []
    assert store.list()[0].id == legacy.id
    assert store.claim_legacy(legacy.id, "device-first-123") is True
    assert store.claim_legacy(legacy.id, "device-second-456") is False
    assert store.list("device-first-123")[0].id == legacy.id


def test_sqlite_connections_enable_integrity_and_concurrency_pragmas(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    with store._connection() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] >= 1
    assert store.health() == {"status": "ready", "schema_version": 1, "journal_mode": "wal"}


def test_conversation_delete_removes_children_before_parent(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    conversation = store.create("device-first-123")
    store.add_message(conversation.id, "user", "删除测试")
    store.save_plan(conversation.id, _plan(), "初始版本")
    store.delete(conversation.id)
    with store._connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=?", (conversation.id,)
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM plan_versions WHERE conversation_id=?", (conversation.id,)
        ).fetchone()[0] == 0
