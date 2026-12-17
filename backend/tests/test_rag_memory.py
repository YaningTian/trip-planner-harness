from pathlib import Path

from app.services.conversation_service import ConversationService
from app.services.memory_service import MemoryService
from app.services.rag_service import _model_cache_dir, chunk_markdown, is_live_query, planning_knowledge_query


def test_markdown_chunking_keeps_content_and_bounds_chunk_size():
    text = "# 北京预约\n" + "故宫需要提前预约。" * 180
    chunks = chunk_markdown(text, size=120, overlap=20)
    assert len(chunks) > 2
    assert all(20 <= len(chunk) <= 140 for chunk in chunks)
    assert "预约" in "".join(chunks)


def test_live_queries_never_use_rag():
    assert is_live_query("北京明天天气怎么样")
    assert is_live_query("帮我查附近酒店房价")
    assert not is_live_query("故宫预约规则是什么")


def test_planning_query_keeps_live_facts_out_of_rag_route():
    query = planning_knowledge_query("北京", ["博物馆"], "想了解预约规则")
    assert "北京" in query and "博物馆" in query
    assert not is_live_query(query)


def test_model_cache_dir_is_created_from_configuration(tmp_path: Path, monkeypatch):
    target = tmp_path / "models" / "huggingface"

    class Settings:
        rag_model_cache_dir = str(target)

    monkeypatch.setattr("app.services.rag_service.get_settings", lambda: Settings())
    assert _model_cache_dir() == str(target)
    assert target.is_dir()


def test_qdrant_scope_filter_never_returns_another_conversation_document(tmp_path: Path):
    from qdrant_client import QdrantClient
    from app.services.rag_service import RAGService

    class Embedder:
        def embed(self, texts): return [[float(len(text)), 1.0] for text in texts]
    class Reranker:
        def rerank(self, _query, texts): return [float(len(text)) for text in texts]

    store = ConversationService(str(tmp_path / "conversation.db"))
    first, second = store.create(), store.create()
    service = RAGService(store, Embedder(), QdrantClient(":memory:"), Reranker())
    private = service.import_document(title="私有攻略", content="# 私有\n第一位用户的秘密行程说明。", scope="conversation", license="private", conversation_id=first.id)
    assert service.search("秘密行程", second.id) == []
    assert service.search("秘密行程", first.id)[0].document_id == private.id


def test_device_memory_replaces_latest_explicit_preference_and_can_be_forgotten(tmp_path: Path):
    store = ConversationService(str(tmp_path / "conversation.db"))
    memories = MemoryService(store)
    device_id = "device-test-123"
    memories.extract(device_id, "我喜欢博物馆")
    memories.extract(device_id, "我喜欢美食")
    items = store.memories(device_id)
    assert len(items) == 1
    assert "美食" in items[0].value
    store.delete_memory(device_id, items[0].id)
    assert store.memories(device_id) == []
