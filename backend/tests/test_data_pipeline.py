import json
import hashlib
import io
import tarfile
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, SparseVector, SparseVectorParams, VectorParams

from app.config import get_settings
from app.data_pipeline.normalizers import normalize_china_5a, normalize_tp_rag
from app.data_pipeline.storage import DataLayout, data_layout, validate_data_root
from app.data_pipeline.qdrant_migration import migrate_qdrant
from app.data_pipeline.qdrant_v4 import build_v4
from app.data_pipeline import qdrant_server
from app.data_pipeline.sync import _verify_checksum, load_sources, sync_source
from app.services.conversation_service import ConversationService
from app.services.rag_service import (
    CrossEncoderReranker, RAGService, RetrievalIntent, classify_retrieval_intent,
)
from app.services.trajectory_retrieval import (
    chinese_number, extract_trajectory_facets, infer_query_city, mmr_select, structured_match,
)


def layout_at(root: Path) -> DataLayout:
    return DataLayout(
        root=root,
        raw=root / "datasets/raw",
        normalized=root / "datasets/normalized",
        manifests=root / "datasets/manifests",
        models=root / "models",
        qdrant=root / "qdrant",
        evals=root / "evals",
        cache=root / "cache",
        downloads=root / "cache/downloads",
    ).create()


def test_large_data_root_must_be_on_disk():
    with pytest.raises(ValueError, match="/disk/yaningtian"):
        validate_data_root("/home/yaningtian/large-dataset")
    assert validate_data_root("/disk/yaningtian/trip-planner") == Path("/disk/yaningtian/trip-planner")


def test_tp_rag_requires_explicit_license_acceptance(tmp_path: Path):
    with pytest.raises(PermissionError, match="accept-unverified-license"):
        sync_source("tp-rag", layout_at(tmp_path), accept_unverified_license=False)


def test_source_manifest_pins_revisions_and_download_checksums(tmp_path: Path):
    sources = load_sources()
    assert sources["chinatravel"]["revision"] != "main"
    assert sources["chinatravel-sandbox"]["revision"] != "main"
    assert len(sources["tp-rag"]["data_sha256"]) == 64
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"travel")
    with pytest.raises(RuntimeError, match="SHA-256"):
        _verify_checksum(sample, "0" * 64)


def test_normalize_5a_preserves_source_and_coordinate_warning(tmp_path: Path):
    layout = layout_at(tmp_path)
    source = layout.raw / "china-5a-scenic-areas/data"
    source.mkdir(parents=True)
    (source / "china-5a-scenic-areas.json").write_text(json.dumps([{
        "slug": "palace-museum", "name_zh": "故宫博物院", "name_en": "Palace Museum",
        "province_zh": "北京市", "city_zh": "北京", "grade": "5A",
        "latitude": 39.9, "longitude": 116.4, "coordinate_source": "wikidata",
        "profile_url": "https://example.test/palace",
    }], ensure_ascii=False), encoding="utf-8")
    (layout.manifests / "china-5a-scenic-areas.lock.json").write_text(
        json.dumps({"resolved_revision": "abc"}), encoding="utf-8"
    )
    records = list(normalize_china_5a(layout))
    assert len(records) == 1
    assert records[0].external_id == "palace-museum"
    assert records[0].coordinates == {"latitude": 39.9, "longitude": 116.4}
    assert "不是边界" in records[0].content
    assert records[0].source_urls == ["https://example.test/palace"]


def test_trajectory_facets_parse_chinese_days_audience_and_multicity():
    route = {
        "第一天": [{"名称": "故宫博物院", "城市": "北京"}],
        "第二天": [{"名称": "天津之眼", "城市": "天津"}],
        "第三天": [{"名称": "五大道", "城市": "天津"}],
    }
    facets = extract_trajectory_facets("北京三日亲子历史文化游", route, "北京")
    assert chinese_number("二十一") == 21
    assert infer_query_city("成都历史文化旅游") == "成都"
    assert infer_query_city("北京三日游") == "北京"
    assert infer_query_city("贵阳旅游") == "贵阳"
    assert facets.travel_days == 3
    assert facets.audiences == ["亲子"]
    assert "历史文化" in facets.themes
    assert facets.cities == ["北京", "天津"]
    assert facets.poi_names == ["故宫博物院", "天津之眼", "五大道"]
    assert structured_match(facets, facets.as_payload()) == 1.0


def test_tp_normalizer_merges_duplicate_sources_and_promotes_clean(tmp_path: Path):
    layout = layout_at(tmp_path)
    root = layout.raw / "tp-rag/data"
    root.mkdir(parents=True)
    trajectory = {"第一天": [{"名称": "故宫", "城市": "北京"}]}
    (root / "data.json").write_text(json.dumps({
        "raw": {"query": "北京一日历史游", "trajectories": [trajectory]},
        "clean": {"query": "北京一日亲子游", "trajectories_clean": [trajectory]},
    }, ensure_ascii=False), encoding="utf-8")
    (layout.manifests / "tp-rag.lock.json").write_text(
        json.dumps({"resolved_revision": "abc"}), encoding="utf-8"
    )
    records = [item for item in normalize_tp_rag(layout) if item.record_type == "trajectory"]
    assert len(records) == 1
    metadata = records[0].metadata
    assert metadata["trajectory_quality"] == "clean"
    assert metadata["source_lists"] == ["trajectories", "trajectories_clean"]
    assert metadata["source_queries"] == ["北京一日历史游", "北京一日亲子游"]
    assert metadata["facets"]["city"] == "北京"


def test_trajectory_mmr_demotes_near_duplicate_routes():
    items = [
        (1.0, {"poi_names": ["故宫", "景山", "北海"]}),
        (0.99, {"poi_names": ["故宫", "景山", "北海"]}),
        (0.80, {"poi_names": ["长城", "十三陵"]}),
    ]
    selected = mmr_select(items, 2, lambda_value=0.75)
    assert selected[0] == items[0]
    assert selected[1] == items[2]


def test_v4_builder_copies_children_and_adds_stable_parent(tmp_path: Path):
    layout = layout_at(tmp_path)
    store = ConversationService(str(tmp_path / "conversations.db"))
    document_id = "00000000-0000-0000-0000-000000000001"
    with store._connection() as conn:
        conn.execute(
            "INSERT INTO knowledge_documents "
            "(id,title,scope,city,license,content_hash,updated_at,chunk_count,external_id,"
            "source_dataset,record_type,rights_status,source_urls) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (document_id, "北京一日游", "global", "错误旧城市", "UNVERIFIED", "hash",
             "2026-01-01T00:00:00Z", 1, "trajectory:one", "tp-rag", "trajectory",
             "unverified", "[]"),
        )
    normalized = layout.normalized / "tp-rag.jsonl"
    normalized.write_text(json.dumps({
        "external_id": "trajectory:one", "source_dataset": "tp-rag",
        "record_type": "trajectory", "city": "北京", "title": "北京一日游",
        "content": "历史参考路线", "source_urls": ["https://example.test/tp"],
        "license": "UNVERIFIED", "rights_status": "unverified",
        "dataset_revision": "abc", "metadata": {
            "facets": {"city": "北京", "travel_days": 1, "season": [], "holiday": [],
                       "audience": ["亲子"], "themes": ["历史文化"],
                       "poi_names": ["故宫"], "trajectory_cities": ["北京"]},
            "trajectory_quality": "clean", "parent_summary": "北京一日亲子历史路线",
            "source_queries": ["北京一日亲子游"], "source_lists": ["trajectories_clean"],
        },
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    client = QdrantClient(":memory:")
    client.create_collection(
        "v3", vectors_config={"dense": VectorParams(size=2, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    client.upsert("v3", points=[PointStruct(
        id="00000000-0000-0000-0000-000000000002",
        vector={"dense": [1.0, 0.0], "sparse": SparseVector(indices=[1], values=[1.0])},
        payload={"document_id": document_id, "scope": "global", "city": "错误旧城市",
                 "source_dataset": "tp-rag", "record_type": "trajectory", "content": "分块"},
    )])
    result = build_v4(
        layout, source_collection="v3", target_collection="v4", client=client,
        store=store, embedder=HybridEmbedder(), batch_size=1, parent_batch_size=1,
    )
    assert result["completed"] is True
    assert result["target_points"] == 2
    points, _ = client.scroll("v4", limit=10, with_payload=True)
    by_role = {point.payload["point_role"]: point for point in points}
    assert by_role["chunk"].payload["city"] == "北京"
    assert by_role["trajectory_parent"].payload["travel_days"] == 1
    assert by_role["trajectory_parent"].payload["trajectory_quality"] == "clean"
    rag = RAGService(
        store, HybridEmbedder(), client, Reranker(), collection_name="v4"
    )
    sources = rag.search_tp_candidates("北京一日行程", "conversation", "北京")
    assert [source.document_id for source in sources] == [document_id]
    changed = json.loads(normalized.read_text(encoding="utf-8"))
    changed["metadata"]["facets"]["city"] = "上海"
    changed["metadata"]["facets"]["trajectory_cities"] = ["上海"]
    changed["metadata"]["parent_summary"] = "上海一日亲子历史路线"
    normalized.write_text(json.dumps(changed, ensure_ascii=False) + "\n", encoding="utf-8")
    incremental_embedder = CountingEmbedder()
    refreshed = build_v4(
        layout, source_collection="v3", target_collection="v4", client=client,
        store=store, embedder=incremental_embedder, batch_size=1, parent_batch_size=1,
    )
    assert refreshed["refreshed_parent_points"] == 1
    assert incremental_embedder.calls == 1
    points, _ = client.scroll("v4", limit=10, with_payload=True)
    parent = next(point for point in points if point.payload["point_role"] == "trajectory_parent")
    assert parent.payload["city"] == "上海"


class HybridEmbedder:
    def encode(self, texts):
        return [[1.0, 0.0] for _ in texts], [{1: 1.0} for _ in texts]


class Reranker:
    def rerank(self, query, texts):
        return [0.9 for _ in texts]


class CountingEmbedder(HybridEmbedder):
    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return super().encode(texts)


def test_dataset_import_is_idempotent_and_returns_license_metadata(tmp_path: Path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_collection", "travel_knowledge_v2_test")
    monkeypatch.setattr(settings, "rag_min_rerank_score", 0.35)
    store = ConversationService(str(tmp_path / "conversations.db"))
    rag = RAGService(store, HybridEmbedder(), QdrantClient(":memory:"), Reranker())
    arguments = dict(
        title="故宫参观提示", content="# 故宫\n需要提前预约，实际规则出行前复核。",
        scope="global", city="北京", license="CC-BY-SA-4.0",
        source_url="https://example.test/guide", source_urls=["https://example.test/guide"],
        external_id="forbidden-city", source_dataset="china-travel-kit",
        record_type="attraction", rights_status="verified", dataset_revision="abc",
    )
    first = rag.import_document(**arguments)
    second = rag.import_document(**arguments)
    assert first.id == second.id
    assert len(rag.list_documents(scope="global")) == 1
    sources = rag.search("北京故宫预约", "conversation", "北京")
    assert sources[0].source_dataset == "china-travel-kit"
    assert sources[0].license == "CC-BY-SA-4.0"
    assert sources[0].source_urls == ["https://example.test/guide"]


def test_new_dataset_documents_are_bulk_upserted(tmp_path: Path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_collection", "travel_knowledge_bulk_test")
    store = ConversationService(str(tmp_path / "conversations.db"))
    rag = RAGService(store, HybridEmbedder(), QdrantClient(":memory:"), Reranker())
    base = {
        "content": "需要提前预约。", "license": "CC-BY-SA-4.0", "city": "北京",
        "source_urls": ["https://example.test"], "source_dataset": "test-set",
        "record_type": "guide", "rights_status": "verified", "dataset_revision": "abc",
        "chunks": ["需要提前预约。"], "dense_vectors": [[1.0, 0.0]],
        "sparse_vectors": [{1: 1.0}],
    }
    count = rag.import_new_documents_batch([
        {**base, "external_id": "one", "title": "资料一"},
        {**base, "external_id": "two", "title": "资料二"},
    ])
    assert count == 2
    assert len(rag.list_documents(scope="global")) == 2


def test_retrieval_intent_isolates_trajectories_and_private_documents(tmp_path: Path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_collection", "intent-routing")
    monkeypatch.setattr(settings, "rag_min_rerank_score", 0.1)
    store = ConversationService(str(tmp_path / "conversations.db"))
    rag = RAGService(store, HybridEmbedder(), QdrantClient(":memory:"), Reranker())
    shared = dict(scope="global", city="北京", license="CC-BY-SA-4.0")
    rag.import_document(title="故宫预约", content="故宫需要提前预约，并在出行前核对官方规则。", external_id="guide", source_dataset="china-travel-kit", record_type="attraction", rights_status="verified", **shared)
    rag.import_document(title="北京路线", content="这是历史路线参考，不代表当前开放情况。", external_id="trajectory:one", source_dataset="tp-rag", record_type="trajectory", rights_status="unverified", **shared)
    rag.import_document(title="故宫", content="故宫景点历史文化背景参考资料。", external_id="poi:one", source_dataset="tp-rag", record_type="poi", rights_status="unverified", **shared)
    rag.import_document(title="我的附件", content="这是用户自己的景点预约笔记和行前提醒。", scope="conversation", conversation_id="mine", license="用户上传")
    rules = rag.search("故宫预约规则", "mine", "北京", RetrievalIntent.RULES)
    assert {item.title for item in rules} == {"故宫预约", "我的附件"}
    assert all(item.title != "北京路线" for item in rules)
    assert "我的附件" not in {item.title for item in rag.search("故宫预约规则", "other", "北京")}
    planning = rag.search("北京三日行程规划", "other", "北京", RetrievalIntent.PLANNING)
    assert "北京路线" in {item.title for item in planning}
    assert rag.search("北京今天天气", "mine", "北京") == []
    assert classify_retrieval_intent("景区预约注意事项") is RetrievalIntent.RULES
    assert classify_retrieval_intent("规划北京三日路线") is RetrievalIntent.PLANNING
    assert classify_retrieval_intent("从故宫导航到酒店") is RetrievalIntent.LIVE


def test_metadata_only_update_does_not_reembed(tmp_path: Path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "qdrant_collection", "metadata-refresh")
    embedder = CountingEmbedder()
    store = ConversationService(str(tmp_path / "conversations.db"))
    rag = RAGService(store, embedder, QdrantClient(":memory:"), Reranker())
    base = dict(
        title="故宫提示", content="故宫需要提前预约，并在出行前核对官方规则。", scope="global", city="北京",
        license="CC-BY-SA-4.0", external_id="palace", source_dataset="guide-set",
        record_type="attraction", rights_status="verified",
    )
    rag.import_document(source_urls=["https://old.example"], **base)
    assert embedder.calls == 1
    updated = rag.import_document(source_urls=["https://new.example"], **base)
    assert embedder.calls == 1
    assert updated.source_urls == ["https://new.example"]


def test_cross_encoder_requests_normalized_scores():
    calls = []

    class Model:
        def compute_score(self, pairs, **kwargs):
            calls.append((pairs, kwargs))
            return [0.75]

    reranker = CrossEncoderReranker()
    reranker._model = Model()
    assert reranker.rerank("预约", ["景区需要预约"]) == [0.75]
    assert calls[0][1] == {"normalize": True}


def test_qdrant_migration_is_resumable_and_enriches_tp_rag(tmp_path: Path):
    layout = layout_at(tmp_path)
    source, target = QdrantClient(":memory:"), QdrantClient(":memory:")
    store = ConversationService(str(tmp_path / "conversations.db"))
    with store._connection() as conn:
        conn.execute(
            "INSERT INTO knowledge_documents "
            "(id,title,scope,city,license,content_hash,updated_at,chunk_count,"
            "source_dataset,record_type,rights_status,source_urls) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("doc", "历史路线", "global", "北京", "unknown", "hash", "2026-01-01T00:00:00Z",
             1, "tp-rag", "trajectory", "unverified", "[]"),
        )
    source.create_collection(
        "old", vectors_config={"dense": VectorParams(size=2, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    source.upsert("old", points=[PointStruct(
        id="d9fca7a7-b79d-4d6d-93f8-33c2fdff11eb",
        vector={"dense": [1.0, 0.0], "sparse": SparseVector(indices=[1], values=[1.0])},
        payload={"document_id": "doc", "scope": "global", "city": "北京",
                 "source_dataset": "tp-rag", "record_type": "trajectory",
                 "rights_status": "unverified", "content": "历史路线"},
    )])
    result = migrate_qdrant(
        layout, source_collection="old", target_url="http://127.0.0.1:6333",
        target_collection="new", alias="current", batch_size=1,
        source_client=source, target_client=target,
        store=store,
    )
    assert result["source_points"] == result["target_points"] == 1
    records, _ = target.scroll("new", limit=10, with_payload=True)
    assert records[0].payload["source_urls"]
    assert "许可未确认" in records[0].payload["reference_notice"]
    assert {item.alias_name for item in target.get_aliases().aliases} == {"current"}


def test_qdrant_binary_install_verifies_checksum_and_local_bind(tmp_path: Path, monkeypatch):
    layout = layout_at(tmp_path)
    archive = tmp_path / "qdrant.tar.gz"
    payload = b"#!/bin/sh\nexit 0\n"
    with tarfile.open(archive, "w:gz") as bundle:
        info = tarfile.TarInfo("qdrant")
        info.size = len(payload)
        info.mode = 0o755
        bundle.addfile(info, io.BytesIO(payload))
    monkeypatch.setattr(qdrant_server, "QDRANT_URL", archive.as_uri())
    monkeypatch.setattr(qdrant_server, "QDRANT_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    result = qdrant_server.install_qdrant(layout)
    assert Path(result["binary"]).exists()
    assert "host: 127.0.0.1" in Path(result["config"]).read_text()
    assert "Restart=on-failure" in Path(result["unit"]).read_text()
