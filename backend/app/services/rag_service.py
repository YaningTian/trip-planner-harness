"""Source-traceable RAG for stable travel knowledge.

Live POI, weather, hotel and route requests intentionally never enter this service.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import gc
import warnings
import uuid
from enum import Enum
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from ..config import get_settings
from ..models.schemas import KnowledgeDocument, KnowledgeSource
from .conversation_service import ConversationService, get_conversation_service
from .trajectory_retrieval import (
    extract_trajectory_facets, mmr_select, structured_match,
)


LIVE_PATTERNS = ("天气", "温度", "下雨", "酒店", "房价", "导航", "怎么走", "拥堵", "营业", "实时", "poi")
RULE_PATTERNS = ("预约", "规则", "须知", "注意事项", "开放时间", "限流", "门票政策", "安全", "无障碍")
ENTITY_PATTERNS = ("位于", "哪个城市", "等级景区", "是什么景区", "地址", "景点介绍")
PLANNING_PATTERNS = ("行程", "攻略", "几日游", "路线参考", "怎么安排", "规划")
TP_RAG_SOURCE_URLS = (
    "https://github.com/usail-hkust/TP-RAG/tree/417431c045e5c5fe486ead101c02ce3fc0dacf61",
    "https://github.com/usail-hkust/TP-RAG",
)
TP_RAG_NOTICE = "TP-RAG 许可未确认，仅作历史行程参考，不代表官方或实时事实。"


def city_filter_values(city: str | None) -> list[str]:
    """Return stable variants for common mainland city labels."""
    if not city:
        return ["__global__"]
    value = city.strip()
    variants = {value, "__global__"}
    if value.endswith("市") and len(value) > 1:
        variants.add(value[:-1])
    elif not value.endswith(("州", "盟", "地区", "自治县", "特别行政区")):
        variants.add(f"{value}市")
    return sorted(variants)


class RetrievalIntent(str, Enum):
    RULES = "rules"
    ENTITY = "entity"
    PLANNING = "planning"
    GENERAL = "general"
    LIVE = "live"


def _model_cache_dir() -> str | None:
    """Return a writable model cache, creating it only when RAG first loads a model."""
    configured = get_settings().rag_model_cache_dir.strip()
    if not configured:
        return None
    path = Path(configured).expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"RAG 模型缓存目录不可创建：{path}") from exc
    if not path.is_dir() or not os.access(path, os.W_OK):
        raise RuntimeError(f"RAG 模型缓存路径不是有效目录：{path}")
    return str(path)


def _model_devices(gpu_limit: int | None = None) -> str | list[str]:
    """Choose at most four CUDA devices, with a safe CPU fallback.

    FlagEmbedding otherwise auto-discovers every GPU and starts one worker per
    device, which is unfriendly on a shared machine.  Keep the hard upper bound
    here as well as in the launch command so library defaults cannot bypass it.
    """
    requested = get_settings().rag_online_gpus if gpu_limit is None else gpu_limit
    configured = max(0, min(int(requested), int(get_settings().rag_max_gpus), 4))
    if configured == 0:
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        count = min(torch.cuda.device_count(), configured)
    except (ImportError, RuntimeError):
        return "cpu"
    return [f"cuda:{index}" for index in range(count)] if count else "cpu"


def _is_cuda_oom(exc: Exception) -> bool:
    text = str(exc).casefold()
    return "cuda" in text and ("out of memory" in text or "cublas_status_alloc_failed" in text)


def _release_cuda_model(model: Any) -> None:
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass


def is_live_query(text: str) -> bool:
    return any(item in text.lower() for item in LIVE_PATTERNS)


def classify_retrieval_intent(text: str) -> RetrievalIntent:
    lowered = text.lower()
    if is_live_query(lowered):
        return RetrievalIntent.LIVE
    if any(item in lowered for item in RULE_PATTERNS):
        return RetrievalIntent.RULES
    if any(item in lowered for item in ENTITY_PATTERNS):
        return RetrievalIntent.ENTITY
    if any(item in lowered for item in PLANNING_PATTERNS):
        return RetrievalIntent.PLANNING
    return RetrievalIntent.GENERAL


def planning_knowledge_query(
    city: str, preferences: list[str], free_text: str = ""
) -> str:
    """Build a stable-knowledge query that intentionally excludes live facts."""
    return " ".join(
        part
        for part in [
            city,
            "旅行攻略 预约 行前须知 文化背景 季节建议",
            " ".join(preferences),
            free_text,
        ]
        if part
    )


def chunk_markdown(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split on headings first, then keep bounded overlapping Chinese-friendly chunks."""
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    sections = re.split(r"(?=^#{1,3}\s)", clean, flags=re.MULTILINE)
    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        while len(section) > size:
            boundary = max(section.rfind("。", 0, size), section.rfind("\n", 0, size), section.rfind("；", 0, size))
            boundary = boundary if boundary > size // 2 else size
            chunks.append(section[:boundary].strip())
            section = section[max(0, boundary - overlap):].strip()
        if section:
            chunks.append(section)
    return [chunk for chunk in chunks if len(chunk) >= 10]


class BGEEmbedder:
    """Lazy local BGE-M3 adapter; tests replace this adapter without model downloads."""
    def __init__(self, gpu_limit: int | None = None) -> None:
        self._model: Any = None
        self._devices: str | list[str] = "cpu"
        self._lock = threading.Lock()
        self._gpu_limit = gpu_limit

    def encode(self, texts: list[str]) -> tuple[list[list[float]], list[dict[int, float]]]:
        with self._lock:
            def load(devices: str | list[str]) -> Any:
                try:
                    from FlagEmbedding import BGEM3FlagModel
                except ImportError as exc:
                    raise RuntimeError("未安装 RAG 依赖，请执行 pip install -r requirements.txt。") from exc
                return BGEM3FlagModel(
                    get_settings().rag_embedding_model,
                    use_fp16=devices != "cpu",
                    devices=devices,
                    cache_dir=_model_cache_dir(),
                )
            if self._model is None:
                self._devices = _model_devices(self._gpu_limit)
                try:
                    self._model = load(self._devices)
                except Exception as exc:
                    if self._devices == "cpu" or not _is_cuda_oom(exc):
                        raise
                    warnings.warn("RAG embedding GPU memory is unavailable; retrying on CPU.")
                    self._devices = "cpu"
                    self._model = load("cpu")
            try:
                result = self._model.encode(
                    texts, batch_size=8, max_length=2048, return_sparse=True
                )
            except Exception as exc:
                if self._devices == "cpu" or not _is_cuda_oom(exc):
                    raise
                failed_model, self._model = self._model, None
                _release_cuda_model(failed_model)
                warnings.warn("RAG embedding GPU memory was exhausted; retrying on CPU.")
                self._devices = "cpu"
                self._model = load("cpu")
                result = self._model.encode(
                    texts, batch_size=8, max_length=2048, return_sparse=True
                )
        dense = [list(map(float, vector)) for vector in result["dense_vecs"]]
        lexical = result.get("lexical_weights") or [{} for _ in texts]
        sparse = [
            {int(index): float(weight) for index, weight in weights.items()}
            for weights in lexical
        ]
        return dense, sparse

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Backward-compatible dense embedding API used by tests and callers."""
        return self.encode(texts)[0]


class CrossEncoderReranker:
    """Lazy BGE cross-encoder reranker for the vector Top-20 candidates."""
    def __init__(self, gpu_limit: int | None = None) -> None:
        self._model: Any = None
        self._devices: str | list[str] = "cpu"
        self._lock = threading.Lock()
        self._gpu_limit = gpu_limit

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            def load(devices: str | list[str]) -> Any:
                from FlagEmbedding import FlagReranker
                return FlagReranker(
                    get_settings().rag_reranker_model,
                    use_fp16=devices != "cpu",
                    devices=devices,
                    cache_dir=_model_cache_dir(),
                )
            if self._model is None:
                self._devices = _model_devices(self._gpu_limit)
                try:
                    self._model = load(self._devices)
                except Exception as exc:
                    if self._devices == "cpu" or not _is_cuda_oom(exc):
                        raise
                    warnings.warn("RAG reranker GPU memory is unavailable; retrying on CPU.")
                    self._devices = "cpu"
                    self._model = load("cpu")
            # FlagReranker returns raw logits by default.  The configured threshold
            # is a probability in [0, 1], so normalize before applying it; comparing
            # raw (often negative) logits to 0.35 silently discarded valid results.
            try:
                scores = self._model.compute_score(
                    [[query, text] for text in texts], normalize=True
                )
            except Exception as exc:
                if self._devices == "cpu" or not _is_cuda_oom(exc):
                    raise
                failed_model, self._model = self._model, None
                _release_cuda_model(failed_model)
                warnings.warn("RAG reranker GPU memory was exhausted; retrying on CPU.")
                self._devices = "cpu"
                self._model = load("cpu")
                scores = self._model.compute_score(
                    [[query, text] for text in texts], normalize=True
                )
        if isinstance(scores, (int, float)):
            return [float(scores)]
        return [float(score) for score in scores]


class RAGService:
    def __init__(self, store: ConversationService | None = None, embedder: Any | None = None,
                 client: Any | None = None, reranker: Any | None = None,
                 collection_name: str | None = None,
                 planning_weights: dict[str, float] | None = None) -> None:
        self.store = store or get_conversation_service()
        self.embedder = embedder or BGEEmbedder()
        self.client = client
        self.reranker = reranker or CrossEncoderReranker()
        self.collection_name = collection_name or get_settings().qdrant_collection
        settings = get_settings()
        self.planning_weights = planning_weights or {
            "rrf": settings.rag_planning_rrf_weight,
            "reranker": settings.rag_planning_reranker_weight,
            "facets": settings.rag_planning_facet_weight,
            "quality": settings.rag_planning_quality_weight,
        }
        self.last_candidate_debug: dict[str, dict[str, float]] = {}

    def _client(self):
        if self.client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise RuntimeError("未安装 qdrant-client，请执行 pip install -r requirements.txt。") from exc
            settings = get_settings()
            self.client = (
                QdrantClient(
                    url=settings.qdrant_url, api_key=settings.qdrant_api_key or None,
                    trust_env=False,
                )
                if settings.qdrant_url else QdrantClient(path=settings.qdrant_path)
            )
        return self.client

    def health(self) -> dict[str, Any]:
        """Check Qdrant and the active alias without loading embedding models."""
        settings = get_settings()
        result: dict[str, Any] = {
            "status": "degraded",
            "collection": self.collection_name,
            "expected_collection": settings.qdrant_expected_collection,
            "points_count": 0,
            "message": "知识库暂不可用。",
        }
        try:
            client = self._client()
            if not client.collection_exists(self.collection_name):
                result["message"] = f"知识库集合 {self.collection_name} 不存在。"
                return result
            info = client.get_collection(self.collection_name)
            result["points_count"] = int(info.points_count or 0)
            aliases = getattr(client.get_aliases(), "aliases", [])
            target = next(
                (item.collection_name for item in aliases if item.alias_name == self.collection_name),
                None,
            )
            result["alias_target"] = target
            if (
                settings.qdrant_url
                and self.collection_name == "travel_knowledge_current"
                and target != settings.qdrant_expected_collection
            ):
                result["message"] = (
                    f"知识库别名应指向 {settings.qdrant_expected_collection}，当前为 {target or '未配置'}。"
                )
                return result
            if result["points_count"] <= 0:
                result["message"] = "知识库集合为空，请先完成索引。"
                return result
            result["status"] = "ready"
            result["message"] = "知识库连接正常。"
            return result
        except Exception:
            result["message"] = "无法连接本机 Qdrant，请启动 trip-planner-qdrant.service。"
            return result

    def _ensure_collection(self, dimension: int) -> bool:
        """Create a hybrid collection and report whether named vectors are enabled.

        Existing unnamed collections remain readable in dense-only compatibility mode.
        """
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams
        client, name = self._client(), self.collection_name
        if not client.collection_exists(name):
            client.create_collection(
                name,
                vectors_config={"dense": VectorParams(size=dimension, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams()},
            )
            return True
        vectors = client.get_collection(name).config.params.vectors
        return isinstance(vectors, dict) and "dense" in vectors

    def _embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[dict[int, float]]]:
        encode = getattr(self.embedder, "encode", None)
        if callable(encode):
            return encode(texts)
        return self.embedder.embed(texts), [{} for _ in texts]

    def _knowledge_source(self, point: Any, score: float) -> KnowledgeSource:
        payload = point.payload or {}
        return KnowledgeSource(
            document_id=str(payload["document_id"]), title=str(payload.get("title") or ""),
            source_url=payload.get("source_url"),
            source_urls=list(payload.get("source_urls") or []),
            source_dataset=payload.get("source_dataset"), record_type=payload.get("record_type"),
            license=payload.get("license"), rights_status=payload.get("rights_status"),
            reliability=(
                "private" if payload.get("scope") == "conversation"
                else "verified" if payload.get("rights_status") in {"verified", "verified_noncommercial"}
                else "unverified"
            ),
            reference_notice=payload.get("reference_notice") or (
                TP_RAG_NOTICE if payload.get("source_dataset") == "tp-rag" else None
            ),
            verified_at=payload.get("verified_at"), dataset_revision=payload.get("dataset_revision"),
            updated_at=str(payload.get("updated_at") or ""),
            excerpt=str(payload.get("content") or "")[:360], score=float(score),
        )

    def _hybrid_points(self, query: str, vector: list[float], sparse: dict[int, float],
                       conditions: list[Any], limit: int, city: str | None,
                       *, chunks_per_document: int = 3) -> list[Any]:
        from qdrant_client.models import (
            FieldCondition, Filter, Fusion, FusionQuery, MatchAny, Prefetch, SparseVector,
        )
        client = self._client()
        city_conditions = [
            FieldCondition(key="city", match=MatchAny(any=city_filter_values(city)))
        ] if city else []
        query_filter = Filter(must=[*conditions, *city_conditions])
        chunk_limit = max(50, limit * 5)
        vectors_config = client.get_collection(self.collection_name).config.params.vectors
        named = isinstance(vectors_config, dict) and "dense" in vectors_config
        if named:
            prefetch = [Prefetch(query=vector, using="dense", limit=chunk_limit)]
            if sparse:
                indices = sorted(sparse)
                prefetch.append(Prefetch(
                    query=SparseVector(indices=indices, values=[sparse[index] for index in indices]),
                    using="sparse", limit=chunk_limit,
                ))
            if len(prefetch) > 1:
                points = client.query_points(
                    self.collection_name, prefetch=prefetch,
                    query=FusionQuery(fusion=Fusion.RRF), query_filter=query_filter,
                    limit=chunk_limit, with_payload=True,
                ).points
            else:
                points = client.query_points(
                    self.collection_name, query=vector, using="dense",
                    query_filter=query_filter, limit=chunk_limit, with_payload=True,
                ).points
        else:
            points = client.query_points(
                self.collection_name, query=vector, query_filter=query_filter,
                limit=chunk_limit, with_payload=True,
            ).points
        selected: list[Any] = []
        admitted: set[str] = set()
        counts: dict[str, int] = {}
        for point in points:
            document_id = str((point.payload or {}).get("document_id") or point.id)
            if document_id not in admitted:
                if len(admitted) >= limit:
                    continue
                admitted.add(document_id)
            if counts.get(document_id, 0) >= chunks_per_document:
                continue
            counts[document_id] = counts.get(document_id, 0) + 1
            selected.append(point)
        return selected

    def _rerank_points(self, query: str, points: list[Any]) -> list[tuple[float, Any]]:
        if not points:
            return []
        try:
            scores = self.reranker.rerank(query, [
                f"{point.payload.get('title', '')}\n{point.payload.get('content', '')}"
                for point in points
            ])
        except Exception:
            scores = [float(point.score) for point in points]
        ranked: list[tuple[float, Any]] = []
        lowered = query.casefold()
        for rerank_score, point in zip(scores, points):
            score = (
                .55 * max(0.0, min(1.0, float(point.score)))
                + .45 * max(0.0, min(1.0, float(rerank_score)))
            )
            title = str(point.payload.get("title") or "").strip().casefold()
            if title and title in lowered:
                score = min(1.0, score + .35)
            if point.payload.get("source_list") == "poi_list_sorted_by_popularity":
                score = min(1.0, score + .10)
            ranked.append((score, point))
        ranked.sort(key=lambda item: item[0], reverse=True)
        unique: list[tuple[float, Any]] = []
        seen: set[str] = set()
        for score, point in ranked:
            document_id = str(point.payload.get("document_id"))
            if document_id in seen:
                continue
            seen.add(document_id)
            unique.append((score, point))
        return unique

    def _planning_candidates(self, query: str, conversation_id: str, city: str | None,
                             *, use_facets: bool = True, use_reranker: bool = True,
                             use_mmr: bool = True, allow_raw: bool = True,
                             use_parent: bool = True,
                             include_production_lanes: bool = True) -> dict[str, list[tuple[float, Any]]]:
        from qdrant_client.models import FieldCondition, MatchAny, MatchValue
        self.last_candidate_debug = {}
        dense, sparse_values = self._embed_documents([query])
        vector, sparse = dense[0], sparse_values[0]
        role_chunk = FieldCondition(key="point_role", match=MatchValue(value="chunk"))
        private = self._hybrid_points(query, vector, sparse, [
            role_chunk,
            FieldCondition(key="scope", match=MatchValue(value="conversation")),
            FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id)),
        ], 10, city, chunks_per_document=1) if include_production_lanes else []
        authoritative = self._hybrid_points(query, vector, sparse, [
            role_chunk,
            FieldCondition(key="scope", match=MatchValue(value="global")),
            FieldCondition(key="rights_status", match=MatchAny(any=["verified", "verified_noncommercial"])),
            FieldCondition(key="record_type", match=MatchAny(any=["attraction", "city_guide", "scenic_area", "guide"])),
        ], 20, city, chunks_per_document=1) if include_production_lanes else []
        poi = self._hybrid_points(query, vector, sparse, [
            role_chunk,
            FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
            FieldCondition(key="record_type", match=MatchValue(value="poi")),
        ], 30, city, chunks_per_document=1)
        if not use_parent:
            trajectory_chunks = self._hybrid_points(query, vector, sparse, [
                role_chunk,
                FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
                FieldCondition(key="record_type", match=MatchValue(value="trajectory")),
            ], 40, city)
            return {
                "private": self._rerank_points(query, private),
                "authoritative": self._rerank_points(query, authoritative),
                "poi": self._rerank_points(query, poi),
                "trajectory": (
                    self._rerank_points(query, trajectory_chunks)
                    if use_reranker else [(float(point.score), point) for point in trajectory_chunks]
                ),
                "parents": [],
            }
        query_facets = extract_trajectory_facets(query, city=city)
        base_parent = [
            FieldCondition(key="point_role", match=MatchValue(value="trajectory_parent")),
            FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
            FieldCondition(key="trajectory_quality", match=MatchValue(value="clean")),
        ]
        exact_conditions = list(base_parent)
        if use_facets and query_facets.travel_days is not None:
            exact_conditions.append(FieldCondition(
                key="travel_days", match=MatchValue(value=query_facets.travel_days)
            ))
        parents = self._hybrid_points(
            query, vector, sparse, exact_conditions,
            get_settings().rag_planning_parent_candidates, city, chunks_per_document=1
        )
        if use_facets and query_facets.travel_days is not None and len(parents) < 10:
            days = [day for day in (
                query_facets.travel_days - 1, query_facets.travel_days,
                query_facets.travel_days + 1,
            ) if day > 0]
            parents = self._hybrid_points(query, vector, sparse, [
                *base_parent,
                FieldCondition(key="travel_days", match=MatchAny(any=days)),
            ], get_settings().rag_planning_parent_candidates, city, chunks_per_document=1)
        if allow_raw and len(parents) < 15:
            parents.extend(self._hybrid_points(query, vector, sparse, [
                FieldCondition(key="point_role", match=MatchValue(value="trajectory_parent")),
                FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
                FieldCondition(key="trajectory_quality", match=MatchValue(value="raw")),
            ], 10, city, chunks_per_document=1))
        if parents:
            try:
                rerank = self.reranker.rerank(query, [
                    str(point.payload.get("content") or "") for point in parents
                ]) if use_reranker else [float(point.score) for point in parents]
            except Exception:
                rerank = [float(point.score) for point in parents]
            parent_ranked = []
            for point, rerank_score in zip(parents, rerank):
                facet_score = structured_match(query_facets, point.payload) if use_facets else .5
                quality_score = 1.0 if point.payload.get("trajectory_quality") == "clean" else .3
                components = {
                    "rrf": max(0.0, min(1.0, float(point.score))),
                    "reranker": max(0.0, min(1.0, float(rerank_score))),
                    "facets": facet_score, "quality": quality_score,
                }
                score = sum(
                    self.planning_weights[name] * value for name, value in components.items()
                )
                self.last_candidate_debug[str(point.payload["document_id"])] = components
                if query_facets.travel_days is not None and point.payload.get("travel_days") not in {
                    query_facets.travel_days - 1, query_facets.travel_days,
                    query_facets.travel_days + 1,
                }:
                    score *= .2
                parent_ranked.append((score, point))
            parent_ranked.sort(key=lambda item: item[0], reverse=True)
            selected_parents = (
                mmr_select(parent_ranked, 12, lambda_value=.75, similarity_threshold=.70)
                if use_mmr else parent_ranked[:12]
            )
        else:
            selected_parents = []
        trajectories: list[tuple[float, Any]] = []
        parent_scores = {
            str(point.payload["document_id"]): score for score, point in selected_parents
        }
        if parent_scores:
            children = self._hybrid_points(query, vector, sparse, [
                role_chunk,
                FieldCondition(key="document_id", match=MatchAny(any=list(parent_scores))),
            ], len(parent_scores), None,
            chunks_per_document=max(1, get_settings().rag_planning_child_chunks))
            child_ranked = self._rerank_points(query, children) if use_reranker else [
                (float(point.score), point) for point in children
            ]
            for child_score, point in child_ranked:
                document_id = str(point.payload["document_id"])
                trajectories.append((.70 * parent_scores[document_id] + .30 * child_score, point))
            trajectories.sort(key=lambda item: item[0], reverse=True)
        return {
            "private": self._rerank_points(query, private),
            "authoritative": self._rerank_points(query, authoritative),
            "poi": self._rerank_points(query, poi),
            "trajectory": trajectories,
            "parents": selected_parents,
        }

    def _compose_tp_candidates(self, query: str, lanes: dict[str, list[tuple[float, Any]]],
                               limit: int) -> list[KnowledgeSource]:
        trajectory_first = bool(re.search(r"(?:[一二两三四五六七八九十\d]+[天日]游|行程|路线)", query))
        primary = lanes["trajectory"] if trajectory_first else lanes["poi"]
        secondary = lanes["poi"] if trajectory_first else lanes["trajectory"]
        minimum = 3
        ordered = [*primary[:minimum], *secondary[:max(0, 5 - min(minimum, len(primary)))]]
        remaining = sorted([*primary[minimum:], *secondary], key=lambda item: item[0], reverse=True)
        seen = {str(point.payload["document_id"]) for _, point in ordered}
        for item in remaining:
            document_id = str(item[1].payload["document_id"])
            if document_id in seen:
                continue
            ordered.append(item)
            seen.add(document_id)
            if len(ordered) >= limit:
                break
        return [self._knowledge_source(point, score) for score, point in ordered[:limit]]

    def search_tp_candidates(self, query: str, conversation_id: str, city: str | None = None,
                             limit: int = 20, **options: Any) -> list[KnowledgeSource]:
        lanes = self._planning_candidates(
            query, conversation_id, city, include_production_lanes=False, **options
        )
        return self._compose_tp_candidates(query, lanes, limit)

    def _search_planning_hierarchical(self, query: str, conversation_id: str,
                                      city: str | None) -> list[KnowledgeSource]:
        lanes = self._planning_candidates(query, conversation_id, city)
        tp = self._compose_tp_candidates(query, lanes, 10)
        selected: list[KnowledgeSource] = []
        selected.extend(self._knowledge_source(point, score) for score, point in lanes["private"][:2])
        if lanes["authoritative"]:
            score, point = lanes["authoritative"][0]
            selected.append(self._knowledge_source(point, score))
        selected.extend(tp[:3])
        unique: list[KnowledgeSource] = []
        seen: set[str] = set()
        for source in selected:
            if source.document_id in seen:
                continue
            seen.add(source.document_id)
            unique.append(source)
            if len(unique) >= get_settings().rag_top_k:
                break
        return unique

    @staticmethod
    def _source_urls(source_url: str | None, source_urls: list[str] | None) -> list[str]:
        ordered = [*(source_urls or []), *([source_url] if source_url else [])]
        return list(dict.fromkeys(url for url in ordered if url))

    @staticmethod
    def _document_from_row(row: Any) -> KnowledgeDocument:
        keys = set(row.keys())
        source_urls = json.loads(row["source_urls"] or "[]") if "source_urls" in keys else []
        return KnowledgeDocument(
            id=row["id"], title=row["title"], scope=row["scope"], city=row["city"],
            source_url=row["source_url"], source_urls=source_urls,
            source_dataset=row["source_dataset"] if "source_dataset" in keys else None,
            record_type=row["record_type"] if "record_type" in keys else None,
            license=row["license"],
            rights_status=row["rights_status"] if "rights_status" in keys else "verified",
            metadata_hash=row["metadata_hash"] if "metadata_hash" in keys else None,
            verified_at=row["verified_at"] if "verified_at" in keys else None,
            dataset_revision=row["dataset_revision"] if "dataset_revision" in keys else None,
            updated_at=row["updated_at"], expiry_at=row["expiry_at"], chunk_count=row["chunk_count"],
        )

    @staticmethod
    def metadata_hash(*, title: str, city: str | None, source_urls: list[str], license: str,
                      source_dataset: str, record_type: str, rights_status: str,
                      published_at: str | None, verified_at: str | None,
                      expiry_at: str | None, dataset_revision: str | None,
                      source_query: str | None = None, source_list: str | None = None) -> str:
        value = {
            "title": title, "city": city, "source_urls": source_urls, "license": license,
            "source_dataset": source_dataset, "record_type": record_type,
            "rights_status": rights_status, "published_at": published_at,
            "verified_at": verified_at, "expiry_at": expiry_at,
            "dataset_revision": dataset_revision, "source_query": source_query,
            "source_list": source_list,
        }
        canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def import_document(self, *, title: str, content: str, scope: str, license: str, city: str | None = None,
                        source_url: str | None = None, source_urls: list[str] | None = None,
                        expiry_at: str | None = None, conversation_id: str | None = None,
                        storage_path: str | None = None, external_id: str | None = None,
                        source_dataset: str = "manual", record_type: str = "guide",
                        rights_status: str = "verified", published_at: str | None = None,
                        verified_at: str | None = None, dataset_revision: str | None = None,
                        source_query: str | None = None, source_list: str | None = None,
                        _chunks: list[str] | None = None,
                        _dense_vectors: list[list[float]] | None = None,
                        _sparse_vectors: list[dict[int, float]] | None = None) -> KnowledgeDocument:
        if scope not in {"global", "conversation"} or (scope == "conversation") != bool(conversation_id):
            raise ValueError("资料可见范围与会话归属不一致。")
        chunks = _chunks or chunk_markdown(content)
        if not chunks:
            raise ValueError("资料正文不足，无法生成可检索片段。")
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        urls = self._source_urls(source_url, source_urls)
        metadata_hash = self.metadata_hash(
            title=title, city=city, source_urls=urls, license=license,
            source_dataset=source_dataset, record_type=record_type,
            rights_status=rights_status, published_at=published_at,
            verified_at=verified_at, expiry_at=expiry_at,
            dataset_revision=dataset_revision, source_query=source_query,
            source_list=source_list,
        )
        with self.store._connection() as conn:
            if external_id:
                previous = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE source_dataset=? AND external_id=?",
                    (source_dataset, external_id),
                ).fetchone()
            else:
                previous = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE scope=? AND content_hash=? "
                    "AND COALESCE(conversation_id,'')=COALESCE(?, '') LIMIT 1",
                    (scope, content_hash, conversation_id),
                ).fetchone()
        if previous is not None and previous["content_hash"] == content_hash:
            keys = set(previous.keys())
            if "metadata_hash" in keys and previous["metadata_hash"] == metadata_hash:
                return self._document_from_row(previous)
            now = datetime.now(timezone.utc).isoformat()
            from qdrant_client.models import FieldCondition, Filter, MatchValue
            selector = Filter(must=[FieldCondition(
                key="document_id", match=MatchValue(value=previous["id"])
            )])
            payload = {
                "city": city or "__global__", "source_dataset": source_dataset,
                "record_type": record_type, "source_type": (
                    "user_upload" if scope == "conversation" else record_type
                ),
                "source_url": urls[0] if urls else None, "source_urls": urls,
                "license": license, "rights_status": rights_status,
                "verified_at": verified_at, "dataset_revision": dataset_revision,
                "title": title, "updated_at": now, "expiry_at": expiry_at,
                "metadata_hash": metadata_hash,
                "source_query": source_query, "source_list": source_list,
                "reference_notice": TP_RAG_NOTICE if source_dataset == "tp-rag" else None,
            }
            self._client().set_payload(
                self.collection_name, payload=payload, points=selector, wait=True
            )
            with self.store._connection() as conn:
                conn.execute(
                    "UPDATE knowledge_documents SET title=?,city=?,source_url=?,license=?,"
                    "updated_at=?,expiry_at=?,record_type=?,source_urls=?,rights_status=?,"
                    "published_at=?,verified_at=?,dataset_revision=?,metadata_hash=? WHERE id=?",
                    (title, city, urls[0] if urls else None, license, now, expiry_at,
                     record_type, json.dumps(urls, ensure_ascii=False), rights_status,
                     published_at, verified_at, dataset_revision, metadata_hash, previous["id"]),
                )
                row = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE id=?", (previous["id"],)
                ).fetchone()
            return self._document_from_row(row)

        document_id = (
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"trip-planner:{source_dataset}:{external_id}"))
            if external_id else str(uuid.uuid4())
        )
        if previous is not None:
            document_id = previous["id"]
        now = datetime.now(timezone.utc).isoformat()
        if _dense_vectors is None or _sparse_vectors is None:
            dense_vectors, sparse_vectors = self._embed_documents(chunks)
        else:
            dense_vectors, sparse_vectors = _dense_vectors, _sparse_vectors
        if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
            raise ValueError("预计算向量与文档分块数量不一致。")
        named = self._ensure_collection(len(dense_vectors[0]))
        from qdrant_client.models import PointStruct, SparseVector
        points = []
        for index, (chunk, dense, sparse) in enumerate(zip(chunks, dense_vectors, sparse_vectors)):
            payload = {
                "document_id": document_id, "scope": scope, "conversation_id": conversation_id,
                "city": city or "__global__", "source_type": "user_upload" if scope == "conversation" else record_type,
                "source_dataset": source_dataset, "record_type": record_type,
                "source_url": source_url, "source_urls": urls, "license": license,
                "rights_status": rights_status, "verified_at": verified_at,
                "dataset_revision": dataset_revision, "title": title, "updated_at": now,
                "expiry_at": expiry_at, "chunk_index": index, "content_hash": content_hash,
                "metadata_hash": metadata_hash,
                "source_query": source_query, "source_list": source_list,
                "reference_notice": TP_RAG_NOTICE if source_dataset == "tp-rag" else None,
                "content": chunk,
            }
            vector: Any = dense
            if named:
                vector = {"dense": dense}
                if sparse:
                    indices = sorted(sparse)
                    vector["sparse"] = SparseVector(
                        indices=indices, values=[sparse[item] for item in indices]
                    )
            points.append(PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}")),
                vector=vector, payload=payload,
            ))

        client, collection = self._client(), self.collection_name
        old_points: list[Any] = []
        if previous is not None:
            from qdrant_client.models import FieldCondition, Filter, MatchValue
            old_points, _ = client.scroll(
                collection,
                scroll_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]),
                with_payload=True, with_vectors=True, limit=10000,
            )
            client.delete(
                collection,
                points_selector=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]),
                wait=True,
            )
        client.upsert(collection, points=points, wait=True)
        with self.store._connection() as conn:
            try:
                conn.execute(
                    "INSERT INTO knowledge_documents "
                    "(id,conversation_id,title,scope,city,source_url,license,content_hash,storage_path,updated_at,expiry_at,chunk_count,external_id,source_dataset,record_type,source_urls,rights_status,published_at,verified_at,dataset_revision,metadata_hash) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET conversation_id=excluded.conversation_id,title=excluded.title,scope=excluded.scope,city=excluded.city,source_url=excluded.source_url,license=excluded.license,content_hash=excluded.content_hash,storage_path=excluded.storage_path,updated_at=excluded.updated_at,expiry_at=excluded.expiry_at,chunk_count=excluded.chunk_count,external_id=excluded.external_id,source_dataset=excluded.source_dataset,record_type=excluded.record_type,source_urls=excluded.source_urls,rights_status=excluded.rights_status,published_at=excluded.published_at,verified_at=excluded.verified_at,dataset_revision=excluded.dataset_revision,metadata_hash=excluded.metadata_hash",
                    (document_id, conversation_id, title, scope, city, source_url, license, content_hash,
                     storage_path, now, expiry_at, len(chunks), external_id, source_dataset, record_type,
                     json.dumps(urls, ensure_ascii=False), rights_status, published_at, verified_at,
                     dataset_revision, metadata_hash),
                )
                conn.execute(
                    "INSERT INTO audit_events (action,subject_id,detail,created_at) VALUES (?,?,?,?)",
                    ("knowledge_import", document_id, f"{scope}:{source_dataset}:{dataset_revision or ''}", now),
                )
            except Exception:
                from qdrant_client.models import FieldCondition, Filter, MatchValue
                client.delete(collection, points_selector=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]), wait=True)
                if old_points:
                    client.upsert(collection, points=old_points, wait=True)
                raise
        with self.store._connection() as conn:
            row = conn.execute("SELECT * FROM knowledge_documents WHERE id=?", (document_id,)).fetchone()
        return self._document_from_row(row)

    def document_is_current(self, source_dataset: str, external_id: str, content_hash: str,
                            metadata_hash: str | None = None) -> bool:
        with self.store._connection() as conn:
            row = conn.execute(
                "SELECT content_hash,metadata_hash FROM knowledge_documents WHERE source_dataset=? AND external_id=?",
                (source_dataset, external_id),
            ).fetchone()
        return bool(
            row is not None and row["content_hash"] == content_hash
            and (metadata_hash is None or row["metadata_hash"] == metadata_hash)
        )

    def document_state(self, source_dataset: str, external_id: str, content_hash: str,
                       metadata_hash: str) -> str:
        """Return missing, content_changed, metadata_changed, or current."""
        with self.store._connection() as conn:
            row = conn.execute(
                "SELECT content_hash,metadata_hash FROM knowledge_documents "
                "WHERE source_dataset=? AND external_id=?",
                (source_dataset, external_id),
            ).fetchone()
        if row is None:
            return "missing"
        if row["content_hash"] != content_hash:
            return "content_changed"
        return "current" if row["metadata_hash"] == metadata_hash else "metadata_changed"

    def document_exists(self, source_dataset: str, external_id: str) -> bool:
        with self.store._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM knowledge_documents WHERE source_dataset=? AND external_id=?",
                (source_dataset, external_id),
            ).fetchone()
        return row is not None

    def import_new_documents_batch(self, documents: list[dict[str, Any]]) -> int:
        """Insert pre-embedded, previously unseen documents in one Qdrant/SQLite batch."""
        if not documents:
            return 0
        first_dense = documents[0]["dense_vectors"]
        if not first_dense:
            raise ValueError("批量导入缺少向量。")
        named = self._ensure_collection(len(first_dense[0]))
        from qdrant_client.models import PointIdsList, PointStruct, SparseVector

        now = datetime.now(timezone.utc).isoformat()
        points: list[Any] = []
        rows: list[tuple[Any, ...]] = []
        audits: list[tuple[str, str, str, str]] = []
        point_ids: list[str] = []
        for document in documents:
            chunks = document["chunks"]
            dense_vectors = document["dense_vectors"]
            sparse_vectors = document["sparse_vectors"]
            if not chunks or len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
                raise ValueError("批量导入的分块与向量数量不一致。")
            source_dataset = str(document["source_dataset"])
            external_id = str(document["external_id"])
            document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"trip-planner:{source_dataset}:{external_id}"))
            urls = self._source_urls(document.get("source_url"), document.get("source_urls"))
            content_hash = hashlib.sha256(str(document["content"]).encode()).hexdigest()
            metadata_hash = self.metadata_hash(
                title=document["title"], city=document.get("city"), source_urls=urls,
                license=document["license"], source_dataset=source_dataset,
                record_type=document.get("record_type") or "guide",
                rights_status=document.get("rights_status", "verified"),
                published_at=document.get("published_at"), verified_at=document.get("verified_at"),
                expiry_at=document.get("expiry_at"), dataset_revision=document.get("dataset_revision"),
                source_query=document.get("source_query"),
                source_list=document.get("source_list"),
            )
            for index, (chunk, dense, sparse) in enumerate(zip(chunks, dense_vectors, sparse_vectors)):
                payload = {
                    "document_id": document_id, "scope": "global", "conversation_id": None,
                    "city": document.get("city") or "__global__",
                    "source_type": document.get("record_type") or "guide",
                    "source_dataset": source_dataset, "record_type": document.get("record_type") or "guide",
                    "source_url": document.get("source_url"), "source_urls": urls,
                    "license": document["license"], "rights_status": document.get("rights_status", "verified"),
                    "verified_at": document.get("verified_at"), "dataset_revision": document.get("dataset_revision"),
                    "title": document["title"], "updated_at": now, "expiry_at": document.get("expiry_at"),
                    "chunk_index": index, "content_hash": content_hash,
                    "metadata_hash": metadata_hash, "content": chunk,
                    "source_query": document.get("source_query"),
                    "source_list": document.get("source_list"),
                    "reference_notice": TP_RAG_NOTICE if source_dataset == "tp-rag" else None,
                }
                vector: Any = dense
                if named:
                    vector = {"dense": dense}
                    if sparse:
                        indices = sorted(sparse)
                        vector["sparse"] = SparseVector(indices=indices, values=[sparse[item] for item in indices])
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}"))
                point_ids.append(point_id)
                points.append(PointStruct(id=point_id, vector=vector, payload=payload))
            rows.append((
                document_id, None, document["title"], "global", document.get("city"),
                document.get("source_url"), document["license"], content_hash, None, now,
                document.get("expiry_at"), len(chunks), external_id, source_dataset,
                document.get("record_type") or "guide", json.dumps(urls, ensure_ascii=False),
                document.get("rights_status", "verified"), document.get("published_at"),
                document.get("verified_at"), document.get("dataset_revision"), metadata_hash,
            ))
            audits.append((
                "knowledge_import", document_id,
                f"global:{source_dataset}:{document.get('dataset_revision') or ''}", now,
            ))

        client, collection = self._client(), self.collection_name
        client.upsert(collection, points=points, wait=True)
        try:
            with self.store._connection() as conn:
                conn.executemany(
                    "INSERT INTO knowledge_documents "
                    "(id,conversation_id,title,scope,city,source_url,license,content_hash,storage_path,updated_at,expiry_at,chunk_count,external_id,source_dataset,record_type,source_urls,rights_status,published_at,verified_at,dataset_revision,metadata_hash) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
                conn.executemany(
                    "INSERT INTO audit_events (action,subject_id,detail,created_at) VALUES (?,?,?,?)",
                    audits,
                )
        except Exception:
            client.delete(collection, points_selector=PointIdsList(points=point_ids), wait=True)
            raise
        return len(documents)

    def search(self, query: str, conversation_id: str, city: str | None = None,
               intent: RetrievalIntent | str | None = None) -> list[KnowledgeSource]:
        resolved = RetrievalIntent(intent) if intent is not None else classify_retrieval_intent(query)
        if resolved is RetrievalIntent.LIVE:
            return []
        from qdrant_client.models import (
            FieldCondition, Filter, Fusion, FusionQuery, MatchAny, MatchValue,
            Prefetch, SparseVector,
        )
        client = self._client()
        collection = self.collection_name
        if not client.collection_exists(collection):
            return []
        collection_info = client.get_collection(collection)
        if (
            resolved is RetrievalIntent.PLANNING
            and "point_role" in (collection_info.payload_schema or {})
        ):
            return self._search_planning_hierarchical(query, conversation_id, city)
        dense_vectors, sparse_vectors = self._embed_documents([query])
        vector, sparse = dense_vectors[0], sparse_vectors[0]
        now = datetime.now(timezone.utc).isoformat()
        vectors_config = client.get_collection(collection).config.params.vectors
        named = isinstance(vectors_config, dict) and "dense" in vectors_config

        city_filter = [
            FieldCondition(key="city", match=MatchAny(any=city_filter_values(city)))
        ] if city else []

        def retrieve(must: list[Any], limit: int) -> list[Any]:
            query_filter = Filter(must=[*must, *city_filter])
            # Qdrant ranks chunks.  A single long guide can otherwise consume the
            # entire lane quota before reranking, hiding an exact document match.
            # Over-fetch chunks, then apply the configured quota to unique docs.
            chunk_limit = max(50, limit * 5)
            if named:
                prefetch = [Prefetch(query=vector, using="dense", limit=chunk_limit)]
                if sparse:
                    indices = sorted(sparse)
                    prefetch.append(Prefetch(
                        query=SparseVector(
                            indices=indices, values=[sparse[item] for item in indices]
                        ),
                        using="sparse", limit=chunk_limit,
                    ))
                if len(prefetch) > 1:
                    points = client.query_points(
                        collection, prefetch=prefetch,
                        query=FusionQuery(fusion=Fusion.RRF),
                        query_filter=query_filter, limit=chunk_limit, with_payload=True,
                    ).points
                else:
                    points = client.query_points(
                        collection, query=vector, using="dense", query_filter=query_filter,
                        limit=chunk_limit, with_payload=True,
                    ).points
            else:
                points = client.query_points(
                    collection, query=vector, query_filter=query_filter,
                    limit=chunk_limit, with_payload=True,
                ).points
            # Keep a small number of chunks per admitted document.  Reranking only
            # the first chunk is incorrect for long guides because the reservation
            # or safety section can be several chunks after the title page.
            selected_points: list[Any] = []
            admitted_documents: set[str] = set()
            chunks_per_document: dict[str, int] = {}
            for point in points:
                document_id = str(point.payload.get("document_id") or point.id)
                if document_id not in admitted_documents:
                    if len(admitted_documents) >= limit:
                        continue
                    admitted_documents.add(document_id)
                if chunks_per_document.get(document_id, 0) >= 3:
                    continue
                chunks_per_document[document_id] = chunks_per_document.get(document_id, 0) + 1
                selected_points.append(point)
            return selected_points

        lanes: list[tuple[list[Any], int]] = [
            ([
                FieldCondition(key="scope", match=MatchValue(value="conversation")),
                FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id)),
            ], 10),
        ]
        authoritative_types = {
            RetrievalIntent.RULES: ["attraction", "city_guide", "scenic_area", "guide"],
            RetrievalIntent.ENTITY: ["attraction", "city_guide", "scenic_area", "guide"],
            RetrievalIntent.PLANNING: ["attraction", "city_guide", "scenic_area", "guide"],
            RetrievalIntent.GENERAL: ["attraction", "city_guide", "scenic_area", "guide"],
        }[resolved]
        lanes.append(([
            FieldCondition(key="scope", match=MatchValue(value="global")),
            FieldCondition(key="rights_status", match=MatchAny(any=["verified", "verified_noncommercial"])),
            FieldCondition(key="record_type", match=MatchAny(any=authoritative_types)),
        ], 20))
        if resolved in {RetrievalIntent.ENTITY, RetrievalIntent.PLANNING}:
            lanes.append(([
                FieldCondition(key="scope", match=MatchValue(value="global")),
                FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
                FieldCondition(key="record_type", match=MatchValue(value="poi")),
            ], 10 if resolved is not RetrievalIntent.GENERAL else 5))
        if resolved is RetrievalIntent.PLANNING:
            lanes.append(([
                FieldCondition(key="scope", match=MatchValue(value="global")),
                FieldCondition(key="source_dataset", match=MatchValue(value="tp-rag")),
                FieldCondition(key="record_type", match=MatchValue(value="trajectory")),
            ], 10))

        candidates: dict[str, Any] = {}
        for conditions, limit in lanes:
            for point in retrieve(conditions, limit):
                if point.payload.get("expiry_at") and str(point.payload["expiry_at"]) <= now:
                    continue
                candidates.setdefault(str(point.id), point)
        results = list(candidates.values())
        if not results:
            return []
        try:
            # Every chunk is reranked with its document title.  Section-only
            # chunks such as "booking" are otherwise indistinguishable across
            # attractions and the cross-encoder can rank the wrong entity first.
            rerank_scores = self.reranker.rerank(query, [
                f"{point.payload.get('title', '')}\n{point.payload.get('content', '')}"
                for point in results
            ])
        except Exception:
            rerank_scores = [float(point.score) for point in results]
        # Preserve exact lexical/entity matches from hybrid retrieval instead of
        # letting the cross-encoder fully overwrite RRF.  Both inputs are bounded
        # to [0, 1], yielding a stable score for thresholding and evaluation.
        lowered_query = query.casefold()
        combined_scores = []
        for rerank_score, point in zip(rerank_scores, results):
            score = (
                0.55 * max(0.0, min(1.0, float(point.score)))
                + 0.45 * max(0.0, min(1.0, float(rerank_score)))
            )
            title = str(point.payload.get("title") or "").strip().casefold()
            if title and title in lowered_query:
                score = min(1.0, score + 0.35)
            if point.payload.get("source_list") in {
                "trajectories_clean", "poi_list_sorted_by_popularity",
            }:
                score = min(1.0, score + 0.20)
            combined_scores.append(score)
        ranked_pairs = sorted(
            zip(combined_scores, results), key=lambda item: item[0], reverse=True
        )
        # One document should not monopolize the context with overlapping chunks.
        unique: list[tuple[float, Any]] = []
        document_ids: set[str] = set()
        for score, point in ranked_pairs:
            document_id = str(point.payload["document_id"])
            if score < get_settings().rag_min_rerank_score:
                continue
            if document_id in document_ids:
                continue
            document_ids.add(document_id)
            unique.append((float(score), point))
            if len(unique) >= get_settings().rag_top_k:
                break
        return [
            KnowledgeSource(
                document_id=str(point.payload["document_id"]),
                title=str(point.payload["title"]),
                source_url=point.payload.get("source_url"),
                source_urls=list(point.payload.get("source_urls") or []),
                source_dataset=point.payload.get("source_dataset"),
                record_type=point.payload.get("record_type"),
                license=point.payload.get("license"),
                rights_status=point.payload.get("rights_status"),
                reliability=(
                    "private" if point.payload.get("scope") == "conversation"
                    else "verified" if point.payload.get("rights_status") in {"verified", "verified_noncommercial"}
                    else "unverified"
                ),
                reference_notice=point.payload.get("reference_notice") or (
                    TP_RAG_NOTICE if point.payload.get("source_dataset") == "tp-rag" else None
                ),
                verified_at=point.payload.get("verified_at"),
                dataset_revision=point.payload.get("dataset_revision"),
                updated_at=str(point.payload["updated_at"]),
                excerpt=str(point.payload["content"])[:360],
                score=score,
            )
            for score, point in unique
        ]

    def delete_document(self, document_id: str, conversation_id: str | None = None) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        with self.store._connection() as conn:
            row = conn.execute("SELECT * FROM knowledge_documents WHERE id=?", (document_id,)).fetchone()
            if row is None or (conversation_id and row["conversation_id"] != conversation_id):
                raise ValueError("资料不存在。")
        self._client().delete(self.collection_name, points_selector=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]), wait=True)
        with self.store._connection() as conn:
            conn.execute("DELETE FROM knowledge_documents WHERE id=?", (document_id,))
            conn.execute(
                "INSERT INTO audit_events (action,subject_id,detail,created_at) VALUES (?,?,?,?)",
                ("knowledge_delete", document_id, row["source_dataset"] or row["scope"], datetime.now(timezone.utc).isoformat()),
            )
        if row["storage_path"]:
            Path(row["storage_path"]).unlink(missing_ok=True)

    def delete_conversation_documents(self, conversation_id: str) -> None:
        with self.store._connection() as conn:
            rows = conn.execute("SELECT id FROM knowledge_documents WHERE conversation_id=?", (conversation_id,)).fetchall()
        for row in rows:
            self.delete_document(row["id"], conversation_id)

    def list_documents(self, *, scope: str | None = None, conversation_id: str | None = None) -> list[KnowledgeDocument]:
        clauses, params = [], []
        if scope:
            clauses.append("scope=?")
            params.append(scope)
        if conversation_id:
            clauses.append("conversation_id=?")
            params.append(conversation_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.store._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM knowledge_documents{where} ORDER BY updated_at DESC", params
            ).fetchall()
        return [self._document_from_row(row) for row in rows]


_rag_service: RAGService | None = None
def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service
