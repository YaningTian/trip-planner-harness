"""配置管理模块"""

import os
from typing import List
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
from dotenv import load_dotenv

# 加载环境变量
# 首先尝试加载当前目录的.env
load_dotenv()

# 所有配置均来自本项目 .env 或环境变量。


class Settings(BaseSettings):
    """应用配置"""

    model_config = SettingsConfigDict(
        env_file=".env", case_sensitive=False, extra="ignore"
    )

    # 应用基本配置
    app_name: str = "Trip Planner Agent Harness"
    app_version: str = "1.0.0"
    debug: bool = False

    @field_validator("debug", mode="before")
    @classmethod
    def parse_debug(cls, value):
        # Some hosting environments export DEBUG=release/development.
        if isinstance(value, str) and value.lower() in {"release", "production", "prod"}:
            return False
        if isinstance(value, str) and value.lower() in {"development", "dev"}:
            return True
        return value

    # 服务器配置
    host: str = "0.0.0.0"
    port: int = 8010
    prewarm_services: bool = True

    # Agent Harness budgets.  These are host-owned safety limits, not model hints.
    harness_tool_protocol: str = "auto"
    harness_max_model_turns: int = 12
    harness_max_tool_calls: int = 24
    harness_max_parallel_tools: int = 4
    harness_max_runtime_seconds: int = 180

    # CORS配置 - 使用字符串,在代码中分割
    cors_origins: str = "http://localhost:5176,http://localhost:3000,http://127.0.0.1:5176,http://127.0.0.1:3000"

    # 高德地图API配置
    # Web 服务 Key，供 amap-mcp-server 调用 restapi.amap.com；与浏览器 JS Key 不同。
    amap_web_service_key: str = ""
    # 兼容旧配置名，下一版移除。
    amap_api_key: str = ""
    amap_mcp_timeout_seconds: float = 10
    amap_mcp_startup_timeout_seconds: float = 45
    # Most Web 服务 keys have a small QPS quota. Keep all direct REST calls
    # below it even when a planner launches POI/weather/hotel work in parallel.
    amap_web_qps: float = 1.0
    amap_web_retry_count: int = 2
    amap_route_stage_timeout_seconds: float = 30
    amap_route_max_concurrency: int = 3

    # 飞猪 FlyAI。CLI 必须来自项目内锁定依赖，禁止运行时临时下载。
    flyai_api_key: str = ""
    flyai_cli_path: str = str(Path(__file__).resolve().parents[1] / "flyai" / "node_modules" / ".bin" / "flyai")
    flyai_timeout_seconds: int = 25
    flyai_max_concurrency: int = 4
    flyai_max_output_bytes: int = 2 * 1024 * 1024

    # 匿名会话保存在项目后端目录；生产环境可通过环境变量换成持久卷路径。
    conversation_db_path: str = str(Path(__file__).resolve().parents[1] / "data" / "trip_planner.db")

    # 所有大体积资料都必须放在数据盘，避免填满 /home。
    travel_data_root: str = "/disk/yaningtian/trip-planner"
    eval_artifacts_dir: str = "/disk/yaningtian/trip-planner/evals"

    # 默认使用无需 Docker 的 embedded Qdrant；配置 URL 后才连接远程服务。
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = "/disk/yaningtian/trip-planner/qdrant"
    qdrant_collection: str = "travel_knowledge_current"
    qdrant_expected_collection: str = "travel_knowledge_v4"
    rag_embedding_model: str = "BAAI/bge-m3"
    rag_reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Hugging Face/FlagEmbedding 模型缓存目录；留空时沿用其系统默认缓存。
    rag_model_cache_dir: str = "/disk/yaningtian/trip-planner/models"
    # 在线单查询只使用一张卡，避免小批次多进程通信反而增加延迟。
    rag_online_gpus: int = 1
    # 单个 RAG 模型最多可见的 GPU 数量。0 表示强制 CPU；即使环境变量更大也会钳制为 4。
    rag_max_gpus: int = 4
    rag_admin_token: str = ""
    rag_top_k: int = 5
    rag_min_rerank_score: float = 0.05
    rag_planning_rrf_weight: float = 0.30
    rag_planning_reranker_weight: float = 0.30
    rag_planning_facet_weight: float = 0.30
    rag_planning_quality_weight: float = 0.10
    rag_planning_parent_candidates: int = 24
    rag_planning_child_chunks: int = 1
    rag_upload_dir: str = str(Path(__file__).resolve().parents[1] / "data" / "uploads")

    # Unsplash API配置
    unsplash_access_key: str = ""
    unsplash_secret_key: str = ""

    # LLM配置（从环境变量读取）
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4"

    # 日志配置
    log_level: str = "INFO"

    def get_cors_origins_list(self) -> List[str]:
        """获取显式白名单，并始终包含本地 Vite 的常见开发 Origin。"""
        local_origins = {
            "http://localhost:5173", "http://127.0.0.1:5173",
            "http://localhost:5174", "http://127.0.0.1:5174",
            "http://localhost:5175", "http://127.0.0.1:5175",
            "http://localhost:5176", "http://127.0.0.1:5176",
        }
        configured = {origin.strip() for origin in self.cors_origins.split(',') if origin.strip()}
        return sorted(configured | local_origins)

    @property
    def amap_service_key(self) -> str:
        return self.amap_web_service_key


# 创建全局配置实例
settings = Settings()


def get_settings() -> Settings:
    """获取配置实例"""
    return settings


# 验证必要的配置
def validate_config():
    """验证配置是否完整"""
    errors = []
    warnings = []

    if not settings.amap_service_key:
        errors.append("AMAP_WEB_SERVICE_KEY未配置（必须使用高德 Web 服务 Key）")

    if not settings.flyai_api_key:
        warnings.append("FLYAI_API_KEY未配置,统一出行推荐功能不可用")

    # LLM 客户端优先读取 LLM_API_KEY，也兼容 OPENAI_API_KEY。
    llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not llm_api_key:
        warnings.append("LLM_API_KEY或OPENAI_API_KEY未配置,LLM功能可能无法使用")

    if errors:
        error_msg = "配置错误:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)

    if warnings:
        print("\n⚠️  配置警告:")
        for w in warnings:
            print(f"  - {w}")

    return True


# 打印配置信息(用于调试)
def print_config():
    """打印当前配置(隐藏敏感信息)"""
    print(f"应用名称: {settings.app_name}")
    print(f"版本: {settings.app_version}")
    print(f"服务器: {settings.host}:{settings.port}")
    print(f"高德 Web 服务 Key: {'已配置' if settings.amap_service_key else '未配置'}")
    print(f"飞猪 FlyAI API Key: {'已配置' if settings.flyai_api_key else '未配置'}")

    # 检查LLM配置
    llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    llm_base_url = os.getenv("LLM_BASE_URL") or settings.openai_base_url
    llm_model = os.getenv("LLM_MODEL_ID") or settings.openai_model

    print(f"LLM API Key: {'已配置' if llm_api_key else '未配置'}")
    print(f"LLM Base URL: {llm_base_url}")
    print(f"LLM Model: {llm_model}")
    print(f"日志级别: {settings.log_level}")

