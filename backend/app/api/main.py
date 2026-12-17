"""FastAPI主应用"""

import asyncio

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from ..config import get_settings, validate_config, print_config
from .routes import trip, poi, travel, harness, map as map_routes

# 获取配置
settings = get_settings()

# 创建FastAPI应用
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="支持持续对话与真实旅行数据的旅行规划助手 API",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(trip.router, prefix="/api")
app.include_router(poi.router, prefix="/api")
app.include_router(map_routes.router, prefix="/api")
app.include_router(travel.router, prefix="/api")
app.include_router(harness.router, prefix="/api")


@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    print("\n" + "="*60)
    print(f"🚀 {settings.app_name} v{settings.app_version}")
    print("="*60)
    
    # 打印配置信息
    print_config()
    
    # 验证配置
    try:
        validate_config()
        print("\n✅ 配置验证通过")
    except ValueError as e:
        print(f"\n❌ 配置验证失败:\n{e}")
        print("\n请检查.env文件并确保所有必要的配置项都已设置")
        raise

    from ..services.rag_service import get_rag_service
    from ..harness.runtime import get_harness_runtime
    interrupted = await run_in_threadpool(get_harness_runtime().store.interrupt_stale_runs)
    if interrupted:
        print(f"⚠️ 已将 {interrupted} 个未完成 Harness Run 标记为可恢复")
    rag_health = await run_in_threadpool(get_rag_service().health)
    if rag_health["status"] == "ready":
        print(
            f"✅ RAG 知识库可用: {rag_health.get('alias_target') or rag_health['collection']} "
            f"({rag_health['points_count']} points)"
        )
    else:
        print(f"⚠️ RAG 知识库降级: {rag_health['message']}")

    if settings.prewarm_services:
        try:
            from ..agents.trip_planner_agent import get_trip_planner_agent
            await run_in_threadpool(get_trip_planner_agent)
            from ..services.amap_service import get_amap_route_pool
            await run_in_threadpool(get_amap_route_pool().prewarm)
            print("✅ 高德 MCP 长期会话与接驳查询池预热完成")
        except Exception as exc:
            # Keep the API available so configuration can be corrected without a crash loop.
            print(f"⚠️ 服务预热未完成，首次请求将重试: {type(exc).__name__}")
    
    print("\n" + "="*60)
    print(f"📚 API文档: http://localhost:{settings.port}/docs")
    print(f"📖 ReDoc文档: http://localhost:{settings.port}/redoc")
    print("="*60 + "\n")


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭事件"""
    from ..agents.trip_planner_agent import _multi_agent_planner
    if _multi_agent_planner is not None:
        _multi_agent_planner.close()
    from ..services.amap_service import close_amap_service
    close_amap_service()
    from ..services.llm_service import close_llm
    close_llm()
    from ..harness.runtime import get_harness_manager
    get_harness_manager().close()
    print("\n" + "="*60)
    print("👋 应用正在关闭...")
    print("="*60 + "\n")


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "redoc": "/redoc"
    }


@app.get("/health")
async def health():
    """健康检查"""
    from ..services.rag_service import get_rag_service
    from ..harness.runtime import get_harness_manager, get_harness_runtime
    rag_health, harness_health, worker_health = await asyncio.gather(
        run_in_threadpool(get_rag_service().health),
        run_in_threadpool(get_harness_runtime().health),
        run_in_threadpool(get_harness_manager().health),
    )
    components = {"rag": rag_health, "harness": harness_health, "workers": worker_health}
    healthy = all(component["status"] == "ready" for component in components.values())
    return {
        "status": "healthy" if healthy else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "components": components,
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )

