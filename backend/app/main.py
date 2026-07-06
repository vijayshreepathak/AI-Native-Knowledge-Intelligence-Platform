"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes import articles, entity, graph, indexing, mcp, misc, playground, search
from app.config import get_settings
from app.core.database import engine
from app.core.logging import RequestIdFilter
from app.core.middleware import RequestContextMiddleware
from app.core.redis import close_redis
from app.core.telemetry import setup_telemetry
from app.models.database import Base
from app.models.schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(request_id)s] %(levelname)s %(name)s: %(message)s",
)
for handler in logging.root.handlers:
    handler.addFilter(RequestIdFilter())
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting %s v%s [%s]", settings.app_name, settings.app_version, settings.environment)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, checkfirst=True)

    from app.core.container import get_container
    container = get_container()
    await container.search_service.bm25.ensure_index()
    await container.search_service.vector.ensure_collection()
    await container.search_service.graph.ensure_constraints()

    yield

    await close_redis()
    await container.search_service.bm25.close()
    await container.search_service.vector.close()
    await container.search_service.graph.close()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="AI Knowledge Intelligence Platform — hybrid search, knowledge graph, entity resolution, and research copilot.",
        lifespan=lifespan,
    )

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    app.include_router(search.router, prefix="/api/v1")
    app.include_router(articles.router, prefix="/api/v1")
    app.include_router(entity.router, prefix="/api/v1")
    app.include_router(indexing.router, prefix="/api/v1")
    app.include_router(misc.router, prefix="/api/v1")
    app.include_router(graph.router, prefix="/api/v1")
    app.include_router(mcp.router, prefix="/api/v1")
    app.include_router(playground.router, prefix="/api/v1")

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    setup_telemetry(app)

    @app.get("/health", response_model=HealthResponse)
    async def health():
        services = {"api": "healthy"}
        overall = "healthy"

        try:
            from app.core.redis import get_redis
            redis = await get_redis()
            await redis.ping()
            services["redis"] = "healthy"
        except Exception:
            services["redis"] = "unhealthy"
            overall = "degraded"

        try:
            from sqlalchemy import text
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            services["postgres"] = "healthy"
        except Exception:
            services["postgres"] = "unhealthy"
            overall = "degraded"

        try:
            from app.services.graph.knowledge_graph import KnowledgeGraphService
            graph_svc = KnowledgeGraphService(settings)
            from app.services.graph.knowledge_graph import _get_driver
            driver = _get_driver(settings)
            services["neo4j"] = "healthy" if driver else "unavailable"
        except Exception:
            services["neo4j"] = "unavailable"

        return HealthResponse(status=overall, version=settings.app_version, services=services)

    return app


app = create_app()
