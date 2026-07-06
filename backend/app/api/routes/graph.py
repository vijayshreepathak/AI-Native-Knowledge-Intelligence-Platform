"""Graph and Copilot API routes."""

import json
from typing import Annotated, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.container import get_container
from app.core.database import get_db
from app.core.rate_limit import enforce_rate_limit, search_limiter
from app.core.telemetry import COPILOT_REQUESTS, GRAPH_QUERIES
from app.models.schemas import (
    AIResponse,
    CopilotRequest,
    GraphEdge,
    GraphNode,
    GraphResponse,
)
from app.services.copilot.copilot_service import CopilotService
from app.services.graph.knowledge_graph import KnowledgeGraphService

router = APIRouter(tags=["intelligence"])


@router.post("/copilot", response_model=AIResponse)
async def copilot_research(
    request_body: CopilotRequest,
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    await enforce_rate_limit(request, search_limiter, "copilot")
    settings = get_settings()
    copilot = CopilotService(settings)
    COPILOT_REQUESTS.labels(action=request_body.action).inc()
    return await copilot.research(db, request_body)


@router.post("/copilot/stream")
async def copilot_stream(
    request_body: CopilotRequest,
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    await enforce_rate_limit(request, search_limiter, "copilot")
    settings = get_settings()
    copilot = CopilotService(settings)
    COPILOT_REQUESTS.labels(action=f"{request_body.action}_stream").inc()

    async def generate():
        async for chunk in copilot.stream_research(db, request_body):
            yield chunk

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/graph/{entity_id}", response_model=GraphResponse)
async def get_entity_graph(
    entity_id: str,
    depth: int = Query(2, ge=1, le=4),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    settings = get_settings()
    graph = KnowledgeGraphService(settings)
    GRAPH_QUERIES.labels(operation="subgraph").inc()
    data = await graph.get_subgraph(entity_id, depth=depth)

    nodes = [GraphNode(id=n["id"], name=n["name"], type=n.get("type", "Entity"), group=n.get("group", 0)) for n in data.get("nodes", []) if n]
    edges = [GraphEdge(source=e["source"], target=e["target"], type=e.get("type", "RELATED_TO"), weight=e.get("weight", 1.0)) for e in data.get("edges", []) if e]

    return GraphResponse(nodes=nodes, edges=edges, center_id=entity_id)


@router.get("/graph/path")
async def get_shortest_path(
    source_id: str = Query(...),
    target_id: str = Query(...),
):
    settings = get_settings()
    graph = KnowledgeGraphService(settings)
    GRAPH_QUERIES.labels(operation="shortest_path").inc()
    path = await graph.shortest_path(source_id, target_id)
    return path or {"nodes": [], "relationships": []}


@router.get("/graph/neighbors/{entity_id}")
async def get_neighbors(
    entity_id: str,
    limit: int = Query(20, ge=1, le=100),
):
    settings = get_settings()
    graph = KnowledgeGraphService(settings)
    GRAPH_QUERIES.labels(operation="neighbors").inc()
    return await graph.get_neighbors(entity_id, limit=limit)
