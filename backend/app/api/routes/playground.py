"""Playground API routes."""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.database import get_db
from app.core.rate_limit import enforce_rate_limit, search_limiter
from app.models.playground_schemas import PlaygroundRequest, PlaygroundResponse
from app.services.playground.playground_service import PlaygroundService

router = APIRouter(prefix="/playground", tags=["playground"])


@router.post("/analyze", response_model=PlaygroundResponse)
async def analyze_pipeline(
    body: PlaygroundRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    await enforce_rate_limit(req, search_limiter, "playground")
    service = PlaygroundService(get_settings())
    return await service.analyze(db, body)


@router.post("/export")
async def export_debug(
    body: PlaygroundRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    body.developer_mode = True
    service = PlaygroundService(get_settings())
    result = await service.analyze(db, body)
    content = result.model_dump(mode="json")
    return Response(
        content=json.dumps(content, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="playground-{body.query[:30]}.json"'},
    )
