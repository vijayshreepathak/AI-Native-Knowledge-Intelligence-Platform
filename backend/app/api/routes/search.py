"""Search API routes."""

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser, get_current_user
from app.core.container import get_container
from app.core.database import get_db
from app.core.rate_limit import enforce_rate_limit, search_limiter
from app.models.schemas import SearchFilters, SearchRequest, SearchResponse, SortOrder

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)] = None,
):
    await enforce_rate_limit(req, search_limiter, "search")
    container = get_container()
    user_id = user.user_id if user else None
    return await container.search_service.search(db, request, user_id)


@router.get("", response_model=SearchResponse)
async def search_get(
    req: Request,
    q: str = Query(..., min_length=1, max_length=500),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    source: Optional[str] = None,
    author: Optional[str] = None,
    category: Optional[str] = None,
    language: Optional[str] = None,
    sort: SortOrder = SortOrder.RELEVANCE,
    db: Annotated[AsyncSession, Depends(get_db)] = None,
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)] = None,
):
    await enforce_rate_limit(req, search_limiter, "search")
    container = get_container()
    request = SearchRequest(
        query=q,
        filters=SearchFilters(
            source=source,
            author=author,
            category=category,
            language=language,
            sort=sort,
        ),
        page=page,
        page_size=page_size,
    )
    user_id = user.user_id if user else None
    return await container.search_service.search(db, request, user_id)


@router.post("/stream")
async def search_stream(
    request: SearchRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    await enforce_rate_limit(req, search_limiter, "search")
    import json

    container = get_container()
    response = await container.search_service.search(db, request)

    async def generate():
        yield f"data: {json.dumps({'type': 'metadata', 'query': response.query, 'total': response.total, 'latency_ms': response.latency_ms})}\n\n"
        for result in response.results:
            yield f"data: {json.dumps({'type': 'result', 'data': result.model_dump(mode='json')})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
