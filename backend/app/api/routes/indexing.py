"""Indexing API routes."""

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser, get_current_user
from app.core.container import get_container
from app.core.database import get_db
from app.core.rate_limit import enforce_rate_limit, index_limiter
from app.core.rbac import require_auth_or_dev
from app.models.schemas import IndexRequest, IndexResponse
from app.workers.tasks import index_article_task

router = APIRouter(prefix="/index", tags=["indexing"])


@router.post("", response_model=IndexResponse)
async def index_article(
    data: IndexRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[Optional[CurrentUser], Depends(require_auth_or_dev)] = None,
):
    await enforce_rate_limit(req, index_limiter, "index")
    container = get_container()
    article_id, job_id = await container.indexing_service.index_new_article(
        db,
        title=data.title,
        content=data.content,
        author=data.author,
        source=data.source,
        source_url=data.source_url,
        category=data.category,
        language=data.language,
        published_at=data.published_at,
    )

    index_article_task.delay(str(article_id), str(job_id))

    return IndexResponse(
        article_id=article_id,
        job_id=job_id,
        status="queued",
        message="Article queued for indexing",
    )


@router.post("/sync", response_model=IndexResponse)
async def index_article_sync(
    data: IndexRequest,
    req: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[Optional[CurrentUser], Depends(require_auth_or_dev)] = None,
):
    await enforce_rate_limit(req, index_limiter, "index")
    container = get_container()
    article_id, job_id = await container.indexing_service.index_new_article(
        db,
        title=data.title,
        content=data.content,
        author=data.author,
        source=data.source,
        source_url=data.source_url,
        category=data.category,
        language=data.language,
        published_at=data.published_at,
    )

    success = await container.indexing_service.index_article(db, article_id, job_id)
    if not success:
        raise HTTPException(status_code=500, detail="Indexing failed")

    return IndexResponse(
        article_id=article_id,
        job_id=job_id,
        status="completed",
        message="Article indexed successfully",
    )
