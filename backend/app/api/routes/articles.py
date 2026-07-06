"""Article API routes."""

from typing import Annotated, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.container import get_container
from app.core.database import get_db
from app.models.schemas import (
    ArticleCreate,
    ArticleResponse,
    EntityMatch,
    EntityTypeEnum,
    SearchResultItem,
)

router = APIRouter(prefix="/articles", tags=["articles"])


def _article_to_response(article, related=None) -> ArticleResponse:
    entities = [
        EntityMatch(
            id=m.entity_id,
            name=m.entity.canonical_name,
            slug=m.entity.slug,
            entity_type=EntityTypeEnum(m.entity.entity_type.value),
            mention_text=m.mention_text,
        )
        for m in article.entity_mentions
    ]
    related_items = []
    if related:
        for r in related:
            related_items.append(
                SearchResultItem(
                    id=r.id,
                    title=r.title,
                    slug=r.slug,
                    snippet=r.summary or r.content[:200],
                    author=r.author,
                    source=r.source,
                    category=r.category,
                    language=r.language,
                    published_at=r.published_at,
                    reading_time_minutes=r.reading_time_minutes,
                )
            )

    return ArticleResponse(
        id=article.id,
        title=article.title,
        slug=article.slug,
        content=article.content,
        summary=article.summary,
        author=article.author,
        source=article.source,
        source_url=article.source_url,
        category=article.category,
        language=article.language,
        reading_time_minutes=article.reading_time_minutes,
        published_at=article.published_at,
        keywords=article.keywords or [],
        headings=article.headings or [],
        index_status=article.index_status.value,
        created_at=article.created_at,
        updated_at=article.updated_at,
        entities=entities,
        related_articles=related_items,
    )


@router.get("", response_model=list[ArticleResponse])
async def list_articles(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    container = get_container()
    articles, _ = await container.article_repository.list_articles(db, page, page_size, category)
    return [_article_to_response(a) for a in articles]


@router.get("/{slug}", response_model=ArticleResponse)
async def get_article(
    slug: str,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    container = get_container()
    article = await container.article_repository.get_by_slug(db, slug)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")
    related = await container.article_repository.get_related(db, article.id)
    return _article_to_response(article, related)


@router.post("", response_model=ArticleResponse)
async def create_article(
    data: ArticleCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    container = get_container()
    article = await container.article_repository.create(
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
    return _article_to_response(article)
