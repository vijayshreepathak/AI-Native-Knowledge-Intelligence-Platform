"""Suggestions, bookmarks, history, AI, and admin routes."""

from typing import Annotated, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import CurrentUser, get_current_user, require_user
from app.core.container import get_container
from app.core.database import get_db
from app.models.schemas import (
    AIRequest,
    AIResponse,
    AnalyticsResponse,
    BookmarkCreate,
    BookmarkResponse,
    EntityBrief,
    EntityTypeEnum,
    HistoryResponse,
    SearchResultItem,
    SuggestionsResponse,
)
from app.services.ai.ai_service import AIService
from app.core.rbac import require_admin

router = APIRouter(tags=["misc"])


@router.get("/suggestions", response_model=SuggestionsResponse)
async def get_suggestions(
    q: str = Query("", max_length=200),
    limit: int = Query(10, ge=1, le=20),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)] = None,
):
    container = get_container()
    user_id = user.user_id if user else None
    return await container.autocomplete_service.get_suggestions(db, q, user_id, limit)


@router.get("/history", response_model=List[HistoryResponse])
async def get_history(
    limit: int = Query(20, ge=1, le=100),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    entries = await container.history_repository.get_recent(db, user.user_id, limit)
    return [
        HistoryResponse(
            id=e.id,
            query=e.query,
            filters=e.filters or {},
            result_count=e.result_count,
            created_at=e.created_at,
        )
        for e in entries
    ]


@router.delete("/history/{history_id}")
async def delete_history(
    history_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    deleted = await container.history_repository.delete(db, user.user_id, history_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History entry not found")
    return {"status": "deleted"}


@router.delete("/history")
async def clear_history(
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    count = await container.history_repository.clear(db, user.user_id)
    return {"status": "cleared", "count": count}


@router.get("/bookmarks", response_model=List[BookmarkResponse])
async def get_bookmarks(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    rows = await container.bookmark_repository.get_with_articles(db, user.user_id, page, page_size)
    return [
        BookmarkResponse(
            id=bookmark.id,
            article_id=bookmark.article_id,
            article=SearchResultItem(
                id=article.id,
                title=article.title,
                slug=article.slug,
                snippet=article.summary or article.content[:200],
                author=article.author,
                source=article.source,
                published_at=article.published_at,
                reading_time_minutes=article.reading_time_minutes,
            ),
            notes=bookmark.notes,
            created_at=bookmark.created_at,
        )
        for bookmark, article in rows
    ]


@router.post("/bookmarks", response_model=BookmarkResponse)
async def create_bookmark(
    data: BookmarkCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    bookmark = await container.bookmark_repository.create(
        db, user.user_id, data.article_id, data.notes
    )
    article = await container.article_repository.get_by_id(db, data.article_id)
    article_item = None
    if article:
        article_item = SearchResultItem(
            id=article.id,
            title=article.title,
            slug=article.slug,
            snippet=article.summary or article.content[:200],
            author=article.author,
            source=article.source,
            published_at=article.published_at,
            reading_time_minutes=article.reading_time_minutes,
        )
    return BookmarkResponse(
        id=bookmark.id,
        article_id=bookmark.article_id,
        article=article_item,
        notes=bookmark.notes,
        created_at=bookmark.created_at,
    )


@router.delete("/bookmarks/{bookmark_id}")
async def delete_bookmark(
    bookmark_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[CurrentUser, Depends(require_user)] = None,
):
    container = get_container()
    deleted = await container.bookmark_repository.delete(db, user.user_id, bookmark_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Bookmark not found")
    return {"status": "deleted"}


@router.post("/ai", response_model=AIResponse)
async def ai_action(
    data: AIRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    ai = AIService()
    if data.action == "summarize":
        return await ai.summarize(db, data.article_ids)
    elif data.action == "compare":
        return await ai.compare(db, data.article_ids)
    elif data.action == "timeline":
        return await ai.generate_timeline(db, data.article_ids)
    elif data.action == "report":
        return await ai.generate_report(db, data.query or "", data.article_ids)
    elif data.action == "rewrite":
        return await ai.rewrite_query(data.query or "")
    raise HTTPException(status_code=400, detail=f"Unknown action: {data.action}")


@router.get("/trending")
async def get_trending(
    limit: int = Query(10, ge=1, le=50),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    container = get_container()
    trending = await container.history_repository.get_trending(db, limit)
    return [{"query": t.query, "count": t.search_count} for t in trending]


@router.get("/admin/analytics", response_model=AnalyticsResponse)
async def get_analytics(
    db: Annotated[AsyncSession, Depends(get_db)],
    _admin: Annotated[CurrentUser, Depends(require_admin)] = None,
):
    container = get_container()
    status_counts = await container.article_repository.count_by_status(db)
    total_articles = await container.article_repository.total_count(db)
    total_entities = await container.entity_repository.total_count(db)
    total_searches = await container.history_repository.total_searches(db)
    avg_latency = await container.history_repository.avg_latency(db)
    top_entities = await container.entity_repository.get_top_entities(db, 10)
    top_keywords = await container.history_repository.top_keywords(db, 20)
    ner_stats = await container.entity_repository.count_by_type(db)

    return AnalyticsResponse(
        total_articles=total_articles,
        indexed_articles=status_counts.get("completed", 0),
        failed_indexing=status_counts.get("failed", 0),
        total_entities=total_entities,
        total_searches=total_searches,
        avg_search_latency_ms=round(avg_latency, 2),
        cache_hit_rate=0.0,
        top_entities=[
            EntityBrief(
                id=e.id,
                canonical_name=e.canonical_name,
                slug=e.slug,
                entity_type=EntityTypeEnum(e.entity_type.value),
                mention_count=e.mention_count,
            )
            for e in top_entities
        ],
        top_keywords=[{"query": k.query, "count": k.search_count} for k in top_keywords],
        ner_statistics=ner_stats,
        embedding_latency_ms=0.0,
        indexing_queue_size=status_counts.get("pending", 0) + status_counts.get("processing", 0),
        trending_entities=[
            EntityBrief(
                id=e.id,
                canonical_name=e.canonical_name,
                slug=e.slug,
                entity_type=EntityTypeEnum(e.entity_type.value),
                mention_count=e.mention_count,
            )
            for e in top_entities[:5]
        ],
        search_funnel={
            "total_searches": total_searches,
            "indexed_articles": status_counts.get("completed", 0),
            "total_entities": total_entities,
        },
    )


@router.get("/export/{format}")
async def export_results(
    format: str,
    q: str = Query(...),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    from app.models.schemas import SearchRequest

    container = get_container()
    response = await container.search_service.search(db, SearchRequest(query=q))

    if format == "csv":
        lines = ["title,source,author,score,published_at,url"]
        for r in response.results:
            lines.append(
                f'"{r.title}","{r.source or ""}","{r.author or ""}",{r.score},'
                f'"{r.published_at or ""}","{r.source_url or ""}"'
            )
        content = "\n".join(lines)
        return Response(content=content, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="search-{q[:30]}.csv"'})

    elif format == "markdown":
        lines = [f"# Search Results: {q}\n", f"Found {response.total} results in {response.latency_ms}ms\n"]
        for i, r in enumerate(response.results, 1):
            lines.append(f"## {i}. {r.title}")
            lines.append(f"- **Score:** {r.score} | **Source:** {r.source or 'N/A'}")
            lines.append(f"- {r.snippet}\n")
        content = "\n".join(lines)
        return Response(content=content, media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="search-{q[:30]}.md"'})

    raise HTTPException(status_code=400, detail="Supported formats: csv, markdown")
