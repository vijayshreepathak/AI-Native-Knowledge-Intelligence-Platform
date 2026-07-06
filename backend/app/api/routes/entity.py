"""Entity API routes."""

from typing import Annotated, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.container import get_container
from app.core.database import get_db
from app.models.database import Article, EntityMention
from app.models.schemas import EntityBrief, EntityMatch, EntityResponse, EntityTypeEnum, GraphEdge, GraphNode, GraphResponse, SearchResultItem
from app.services.graph.knowledge_graph import KnowledgeGraphService

router = APIRouter(prefix="/entity", tags=["entity"])


@router.get("/search")
async def search_entities(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    container = get_container()
    entities = await container.entity_repository.search_entities(db, q, limit)
    return [
        EntityBrief(
            id=e.id,
            canonical_name=e.canonical_name,
            slug=e.slug,
            entity_type=EntityTypeEnum(e.entity_type.value),
            mention_count=e.mention_count,
        )
        for e in entities
    ]


@router.get("/{slug}", response_model=EntityResponse)
async def get_entity(
    slug: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
):
    container = get_container()
    entity = await container.entity_repository.get_by_slug(db, slug)
    if not entity:
        raise HTTPException(status_code=404, detail="Entity not found")

    rows, total = await container.entity_repository.get_entity_articles(
        db, entity.id, page, page_size
    )

    articles = []
    for article, mention in rows:
        articles.append(
            SearchResultItem(
                id=article.id,
                title=article.title,
                slug=article.slug,
                snippet=article.summary or article.content[:200],
                author=article.author,
                source=article.source,
                category=article.category,
                language=article.language,
                published_at=article.published_at,
                reading_time_minutes=article.reading_time_minutes,
                matched_entities=[
                    EntityMatch(
                        id=entity.id,
                        name=entity.canonical_name,
                        slug=entity.slug,
                        entity_type=EntityTypeEnum(entity.entity_type.value),
                        mention_text=mention.mention_text,
                    )
                ],
            )
        )

    related = []
    seen = set()
    for rel in entity.relationships_from:
        target = rel.target_entity
        if target.id not in seen:
            seen.add(target.id)
            related.append(
                EntityBrief(
                    id=target.id,
                    canonical_name=target.canonical_name,
                    slug=target.slug,
                    entity_type=EntityTypeEnum(target.entity_type.value),
                    mention_count=target.mention_count,
                )
            )
    for rel in entity.relationships_to:
        source = rel.source_entity
        if source.id not in seen:
            seen.add(source.id)
            related.append(
                EntityBrief(
                    id=source.id,
                    canonical_name=source.canonical_name,
                    slug=source.slug,
                    entity_type=EntityTypeEnum(source.entity_type.value),
                    mention_count=source.mention_count,
                )
            )

    source_result = await db.execute(
        select(Article.source, func.count(Article.id).label("count"))
        .join(EntityMention, EntityMention.article_id == Article.id)
        .where(EntityMention.entity_id == entity.id, Article.source.isnot(None))
        .group_by(Article.source)
        .order_by(func.count(Article.id).desc())
        .limit(10)
    )
    top_sources = [{"source": row[0], "count": row[1]} for row in source_result.all()]

    timeline_result = await db.execute(
        select(Article.published_at, Article.title, Article.slug)
        .join(EntityMention, EntityMention.article_id == Article.id)
        .where(EntityMention.entity_id == entity.id, Article.published_at.isnot(None))
        .order_by(Article.published_at.desc())
        .limit(20)
    )
    timeline = [
        {
            "date": row[0].isoformat() if row[0] else None,
            "title": row[1],
            "slug": row[2],
        }
        for row in timeline_result.all()
    ]

    settings = get_settings()
    graph_svc = KnowledgeGraphService(settings)
    graph_data = await graph_svc.get_subgraph(str(entity.id), depth=2)
    graph = GraphResponse(
        nodes=[GraphNode(id=n["id"], name=n["name"], type=n.get("type", "Entity"), group=n.get("group", 0)) for n in graph_data.get("nodes", []) if n],
        edges=[GraphEdge(source=e["source"], target=e["target"], type=e.get("type", "RELATED_TO"), weight=e.get("weight", 1.0)) for e in graph_data.get("edges", []) if e],
        center_id=str(entity.id),
    )

    biography = entity.description or f"{entity.canonical_name} is a {entity.entity_type.value.lower()} mentioned in {entity.mention_count} articles across the Nexus knowledge base."
    occupation = None
    organization = None
    if entity.entity_type.value == "PERSON":
        occupation = "Public Figure"
    elif entity.entity_type.value == "ORG":
        organization = entity.canonical_name

    return EntityResponse(
        id=entity.id,
        canonical_name=entity.canonical_name,
        slug=entity.slug,
        entity_type=EntityTypeEnum(entity.entity_type.value),
        aliases=entity.aliases or [],
        description=entity.description,
        biography=biography,
        occupation=occupation,
        organization=organization,
        mention_count=entity.mention_count,
        citation_count=entity.mention_count,
        trending_score=min(100.0, entity.mention_count * 2.5),
        popularity_rank=None,
        articles=articles,
        related_entities=related[:10],
        top_sources=top_sources,
        timeline=timeline,
        graph=graph.model_dump(),
    )
