"""Shared mappers for API responses."""

from typing import List, Optional
from uuid import UUID

from app.models.database import Article, EntityMention
from app.models.schemas import EntityMatch, EntityTypeEnum, SearchResultItem


def to_entity_match(mention: EntityMention) -> EntityMatch:
    return EntityMatch(
        id=mention.entity_id,
        name=mention.entity.canonical_name,
        slug=mention.entity.slug,
        entity_type=EntityTypeEnum(mention.entity.entity_type.value),
        mention_text=mention.mention_text,
    )


def to_search_result_item(
    article: Article,
    *,
    snippet: Optional[str] = None,
    highlighted_snippet: Optional[str] = None,
    score: float = 0.0,
    semantic_score: float = 0.0,
    keyword_score: float = 0.0,
    entity_score: float = 0.0,
    graph_score: float = 0.0,
    matched_entities: Optional[List[EntityMatch]] = None,
    explanation: Optional[dict] = None,
) -> SearchResultItem:
    return SearchResultItem(
        id=article.id,
        title=article.title,
        slug=article.slug,
        snippet=snippet or article.summary or article.content[:300],
        highlighted_snippet=highlighted_snippet,
        author=article.author,
        source=article.source,
        category=article.category,
        language=article.language,
        published_at=article.published_at,
        reading_time_minutes=article.reading_time_minutes,
        score=round(score, 4),
        semantic_score=round(semantic_score, 4),
        keyword_score=round(keyword_score, 4),
        entity_score=round(entity_score, 4),
        graph_score=round(graph_score, 4),
        matched_entities=matched_entities or [],
        source_url=article.source_url,
        explanation=explanation,
    )
