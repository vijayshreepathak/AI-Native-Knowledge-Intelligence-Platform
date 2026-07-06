"""Named entity search service."""

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import Article, Entity, EntityMention, IndexStatus

logger = logging.getLogger(__name__)


class EntitySearchService:
    async def search(
        self,
        session: AsyncSession,
        query: str,
        entity_ids: Optional[List[UUID]] = None,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        query_lower = query.lower().strip()
        words = query_lower.split()

        conditions = [
            func.lower(Entity.canonical_name).contains(query_lower),
            Entity.aliases.any(query_lower),
        ]
        for word in words:
            if len(word) > 2:
                conditions.append(func.lower(Entity.canonical_name).contains(word))

        entity_result = await session.execute(
            select(Entity).where(or_(*conditions)).limit(20)
        )
        matched_entities = list(entity_result.scalars().all())

        if entity_ids:
            extra_result = await session.execute(
                select(Entity).where(Entity.id.in_(entity_ids))
            )
            matched_entities.extend(extra_result.scalars().all())

        if not matched_entities:
            return []

        entity_id_list = list({e.id for e in matched_entities})
        mention_query = (
            select(
                EntityMention.article_id,
                EntityMention.entity_id,
                EntityMention.mention_text,
                Entity.canonical_name,
                Entity.slug,
                Entity.entity_type,
                func.count(EntityMention.id).label("mention_count"),
            )
            .join(Entity, Entity.id == EntityMention.entity_id)
            .join(Article, Article.id == EntityMention.article_id)
            .where(
                EntityMention.entity_id.in_(entity_id_list),
                Article.index_status == IndexStatus.COMPLETED,
            )
            .group_by(
                EntityMention.article_id,
                EntityMention.entity_id,
                EntityMention.mention_text,
                Entity.canonical_name,
                Entity.slug,
                Entity.entity_type,
            )
        )

        if filters:
            if filters.get("source"):
                mention_query = mention_query.where(Article.source == filters["source"])
            if filters.get("author"):
                mention_query = mention_query.where(Article.author == filters["author"])
            if filters.get("category"):
                mention_query = mention_query.where(Article.category == filters["category"])
            if filters.get("language"):
                mention_query = mention_query.where(Article.language == filters["language"])

        result = await session.execute(mention_query.limit(limit * 3))
        rows = result.all()

        article_scores: Dict[str, Tuple[float, Dict]] = {}
        for row in rows:
            article_id = str(row.article_id)
            entity_info = {
                "id": str(row.entity_id),
                "name": row.canonical_name,
                "slug": row.slug,
                "type": row.entity_type.value,
                "mention_text": row.mention_text,
            }
            score = float(row.mention_count) * 2.0

            if article_id in article_scores:
                existing_score, existing_data = article_scores[article_id]
                existing_data["entities"].append(entity_info)
                article_scores[article_id] = (existing_score + score, existing_data)
            else:
                article_scores[article_id] = (score, {"entities": [entity_info]})

        return [
            (aid, score, data)
            for aid, (score, data) in sorted(
                article_scores.items(), key=lambda x: x[1][0], reverse=True
            )[:limit]
        ]
