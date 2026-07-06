"""Entity repository with alias resolution."""

import re
import uuid
from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, select, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.database import Entity, EntityMention, EntityRelationship, EntityType


def slugify_entity(name: str) -> str:
    text = name.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:280]


class EntityRepository:
    async def find_or_create(
        self,
        session: AsyncSession,
        name: str,
        entity_type: EntityType,
        aliases: Optional[List[str]] = None,
    ) -> Tuple[Entity, bool]:
        normalized = name.strip()
        search_names = [normalized.lower()] + [a.lower() for a in (aliases or [])]

        result = await session.execute(
            select(Entity).where(
                or_(
                    func.lower(Entity.canonical_name).in_(search_names),
                    Entity.aliases.overlap([normalized] + (aliases or [])),
                )
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            new_aliases = set(existing.aliases or [])
            for alias in [normalized] + (aliases or []):
                if alias.lower() != existing.canonical_name.lower():
                    new_aliases.add(alias)
            existing.aliases = list(new_aliases)
            existing.mention_count += 1
            await session.flush()
            return existing, False

        slug = f"{slugify_entity(normalized)}-{uuid.uuid4().hex[:6]}"
        entity = Entity(
            canonical_name=normalized,
            slug=slug,
            entity_type=entity_type,
            aliases=aliases or [],
            mention_count=1,
        )
        session.add(entity)
        await session.flush()
        return entity, True

    async def get_by_id(self, session: AsyncSession, entity_id: UUID) -> Optional[Entity]:
        result = await session.execute(
            select(Entity)
            .options(
                selectinload(Entity.mentions),
                selectinload(Entity.relationships_from),
                selectinload(Entity.relationships_to),
            )
            .where(Entity.id == entity_id)
        )
        return result.scalar_one_or_none()

    async def get_by_slug(self, session: AsyncSession, slug: str) -> Optional[Entity]:
        result = await session.execute(
            select(Entity)
            .options(
                selectinload(Entity.mentions),
                selectinload(Entity.relationships_from),
                selectinload(Entity.relationships_to),
            )
            .where(Entity.slug == slug)
        )
        return result.scalar_one_or_none()

    async def add_mention(
        self,
        session: AsyncSession,
        entity_id: UUID,
        article_id: UUID,
        mention_text: str,
        start_offset: int = 0,
        end_offset: int = 0,
        confidence: float = 1.0,
    ) -> EntityMention:
        mention = EntityMention(
            entity_id=entity_id,
            article_id=article_id,
            mention_text=mention_text,
            start_offset=start_offset,
            end_offset=end_offset,
            confidence=confidence,
        )
        session.add(mention)
        await session.flush()
        return mention

    async def add_relationship(
        self,
        session: AsyncSession,
        source_id: UUID,
        target_id: UUID,
        relationship_type: str = "co_occurrence",
        weight: float = 1.0,
    ) -> None:
        if source_id == target_id:
            return
        result = await session.execute(
            select(EntityRelationship).where(
                EntityRelationship.source_entity_id == source_id,
                EntityRelationship.target_entity_id == target_id,
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            existing.weight += weight
        else:
            rel = EntityRelationship(
                source_entity_id=source_id,
                target_entity_id=target_id,
                relationship_type=relationship_type,
                weight=weight,
            )
            session.add(rel)
        await session.flush()

    async def search_entities(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 10,
    ) -> List[Entity]:
        pattern = f"%{query.lower()}%"
        result = await session.execute(
            select(Entity)
            .where(
                or_(
                    func.lower(Entity.canonical_name).like(pattern),
                    Entity.aliases.any(query),
                )
            )
            .order_by(Entity.mention_count.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_top_entities(self, session: AsyncSession, limit: int = 20) -> List[Entity]:
        result = await session.execute(
            select(Entity).order_by(Entity.mention_count.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def get_entity_articles(
        self,
        session: AsyncSession,
        entity_id: UUID,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[List, int]:
        from app.models.database import Article

        count_result = await session.execute(
            select(func.count(EntityMention.id)).where(EntityMention.entity_id == entity_id)
        )
        total = count_result.scalar() or 0

        result = await session.execute(
            select(Article, EntityMention)
            .join(EntityMention, EntityMention.article_id == Article.id)
            .where(EntityMention.entity_id == entity_id)
            .order_by(Article.published_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.all()), total

    async def total_count(self, session: AsyncSession) -> int:
        result = await session.execute(select(func.count(Entity.id)))
        return result.scalar() or 0

    async def count_by_type(self, session: AsyncSession) -> dict:
        result = await session.execute(
            select(Entity.entity_type, func.count(Entity.id)).group_by(Entity.entity_type)
        )
        return {str(t.value): c for t, c in result.all()}
