"""Canonical entity resolution engine."""

import logging
import re
from difflib import SequenceMatcher
from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import Entity, EntityType
from app.utils.text import normalize_query

logger = logging.getLogger(__name__)

ENTITY_ALIASES_REGISTRY: dict[str, str] = {
    "virat": "Virat Kohli",
    "king kohli": "Virat Kohli",
    "vk18": "Virat Kohli",
    "vk": "Virat Kohli",
    "kohli": "Virat Kohli",
    "google": "Google",
    "alphabet": "Google",
    "openai": "OpenAI",
    "msft": "Microsoft",
    "ms": "Microsoft",
}


class EntityResolutionEngine:
    SIMILARITY_THRESHOLD = 0.82

    async def resolve(
        self,
        session: AsyncSession,
        mention: str,
        entity_type: Optional[EntityType] = None,
    ) -> Tuple[Optional[Entity], float]:
        normalized = mention.strip()
        lower = normalized.lower()

        if lower in ENTITY_ALIASES_REGISTRY:
            canonical = ENTITY_ALIASES_REGISTRY[lower]
            entity = await self._find_by_name(session, canonical, entity_type)
            if entity:
                return entity, 0.99

        entity = await self._find_by_name(session, normalized, entity_type)
        if entity:
            return entity, 1.0

        entity = await self._find_by_alias(session, lower)
        if entity:
            return entity, 0.95

        fuzzy_match = await self._fuzzy_match(session, normalized, entity_type)
        if fuzzy_match:
            return fuzzy_match

        return None, 0.0

    async def resolve_batch(
        self,
        session: AsyncSession,
        mentions: List[str],
    ) -> dict[str, Tuple[Optional[Entity], float]]:
        results = {}
        for mention in mentions:
            results[mention] = await self.resolve(session, mention)
        return results

    async def _find_by_name(
        self,
        session: AsyncSession,
        name: str,
        entity_type: Optional[EntityType] = None,
    ) -> Optional[Entity]:
        query = select(Entity).where(func.lower(Entity.canonical_name) == name.lower())
        if entity_type:
            query = query.where(Entity.entity_type == entity_type)
        result = await session.execute(query)
        return result.scalar_one_or_none()

    async def _find_by_alias(self, session: AsyncSession, alias: str) -> Optional[Entity]:
        result = await session.execute(
            select(Entity).where(
                or_(
                    Entity.aliases.any(alias),
                    func.lower(Entity.canonical_name) == alias,
                )
            )
        )
        return result.scalar_one_or_none()

    async def _fuzzy_match(
        self,
        session: AsyncSession,
        name: str,
        entity_type: Optional[EntityType] = None,
    ) -> Optional[Tuple[Entity, float]]:
        pattern = f"%{name[:4]}%"
        query = select(Entity).where(func.lower(Entity.canonical_name).like(pattern.lower()))
        if entity_type:
            query = query.where(Entity.entity_type == entity_type)
        result = await session.execute(query.limit(50))
        candidates = list(result.scalars().all())

        best_entity = None
        best_score = 0.0
        name_lower = name.lower()

        for entity in candidates:
            score = SequenceMatcher(None, name_lower, entity.canonical_name.lower()).ratio()
            for alias in entity.aliases or []:
                alias_score = SequenceMatcher(None, name_lower, alias.lower()).ratio()
                score = max(score, alias_score)
            if score > best_score and score >= self.SIMILARITY_THRESHOLD:
                best_score = score
                best_entity = entity

        if best_entity:
            return best_entity, best_score
        return None

    def register_alias(self, alias: str, canonical: str) -> None:
        ENTITY_ALIASES_REGISTRY[alias.lower()] = canonical

    async def merge_entities(
        self,
        session: AsyncSession,
        source_id: UUID,
        target_id: UUID,
    ) -> Entity:
        source_result = await session.execute(select(Entity).where(Entity.id == source_id))
        target_result = await session.execute(select(Entity).where(Entity.id == target_id))
        source = source_result.scalar_one_or_none()
        target = target_result.scalar_one_or_none()

        if not source or not target:
            raise ValueError("Source or target entity not found")

        aliases = set(target.aliases or [])
        aliases.add(source.canonical_name)
        aliases.update(source.aliases or [])
        target.aliases = list(aliases)
        target.mention_count += source.mention_count
        await session.flush()
        return target
