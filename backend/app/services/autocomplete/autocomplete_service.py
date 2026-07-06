"""Autocomplete with Trie and Redis cache."""

import json
import logging
from typing import Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.redis import get_redis
from app.models.schemas import EntityTypeEnum, SuggestionItem, SuggestionsResponse
from app.repositories.entity_repository import EntityRepository
from app.repositories.history_repository import HistoryRepository
from app.services.search.bm25_service import BM25SearchService

logger = logging.getLogger(__name__)


class TrieNode:
    def __init__(self):
        self.children: Dict[str, TrieNode] = {}
        self.is_end: bool = False
        self.frequency: int = 0


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str, frequency: int = 1) -> None:
        node = self.root
        for char in word.lower():
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_end = True
        node.frequency += frequency

    def search_prefix(self, prefix: str, limit: int = 10) -> List[tuple[str, int]]:
        node = self.root
        for char in prefix.lower():
            if char not in node.children:
                return []
            node = node.children[char]

        results: List[tuple[str, int]] = []
        self._collect(node, prefix.lower(), results, limit)
        return sorted(results, key=lambda x: x[1], reverse=True)[:limit]

    def _collect(
        self,
        node: TrieNode,
        prefix: str,
        results: List[tuple[str, int]],
        limit: int,
    ) -> None:
        if len(results) >= limit:
            return
        if node.is_end:
            results.append((prefix, node.frequency))
        for char, child in node.children.items():
            self._collect(child, prefix + char, results, limit)


class AutocompleteService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.trie = Trie()
        self.entity_repo = EntityRepository()
        self.history_repo = HistoryRepository()
        self.bm25 = BM25SearchService(settings)
        self._initialized = False

    async def _ensure_trie(self, session: AsyncSession) -> None:
        if self._initialized:
            return
        popular = await self.history_repo.get_popular(session, limit=100)
        for item in popular:
            self.trie.insert(item.query, item.search_count)
        entities = await self.entity_repo.get_top_entities(session, limit=200)
        for entity in entities:
            self.trie.insert(entity.canonical_name, entity.mention_count)
            for alias in entity.aliases or []:
                self.trie.insert(alias, entity.mention_count // 2)
        self._initialized = True

    async def get_suggestions(
        self,
        session: AsyncSession,
        query: str,
        user_id: Optional[str] = None,
        limit: int = 10,
    ) -> SuggestionsResponse:
        cache_key = f"suggest:{query.lower()}"
        try:
            redis = await get_redis()
            cached = await redis.get(cache_key)
            if cached:
                return SuggestionsResponse(**json.loads(cached))
        except Exception:
            pass

        await self._ensure_trie(session)
        suggestions: List[SuggestionItem] = []

        if len(query) >= 1:
            trie_results = self.trie.search_prefix(query, limit=5)
            for text, freq in trie_results:
                suggestions.append(
                    SuggestionItem(text=text, type="keyword", score=float(freq))
                )

            entities = await self.entity_repo.search_entities(session, query, limit=5)
            for entity in entities:
                suggestions.append(
                    SuggestionItem(
                        text=entity.canonical_name,
                        type="entity",
                        entity_id=entity.id,
                        entity_type=EntityTypeEnum(entity.entity_type.value),
                        score=float(entity.mention_count),
                    )
                )

        if user_id:
            recent = await self.history_repo.get_recent(session, user_id, limit=5)
            for entry in recent:
                if query.lower() in entry.query.lower() or not query:
                    suggestions.append(
                        SuggestionItem(text=entry.query, type="recent", score=1.0)
                    )

        popular = await self.history_repo.get_popular(session, limit=5)
        for item in popular:
            if query.lower() in item.query.lower() or not query:
                suggestions.append(
                    SuggestionItem(text=item.query, type="popular", score=float(item.search_count))
                )

        seen = set()
        unique: List[SuggestionItem] = []
        for s in suggestions:
            key = s.text.lower()
            if key not in seen:
                seen.add(key)
                unique.append(s)

        response = SuggestionsResponse(query=query, suggestions=unique[:limit])

        try:
            redis = await get_redis()
            await redis.setex(
                cache_key,
                self.settings.suggestion_cache_ttl,
                response.model_dump_json(),
            )
        except Exception:
            pass

        return response

    def add_to_trie(self, query: str, frequency: int = 1) -> None:
        self.trie.insert(query, frequency)
