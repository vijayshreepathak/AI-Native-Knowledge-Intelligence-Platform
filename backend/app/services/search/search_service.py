"""Hybrid search orchestration service."""

import asyncio
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.redis import get_redis
from app.core.telemetry import SEARCH_LATENCY, SEARCH_REQUESTS, track_latency
from app.mappers.search_mapper import to_search_result_item
from app.models.schemas import (
    EntityMatch,
    EntityTypeEnum,
    SearchFilters,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SortOrder,
)
from app.repositories.article_repository import ArticleRepository
from app.repositories.entity_repository import EntityRepository
from app.repositories.history_repository import HistoryRepository
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.graph.knowledge_graph import KnowledgeGraphService
from app.services.search.bm25_service import BM25SearchService
from app.services.search.entity_search_service import EntitySearchService
from app.services.search.explainability import ExplainabilityEngine
from app.services.search.query_processor import QueryProcessor
from app.services.search.reranker_service import RerankerService
from app.services.search.rrf import reciprocal_rank_fusion
from app.services.search.vector_service import VectorSearchService

logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=4)


class SearchService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.bm25 = BM25SearchService(settings)
        self.vector = VectorSearchService(settings)
        self.entity_search = EntitySearchService()
        self.reranker = RerankerService(settings)
        self.embeddings = EmbeddingService(settings)
        self.graph = KnowledgeGraphService(settings)
        self.query_processor = QueryProcessor()
        self.explainer = ExplainabilityEngine()
        self.article_repo = ArticleRepository()
        self.entity_repo = EntityRepository()
        self.history_repo = HistoryRepository()

    async def _safe_graph_search(self, entity_ids: List[str], limit: int = 50):
        try:
            return await self.graph.search_by_graph(entity_ids, limit=limit)
        except Exception as exc:
            logger.warning("Graph search skipped: %s", exc)
            return []

    def _cache_key(self, request: SearchRequest) -> str:
        data = request.model_dump(mode="json")
        return f"search:{hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()}"

    async def _get_cached(self, key: str) -> Optional[SearchResponse]:
        try:
            redis = await get_redis()
            cached = await redis.get(key)
            if cached:
                data = json.loads(cached)
                data["cache_hit"] = True
                return SearchResponse(**data)
        except Exception as e:
            logger.warning("Cache read error: %s", e)
        return None

    async def _set_cache(self, key: str, response: SearchResponse) -> None:
        try:
            redis = await get_redis()
            await redis.setex(
                key,
                self.settings.search_cache_ttl,
                response.model_dump_json(),
            )
        except Exception as e:
            logger.warning("Cache write error: %s", e)

    def _generate_related_questions(self, query: str, intent: str) -> List[str]:
        base = query.strip("?").strip()
        templates = {
            "person_lookup": [
                f"What are the latest news about {base}?",
                f"What is the background of {base}?",
                f"Who is related to {base}?",
            ],
            "location_lookup": [
                f"What events happened in {base}?",
                f"What companies are based in {base}?",
            ],
            "general": [
                f"Latest developments in {base}",
                f"How does {base} work?",
                f"What are the benefits of {base}?",
            ],
        }
        return templates.get(intent, templates["general"])[:3]

    def _highlight_text(self, text: str, query: str) -> str:
        words = [re.escape(w) for w in query.split() if len(w) > 2]
        if not words:
            return text
        pattern = re.compile(f"({'|'.join(words)})", re.IGNORECASE)
        return pattern.sub(r"<mark>\1</mark>", text[:500])

    async def search(
        self,
        session: AsyncSession,
        request: SearchRequest,
        user_id: Optional[str] = None,
    ) -> SearchResponse:
        start = time.perf_counter()
        cache_key = self._cache_key(request)
        cached = await self._get_cached(cache_key)
        if cached:
            if user_id:
                await self.history_repo.add(
                    session, user_id, request.query,
                    request.filters.model_dump(mode="json"),
                    cached.total, cached.latency_ms,
                )
            return cached

        processed = self.query_processor.process(request.query)
        rewritten = processed.expanded
        intent = processed.intent.value
        did_you_mean = processed.did_you_mean
        filter_dict = request.filters.model_dump(mode="json", exclude_none=True)

        entity_ids_for_graph: List[str] = []
        if request.filters.entity_id:
            entity_ids_for_graph.append(str(request.filters.entity_id))
        else:
            resolved = await self.entity_repo.search_entities(session, request.query, limit=5)
            entity_ids_for_graph = [str(e.id) for e in resolved]

        loop = asyncio.get_event_loop()
        with track_latency("embedding"):
            embedding = await loop.run_in_executor(
                _executor, self.embeddings.encode_query, rewritten
            )

        with track_latency("retrieval"):
            bm25_task = self.bm25.search(rewritten, filter_dict, size=100)
            vector_task = self.vector.search(embedding, filter_dict, limit=100)
            entity_task = self.entity_search.search(
                session, rewritten,
                entity_ids=[request.filters.entity_id] if request.filters.entity_id else None,
                filters=filter_dict, limit=100,
            )
            graph_task = self._safe_graph_search(entity_ids_for_graph, limit=50)

            bm25_results, vector_results, entity_results, graph_results = await asyncio.gather(
                bm25_task, vector_task, entity_task, graph_task
            )

        bm25_ranked = [(doc_id, score) for doc_id, score, _ in bm25_results]
        vector_ranked = [(doc_id, score) for doc_id, score, _ in vector_results]
        entity_ranked = [(doc_id, score) for doc_id, score, _ in entity_results]
        graph_ranked = [(doc_id, score) for doc_id, score, _ in graph_results]

        rank_maps = {
            "keyword": {doc_id: i + 1 for i, (doc_id, _) in enumerate(bm25_ranked)},
            "semantic": {doc_id: i + 1 for i, (doc_id, _) in enumerate(vector_ranked)},
            "entity": {doc_id: i + 1 for i, (doc_id, _) in enumerate(entity_ranked)},
            "graph": {doc_id: i + 1 for i, (doc_id, _) in enumerate(graph_ranked)},
        }

        merged = reciprocal_rank_fusion(
            [bm25_ranked, vector_ranked, entity_ranked, graph_ranked],
            k=self.settings.rrf_k,
        )

        score_map: Dict[str, Dict[str, float]] = {}
        highlight_map: Dict[str, Dict] = {}
        entity_map: Dict[str, List] = {}
        snippet_map: Dict[str, str] = {}
        rrf_map: Dict[str, float] = {doc_id: score for doc_id, score in merged}

        for doc_id, score, meta in bm25_results:
            score_map.setdefault(doc_id, {})["keyword"] = score
            highlight_map[doc_id] = meta.get("highlight", {})
            snippet_map[doc_id] = meta.get("source", {}).get("content", "")[:300]

        for doc_id, score, meta in vector_results:
            score_map.setdefault(doc_id, {})["semantic"] = score
            if doc_id not in snippet_map:
                snippet_map[doc_id] = meta.get("chunk_content", "")

        for doc_id, score, meta in entity_results:
            score_map.setdefault(doc_id, {})["entity"] = score
            entity_map[doc_id] = meta.get("entities", [])

        for doc_id, score, _ in graph_results:
            score_map.setdefault(doc_id, {})["graph"] = score

        candidates = []
        for doc_id, rrf_score in merged[:100]:
            snippet = snippet_map.get(doc_id, "")
            candidates.append((doc_id, f"{request.query} {snippet[:200]}", rrf_score))

        with track_latency("rerank"):
            reranked_all = await loop.run_in_executor(
                _executor,
                lambda: self.reranker.rerank(request.query, candidates, top_k=100),
            )

        if request.filters.sort == SortOrder.DATE_DESC:
            reranked_all = await self._sort_by_date(session, reranked_all, reverse=True)
        elif request.filters.sort == SortOrder.DATE_ASC:
            reranked_all = await self._sort_by_date(session, reranked_all, reverse=False)

        total = len(reranked_all)
        start_idx = (request.page - 1) * request.page_size
        page_results = reranked_all[start_idx : start_idx + request.page_size]

        page_ids = []
        for doc_id, _ in page_results:
            try:
                page_ids.append(UUID(doc_id))
            except (ValueError, TypeError):
                continue

        articles = await self.article_repo.get_by_ids(session, page_ids)
        article_map = {str(a.id): a for a in articles}

        results: List[SearchResultItem] = []
        for doc_id, final_score in page_results:
            article = article_map.get(doc_id)
            if not article:
                continue

            scores = score_map.get(doc_id, {})
            highlights = highlight_map.get(doc_id, {})
            highlighted = (
                highlights.get("content", [None])[0]
                or highlights.get("title", [None])[0]
                or highlights.get("summary", [None])[0]
                or self._highlight_text(article.content[:300], request.query)
            )

            matched_entities = self._build_entity_matches(doc_id, entity_map, article)

            explanation = self.explainer.explain(
                doc_id=doc_id,
                final_score=final_score,
                rrf_score=rrf_map.get(doc_id, 0.0),
                rerank_score=final_score,
                scores={
                    "keyword": scores.get("keyword", 0.0),
                    "semantic": scores.get("semantic", 0.0),
                    "entity": scores.get("entity", 0.0),
                    "graph": scores.get("graph", 0.0),
                },
                ranks={
                    "keyword": rank_maps["keyword"].get(doc_id),
                    "semantic": rank_maps["semantic"].get(doc_id),
                    "entity": rank_maps["entity"].get(doc_id),
                    "graph": rank_maps["graph"].get(doc_id),
                },
            )

            results.append(
                to_search_result_item(
                    article,
                    snippet=article.summary or article.content[:300],
                    highlighted_snippet=highlighted,
                    score=final_score,
                    semantic_score=scores.get("semantic", 0.0),
                    keyword_score=scores.get("keyword", 0.0),
                    entity_score=scores.get("entity", 0.0),
                    graph_score=scores.get("graph", 0.0),
                    matched_entities=matched_entities,
                    explanation=explanation.to_dict(),
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000
        total_pages = max(1, (total + request.page_size - 1) // request.page_size)

        SEARCH_REQUESTS.labels(intent=intent, cache_hit="false").inc()
        SEARCH_LATENCY.labels(stage="total").observe(latency_ms / 1000)

        response = SearchResponse(
            query=request.query,
            rewritten_query=rewritten if rewritten != request.query else None,
            did_you_mean=did_you_mean,
            intent=intent,
            results=results,
            total=total,
            page=request.page,
            page_size=request.page_size,
            total_pages=total_pages,
            latency_ms=round(latency_ms, 2),
            cache_hit=False,
            related_questions=self._generate_related_questions(request.query, intent),
            query_classification={
                "intent": intent,
                "confidence": processed.classification_confidence,
                "synonyms_added": processed.synonyms_added,
                "entities_detected": processed.entities_detected,
            },
        )

        await self._set_cache(cache_key, response)

        if user_id:
            await self.history_repo.add(
                session, user_id, request.query,
                request.filters.model_dump(mode="json"),
                total, latency_ms,
            )

        return response

    def _build_entity_matches(self, doc_id, entity_map, article) -> List[EntityMatch]:
        matched_entities = []
        for ent in entity_map.get(doc_id, []):
            try:
                matched_entities.append(
                    EntityMatch(
                        id=UUID(ent["id"]),
                        name=ent["name"],
                        slug=ent.get("slug"),
                        entity_type=EntityTypeEnum(ent["type"]),
                        mention_text=ent.get("mention_text"),
                    )
                )
            except (ValueError, KeyError):
                continue
        for mention in article.entity_mentions[:5]:
            if not any(me.id == mention.entity_id for me in matched_entities):
                matched_entities.append(
                    EntityMatch(
                        id=mention.entity_id,
                        name=mention.entity.canonical_name,
                        slug=mention.entity.slug,
                        entity_type=EntityTypeEnum(mention.entity.entity_type.value),
                        mention_text=mention.mention_text,
                    )
                )
        seen: set[tuple[str, str]] = set()
        deduped: List[EntityMatch] = []
        for me in matched_entities:
            key = (str(me.id), me.mention_text or me.name)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(me)
        return deduped

    async def _sort_by_date(
        self, session: AsyncSession, ranked: List[tuple], reverse: bool
    ) -> List[tuple]:
        ids = []
        for doc_id, score in ranked:
            try:
                ids.append(UUID(doc_id))
            except (ValueError, TypeError):
                continue
        articles = await self.article_repo.get_by_ids(session, ids)
        date_map = {str(a.id): a.published_at for a in articles}
        return sorted(
            ranked,
            key=lambda x: date_map.get(x[0]) or "",
            reverse=reverse,
        )
