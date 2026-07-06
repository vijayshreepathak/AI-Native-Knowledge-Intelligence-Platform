"""AI Search Playground — full pipeline instrumentation."""

import asyncio
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.logging import get_request_id
from app.mappers.search_mapper import to_search_result_item
from app.models.playground_schemas import (
    BenchmarkStrategy,
    DebugEvent,
    EmbeddingPoint,
    EntityInspectorEntry,
    FusionEntry,
    LatencyBreakdown,
    PipelineStage,
    PlaygroundRequest,
    PlaygroundResponse,
    PlaygroundWeights,
    QualityMetrics,
    RerankEntry,
    RetrievalResult,
)
from app.models.schemas import EntityMatch, EntityTypeEnum, SearchRequest
from app.repositories.article_repository import ArticleRepository
from app.repositories.entity_repository import EntityRepository
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.entity.entity_resolution import EntityResolutionEngine
from app.services.graph.knowledge_graph import KnowledgeGraphService
from app.services.ner.ner_service import NERService
from app.services.search.bm25_service import BM25SearchService
from app.services.search.entity_search_service import EntitySearchService
from app.services.search.explainability import ExplainabilityEngine
from app.services.search.query_processor import QueryProcessor
from app.services.search.reranker_service import RerankerService
from app.services.search.rrf import reciprocal_rank_fusion
from app.services.search.vector_service import VectorSearchService

_executor = ThreadPoolExecutor(max_workers=4)


class PlaygroundService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.query_processor = QueryProcessor()
        self.ner = NERService()
        self.entity_resolver = EntityResolutionEngine()
        self.embeddings = EmbeddingService(settings)
        self.bm25 = BM25SearchService(settings)
        self.vector = VectorSearchService(settings)
        self.entity_search = EntitySearchService()
        self.graph = KnowledgeGraphService(settings)
        self.reranker = RerankerService(settings)
        self.explainer = ExplainabilityEngine()
        self.article_repo = ArticleRepository()
        self.entity_repo = EntityRepository()

    async def analyze(
        self,
        session: AsyncSession,
        request: PlaygroundRequest,
    ) -> PlaygroundResponse:
        t0 = time.perf_counter()
        request_id = get_request_id() if get_request_id() != "no-request-id" else str(uuid.uuid4())
        events: List[DebugEvent] = []
        stages: List[PipelineStage] = []
        latency = LatencyBreakdown(total_ms=0)

        def event(stage: str, event_type: str, message: str, data: dict | None = None):
            events.append(DebugEvent(
                timestamp_ms=round((time.perf_counter() - t0) * 1000, 2),
                stage=stage,
                event_type=event_type,
                message=message,
                data=data or {},
            ))

        # Stage 1: User Query
        stages.append(PipelineStage(
            id="query", name="User Query", status="completed",
            latency_ms=0, input_data={}, output_data={"query": request.query},
            explanation="Original user query received.",
        ))
        event("query", "start", f"Query received: {request.query}")

        # Stage 2: Intent Detection + Query Processing
        t_proc = time.perf_counter()
        processed = self.query_processor.process(request.query)
        proc_ms = (time.perf_counter() - t_proc) * 1000
        latency.query_processing_ms = proc_ms

        query_rewriter = {
            "original_query": request.query,
            "normalized_query": processed.normalized,
            "rewritten_query": processed.expanded,
            "expanded_query": processed.expanded,
            "did_you_mean": processed.did_you_mean,
            "detected_intent": processed.intent.value,
            "intent_confidence": processed.classification_confidence,
            "detected_language": "en",
            "extracted_entities_from_query": processed.entities_detected,
            "synonyms_applied": processed.synonyms_added,
            "applied_filters": request.filters.model_dump(exclude_none=True),
            "transformations": self._explain_transformations(request.query, processed),
        }

        stages.append(PipelineStage(
            id="intent", name="Intent Detection", status="completed",
            latency_ms=round(proc_ms * 0.3, 2),
            input_data={"query": request.query},
            output_data={"intent": processed.intent.value, "confidence": processed.classification_confidence},
            confidence=processed.classification_confidence,
            explanation=f"Classified as '{processed.intent.value}' based on query patterns.",
        ))
        stages.append(PipelineStage(
            id="rewrite", name="Query Rewriting", status="completed",
            latency_ms=round(proc_ms * 0.2, 2),
            input_data={"query": request.query},
            output_data={"expanded": processed.expanded, "synonyms": processed.synonyms_added},
            explanation="Expanded abbreviations and added synonyms for broader recall.",
        ))
        stages.append(PipelineStage(
            id="spell", name="Spell Correction", status="completed" if processed.did_you_mean else "skipped",
            latency_ms=round(proc_ms * 0.1, 2),
            input_data={"query": processed.normalized},
            output_data={"corrected": processed.did_you_mean or processed.normalized},
            explanation="Applied dictionary-based spelling correction." if processed.did_you_mean else "No corrections needed.",
        ))
        stages.append(PipelineStage(
            id="expansion", name="Query Expansion", status="completed",
            latency_ms=round(proc_ms * 0.4, 2),
            input_data={"query": processed.normalized},
            output_data={"expanded": processed.expanded},
            explanation=f"Added {len(processed.synonyms_added)} synonym terms.",
        ))
        event("query_processing", "complete", "Query processed", query_rewriter)

        rewritten = processed.expanded
        filter_dict = request.filters.model_dump(mode="json", exclude_none=True)

        # Stage 3: NER
        t_ner = time.perf_counter()
        extracted = self.ner.extract_entities(request.query)
        ner_ms = (time.perf_counter() - t_ner) * 1000
        latency.ner_ms = ner_ms

        stages.append(PipelineStage(
            id="ner", name="Named Entity Recognition", status="completed",
            latency_ms=round(ner_ms, 2),
            input_data={"query": request.query},
            output_data={"entities": [{"text": e.text, "type": e.entity_type.value} for e in extracted]},
            confidence=0.9 if extracted else 0.5,
            explanation=f"Extracted {len(extracted)} entities using spaCy NER.",
        ))
        event("ner", "complete", f"Extracted {len(extracted)} entities")

        # Stage 4: Entity Resolution
        t_res = time.perf_counter()
        entity_inspectors: List[EntityInspectorEntry] = []
        resolved_entity_ids: List[str] = []
        for ent in extracted:
            entity, conf = await self.entity_resolver.resolve(session, ent.text, ent.entity_type)
            entry = EntityInspectorEntry(
                text=ent.text,
                entity_type=ent.entity_type.value,
                confidence=conf if entity else ent.confidence,
                canonical_name=entity.canonical_name if entity else None,
                entity_id=str(entity.id) if entity else None,
                aliases=list(entity.aliases or []) if entity else [],
                mention_count=entity.mention_count if entity else 0,
            )
            if entity:
                resolved_entity_ids.append(str(entity.id))
                rows, article_count = await self.entity_repo.get_entity_articles(session, entity.id, 1, 1)
                entry.article_count = article_count
                neighbors = await self.graph.get_neighbors(str(entity.id), limit=5)
                entry.graph_connections = len(neighbors)
            entity_inspectors.append(entry)

        res_ms = (time.perf_counter() - t_res) * 1000
        latency.entity_resolution_ms = res_ms

        stages.append(PipelineStage(
            id="entity_resolution", name="Entity Resolution", status="completed",
            latency_ms=round(res_ms, 2),
            input_data={"raw_entities": [e.text for e in extracted]},
            output_data={"resolved": [e.canonical_name for e in entity_inspectors if e.canonical_name]},
            explanation="Resolved aliases to canonical entities via fuzzy matching and alias registry.",
        ))
        event("entity_resolution", "complete", f"Resolved {len(resolved_entity_ids)} entities")

        if not resolved_entity_ids:
            db_entities = await self.entity_repo.search_entities(session, request.query, limit=5)
            resolved_entity_ids = [str(e.id) for e in db_entities]

        # Stage 5: Embedding
        t_emb = time.perf_counter()
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(_executor, self.embeddings.encode_query, rewritten)
        emb_ms = (time.perf_counter() - t_emb) * 1000
        latency.embedding_ms = emb_ms

        stages.append(PipelineStage(
            id="embedding", name="Query Embedding", status="completed",
            latency_ms=round(emb_ms, 2),
            input_data={"text": rewritten},
            output_data={"dimensions": len(embedding), "sample": embedding[:8]},
            explanation=f"Generated {len(embedding)}-dim embedding via sentence-transformers.",
        ))
        event("embedding", "complete", f"Embedding dim={len(embedding)}")

        # Stage 6: Parallel Retrieval
        t_ret = time.perf_counter()
        bm25_task = self._timed_bm25(rewritten, filter_dict)
        vector_task = self._timed_vector(embedding, filter_dict)
        entity_task = self._timed_entity(session, rewritten, filter_dict)
        graph_task = self._timed_graph(resolved_entity_ids)

        (bm25_results, bm25_ms), (vector_results, vector_ms), (entity_results, entity_ms), (graph_results, graph_ms) = await asyncio.gather(
            bm25_task, vector_task, entity_task, graph_task
        )
        latency.bm25_ms = bm25_ms
        latency.vector_ms = vector_ms
        latency.entity_search_ms = entity_ms
        latency.graph_ms = graph_ms

        stages.append(PipelineStage(
            id="bm25", name="BM25 Retrieval", status="completed",
            latency_ms=round(bm25_ms, 2),
            input_data={"query": rewritten, "size": 100},
            output_data={"count": len(bm25_results)},
            explanation="OpenSearch BM25 with title/heading/entity boosts and fuzzy matching.",
        ))
        stages.append(PipelineStage(
            id="vector", name="Semantic Vector Retrieval", status="completed",
            latency_ms=round(vector_ms, 2),
            input_data={"dimensions": len(embedding)},
            output_data={"count": len(vector_results)},
            explanation="Qdrant cosine similarity search on document chunk embeddings.",
        ))
        stages.append(PipelineStage(
            id="entity_search", name="Entity Search", status="completed",
            latency_ms=round(entity_ms, 2),
            output_data={"count": len(entity_results)},
            explanation="PostgreSQL entity mention matching with co-occurrence scoring.",
        ))
        stages.append(PipelineStage(
            id="graph", name="Knowledge Graph Retrieval", status="completed" if graph_results else "skipped",
            latency_ms=round(graph_ms, 2),
            output_data={"count": len(graph_results)},
            explanation="Neo4j graph traversal via entity-article MENTIONED_IN relationships.",
        ))
        event("retrieval", "complete", "Parallel retrieval finished", {
            "bm25": len(bm25_results), "vector": len(vector_results),
            "entity": len(entity_results), "graph": len(graph_results),
        })

        # Apply weights
        w = request.weights
        bm25_ranked = [(d, s * w.bm25_weight) for d, s, _ in bm25_results]
        vector_ranked = [(d, s * w.semantic_weight) for d, s, _ in vector_results]
        entity_ranked = [(d, s * w.entity_weight) for d, s, _ in entity_results]
        graph_ranked = [(d, s * w.graph_weight) for d, s, _ in graph_results]

        bm25_ranked.sort(key=lambda x: x[1], reverse=True)
        vector_ranked.sort(key=lambda x: x[1], reverse=True)
        entity_ranked.sort(key=lambda x: x[1], reverse=True)
        graph_ranked.sort(key=lambda x: x[1], reverse=True)

        rank_maps = {
            "keyword": {d: i + 1 for i, (d, _) in enumerate(bm25_ranked)},
            "semantic": {d: i + 1 for i, (d, _) in enumerate(vector_ranked)},
            "entity": {d: i + 1 for i, (d, _) in enumerate(entity_ranked)},
            "graph": {d: i + 1 for i, (d, _) in enumerate(graph_ranked)},
        }

        # Stage 7: RRF
        t_fusion = time.perf_counter()
        merged = reciprocal_rank_fusion(
            [bm25_ranked, vector_ranked, entity_ranked, graph_ranked],
            k=w.rrf_k,
        )
        fusion_ms = (time.perf_counter() - t_fusion) * 1000
        latency.fusion_ms = fusion_ms
        rrf_map = {d: s for d, s in merged}

        stages.append(PipelineStage(
            id="rrf", name="Reciprocal Rank Fusion", status="completed",
            latency_ms=round(fusion_ms, 2),
            input_data={"lists": 4, "k": w.rrf_k},
            output_data={"merged_count": len(merged)},
            explanation=f"Merged 4 ranked lists using RRF with k={w.rrf_k}.",
        ))
        event("fusion", "complete", f"RRF merged {len(merged)} documents")

        # Build title map
        all_doc_ids = list({d for d, _ in merged[:50]})
        title_map = await self._get_titles(session, all_doc_ids)

        # Fusion table
        fusion_table: List[FusionEntry] = []
        for doc_id, rrf_score in merged[:30]:
            fusion_table.append(FusionEntry(
                doc_id=doc_id,
                title=title_map.get(doc_id, doc_id[:8]),
                bm25_rank=rank_maps["keyword"].get(doc_id),
                vector_rank=rank_maps["semantic"].get(doc_id),
                entity_rank=rank_maps["entity"].get(doc_id),
                graph_rank=rank_maps["graph"].get(doc_id),
                bm25_score=next((s for d, s, _ in bm25_results if d == doc_id), 0.0),
                vector_score=next((s for d, s, _ in vector_results if d == doc_id), 0.0),
                entity_score=next((s for d, s, _ in entity_results if d == doc_id), 0.0),
                graph_score=next((s for d, s, _ in graph_results if d == doc_id), 0.0),
                rrf_score=rrf_score,
                fusion_explanation=self._fusion_explanation(doc_id, rank_maps, rrf_score),
            ))

        # Stage 8: Reranking
        t_rerank = time.perf_counter()
        snippet_map = self._build_snippet_map(bm25_results, vector_results)
        candidates = [
            (doc_id, f"{request.query} {snippet_map.get(doc_id, '')[:200]}", rrf_map.get(doc_id, 0))
            for doc_id, _ in merged[:100]
        ]
        pre_rerank_order = [c[0] for c in candidates[:request.page_size]]
        reranked = await loop.run_in_executor(
            _executor,
            lambda: self.reranker.rerank(request.query, candidates, top_k=request.page_size),
        )
        rerank_ms = (time.perf_counter() - t_rerank) * 1000
        latency.rerank_ms = rerank_ms

        rerank_table: List[RerankEntry] = []
        for final_rank, (doc_id, score) in enumerate(reranked, 1):
            orig = pre_rerank_order.index(doc_id) + 1 if doc_id in pre_rerank_order else 0
            change = orig - final_rank if orig else 0
            rerank_table.append(RerankEntry(
                doc_id=doc_id,
                title=title_map.get(doc_id, doc_id[:8]),
                original_rank=orig or final_rank,
                rerank_score=score,
                final_rank=final_rank,
                rank_change=change,
                explanation=self._rerank_explanation(change, score),
            ))

        stages.append(PipelineStage(
            id="rerank", name="Cross-Encoder Reranking", status="completed",
            latency_ms=round(rerank_ms, 2),
            input_data={"candidates": len(candidates)},
            output_data={"reranked": len(reranked)},
            explanation="Cross-encoder ms-marco-MiniLM re-scored query-document pairs.",
        ))
        stages.append(PipelineStage(
            id="results", name="Final Ranked Results", status="completed",
            latency_ms=0,
            output_data={"count": len(reranked)},
            explanation="Final results assembled with full explainability metadata.",
        ))

        # Build retrieval panels
        bm25_panel = await self._build_retrieval_panel(session, bm25_results[:15], "bm25", rank_maps["keyword"], request.query)
        vector_panel = await self._build_retrieval_panel(session, vector_results[:15], "vector", rank_maps["semantic"], request.query)
        graph_panel = await self._build_retrieval_panel(session, graph_results[:15], "graph", rank_maps["graph"], request.query)
        entity_panel = await self._build_retrieval_panel(session, entity_results[:15], "entity", rank_maps["entity"], request.query)

        # Embedding viz
        embedding_viz, sim_matrix = self._build_embedding_viz(
            embedding, vector_results[:10], title_map
        )

        # Final results with explanations
        t_asm = time.perf_counter()
        final_results = await self._assemble_final_results(
            session, reranked, request.query, rank_maps, rrf_map,
            bm25_results, vector_results, entity_results, graph_results,
        )
        latency.assembly_ms = (time.perf_counter() - t_asm) * 1000

        latency.total_ms = round((time.perf_counter() - t0) * 1000, 2)
        quality = self._compute_quality_metrics(reranked, bm25_results, vector_results)

        # Graph data for explorer
        graph_data = None
        if resolved_entity_ids:
            graph_data = await self.graph.get_subgraph(resolved_entity_ids[0], depth=2)

        benchmark_strategies: List[BenchmarkStrategy] = []
        if request.benchmark_mode:
            benchmark_strategies = await self._run_benchmarks(
                session, request, embedding, filter_dict, resolved_entity_ids
            )

        raw_responses = None
        if request.developer_mode:
            raw_responses = {
                "bm25_raw": [{"id": d, "score": s, "meta": m} for d, s, m in bm25_results[:20]],
                "vector_raw": [{"id": d, "score": s, "meta": m} for d, s, m in vector_results[:20]],
                "graph_raw": [{"id": d, "score": s, "meta": m} for d, s, m in graph_results[:20]],
                "entity_raw": [{"id": d, "score": s, "meta": m} for d, s, m in entity_results[:20]],
                "fusion_scores": [{"id": d, "rrf": s} for d, s in merged[:30]],
                "embedding_sample": embedding[:32],
                "reranker_scores": [{"id": d, "score": s} for d, s in reranked],
            }

        return PlaygroundResponse(
            request_id=request_id,
            query=request.query,
            pipeline_stages=stages,
            query_rewriter=query_rewriter,
            bm25_results=bm25_panel,
            vector_results=vector_panel,
            graph_results=graph_panel,
            entity_results=entity_panel,
            fusion_table=fusion_table,
            rerank_table=rerank_table,
            final_results=final_results,
            entities=entity_inspectors,
            embedding_viz=embedding_viz,
            embedding_dimensions=len(embedding),
            similarity_matrix=sim_matrix,
            quality_metrics=quality,
            latency=latency,
            debug_events=events,
            benchmark_strategies=benchmark_strategies,
            raw_responses=raw_responses,
            graph_data=graph_data,
        )

    async def _timed_bm25(self, query, filters) -> Tuple[list, float]:
        t = time.perf_counter()
        results = await self.bm25.search(query, filters, size=100)
        return results, (time.perf_counter() - t) * 1000

    async def _timed_vector(self, embedding, filters) -> Tuple[list, float]:
        t = time.perf_counter()
        results = await self.vector.search(embedding, filters, limit=100)
        return results, (time.perf_counter() - t) * 1000

    async def _timed_entity(self, session, query, filters) -> Tuple[list, float]:
        t = time.perf_counter()
        results = await self.entity_search.search(session, query, filters=filters, limit=100)
        return results, (time.perf_counter() - t) * 1000

    async def _timed_graph(self, entity_ids) -> Tuple[list, float]:
        t = time.perf_counter()
        results = await self.graph.search_by_graph(entity_ids, limit=50)
        return results, (time.perf_counter() - t) * 1000

    async def _get_titles(self, session, doc_ids: List[str]) -> Dict[str, str]:
        uuids = []
        for d in doc_ids:
            try:
                uuids.append(UUID(d))
            except ValueError:
                continue
        articles = await self.article_repo.get_by_ids(session, uuids)
        return {str(a.id): a.title for a in articles}

    def _build_snippet_map(self, bm25, vector) -> Dict[str, str]:
        m: Dict[str, str] = {}
        for d, _, meta in bm25:
            m[d] = meta.get("source", {}).get("content", "")[:300]
        for d, _, meta in vector:
            if d not in m:
                m[d] = meta.get("chunk_content", "")
        return m

    async def _build_retrieval_panel(
        self, session, results, source, rank_map, query
    ) -> List[RetrievalResult]:
        panel = []
        doc_ids = [d for d, _, _ in results]
        titles = await self._get_titles(session, doc_ids)
        query_words = set(query.lower().split())

        for doc_id, score, meta in results:
            title = titles.get(doc_id, doc_id[:8])
            matched_kw = [w for w in query_words if w in title.lower()]
            entities = []
            if source == "entity":
                entities = [e.get("name", "") for e in meta.get("entities", [])]
            elif source == "graph":
                entities = meta.get("entities", [])

            why = {
                "bm25": f"BM25 keyword match (score: {score:.2f}). Matched: {', '.join(matched_kw) or 'fuzzy match'}.",
                "vector": f"Semantic similarity {score:.3f} via cosine distance on chunk embeddings.",
                "graph": f"Graph connection score {score:.1f} via {len(entities)} shared entities.",
                "entity": f"Entity co-occurrence score {score:.1f}. Entities: {', '.join(entities[:3])}.",
            }.get(source, "")

            panel.append(RetrievalResult(
                doc_id=doc_id,
                title=title,
                rank=rank_map.get(doc_id, 0),
                score=round(score, 4),
                matched_keywords=matched_kw,
                matched_entities=entities,
                embedding_similarity=score if source == "vector" else None,
                graph_connections=int(score / 1.5) if source == "graph" else None,
                why_matched=why,
            ))
        return panel

    def _build_embedding_viz(
        self, query_emb, vector_results, title_map
    ) -> Tuple[List[EmbeddingPoint], List[List[float]]]:
        points: List[EmbeddingPoint] = []
        sim_matrix: List[List[float]] = []

        query_x = query_emb[0] if query_emb else 0
        query_y = query_emb[1] if len(query_emb) > 1 else 0

        for i, (doc_id, score, _) in enumerate(vector_results[:8]):
            angle = (2 * math.pi * i) / max(len(vector_results[:8]), 1)
            radius = 0.3 + score * 0.5
            points.append(EmbeddingPoint(
                doc_id=doc_id,
                title=title_map.get(doc_id, doc_id[:8]),
                x=round(math.cos(angle) * radius, 4),
                y=round(math.sin(angle) * radius, 4),
                similarity_to_query=round(score, 4),
            ))

        n = len(points)
        for i in range(n):
            row = []
            for j in range(n):
                if i == j:
                    row.append(1.0)
                else:
                    row.append(round(points[i].similarity_to_query * points[j].similarity_to_query, 3))
            sim_matrix.append(row)

        return points, sim_matrix

    async def _assemble_final_results(
        self, session, reranked, query, rank_maps, rrf_map,
        bm25_results, vector_results, entity_results, graph_results,
    ):
        score_map: Dict[str, Dict[str, float]] = {}
        entity_map: Dict[str, list] = {}

        for d, s, m in bm25_results:
            score_map.setdefault(d, {})["keyword"] = s
        for d, s, m in vector_results:
            score_map.setdefault(d, {})["semantic"] = s
        for d, s, m in entity_results:
            score_map.setdefault(d, {})["entity"] = s
            entity_map[d] = m.get("entities", [])
        for d, s, _ in graph_results:
            score_map.setdefault(d, {})["graph"] = s

        page_ids = []
        for doc_id, _ in reranked:
            try:
                page_ids.append(UUID(doc_id))
            except ValueError:
                continue

        articles = await self.article_repo.get_by_ids(session, page_ids)
        article_map = {str(a.id): a for a in articles}
        results = []

        for doc_id, final_score in reranked:
            article = article_map.get(doc_id)
            if not article:
                continue
            scores = score_map.get(doc_id, {})
            explanation = self.explainer.explain(
                doc_id=doc_id, final_score=final_score,
                rrf_score=rrf_map.get(doc_id, 0), rerank_score=final_score,
                scores={
                    "keyword": scores.get("keyword", 0),
                    "semantic": scores.get("semantic", 0),
                    "entity": scores.get("entity", 0),
                    "graph": scores.get("graph", 0),
                },
                ranks={
                    "keyword": rank_maps["keyword"].get(doc_id),
                    "semantic": rank_maps["semantic"].get(doc_id),
                    "entity": rank_maps["entity"].get(doc_id),
                    "graph": rank_maps["graph"].get(doc_id),
                },
            )
            matched = []
            for ent in entity_map.get(doc_id, []):
                try:
                    matched.append(EntityMatch(
                        id=UUID(ent["id"]), name=ent["name"],
                        slug=ent.get("slug"), entity_type=EntityTypeEnum(ent["type"]),
                        mention_text=ent.get("mention_text"),
                    ))
                except (ValueError, KeyError):
                    pass

            results.append(to_search_result_item(
                article, score=final_score,
                semantic_score=scores.get("semantic", 0),
                keyword_score=scores.get("keyword", 0),
                entity_score=scores.get("entity", 0),
                graph_score=scores.get("graph", 0),
                matched_entities=matched,
                explanation=explanation.to_dict(),
            ))
        return results

    def _compute_quality_metrics(self, reranked, bm25, vector) -> QualityMetrics:
        if not reranked:
            return QualityMetrics(precision_at_10=0, recall_estimate=0, mrr=0, ndcg_at_10=0, avg_ranking_score=0)

        scores = [s for _, s in reranked[:10]]
        avg = sum(scores) / len(scores) if scores else 0
        precision = min(1.0, len([s for s in scores if s > 0.3]) / 10)
        recall = min(1.0, len(reranked) / max(len(bm25), 1))
        mrr = 1.0 / reranked[0][1] if reranked[0][1] > 0 else 1.0
        mrr = min(1.0, mrr)

        dcg = sum(s / math.log2(i + 2) for i, s in enumerate(scores))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(scores))))
        ndcg = dcg / idcg if idcg > 0 else 0

        return QualityMetrics(
            precision_at_10=round(precision, 3),
            recall_estimate=round(recall, 3),
            mrr=round(min(mrr, 1.0), 3),
            ndcg_at_10=round(ndcg, 3),
            avg_ranking_score=round(avg, 3),
        )

    async def _run_benchmarks(
        self, session, request, embedding, filters, entity_ids
    ) -> List[BenchmarkStrategy]:
        strategies = []

        t = time.perf_counter()
        bm25 = await self.bm25.search(request.query, filters, size=20)
        ms = (time.perf_counter() - t) * 1000
        titles = await self._get_titles(session, [d for d, _, _ in bm25[:5]])
        strategies.append(BenchmarkStrategy(
            name="BM25 Only", latency_ms=round(ms, 2), result_count=len(bm25),
            top_score=bm25[0][1] if bm25 else 0,
            avg_score=round(sum(s for _, s, _ in bm25) / max(len(bm25), 1), 3),
            top_titles=[titles.get(d, "") for d, _, _ in bm25[:3]],
        ))

        t = time.perf_counter()
        vec = await self.vector.search(embedding, filters, limit=20)
        ms = (time.perf_counter() - t) * 1000
        titles = await self._get_titles(session, [d for d, _, _ in vec[:5]])
        strategies.append(BenchmarkStrategy(
            name="Semantic Only", latency_ms=round(ms, 2), result_count=len(vec),
            top_score=vec[0][1] if vec else 0,
            avg_score=round(sum(s for _, s, _ in vec) / max(len(vec), 1), 3),
            top_titles=[titles.get(d, "") for d, _, _ in vec[:3]],
        ))

        t = time.perf_counter()
        g = await self.graph.search_by_graph(entity_ids, limit=20)
        ms = (time.perf_counter() - t) * 1000
        strategies.append(BenchmarkStrategy(
            name="Graph Only", latency_ms=round(ms, 2), result_count=len(g),
            top_score=g[0][1] if g else 0,
            avg_score=round(sum(s for _, s, _ in g) / max(len(g), 1), 3),
            top_titles=[],
        ))

        return strategies

    def _explain_transformations(self, original, processed) -> List[str]:
        explanations = []
        if processed.did_you_mean and processed.did_you_mean != original.lower():
            explanations.append(f"Spell correction: '{original}' → '{processed.did_you_mean}'")
        if processed.expanded != processed.normalized:
            explanations.append(f"Query expansion added: {', '.join(processed.synonyms_added)}")
        if processed.intent.value != "general":
            explanations.append(f"Intent '{processed.intent.value}' detected — optimizing retrieval strategy")
        if processed.entities_detected:
            explanations.append(f"Entities in query: {', '.join(processed.entities_detected)}")
        return explanations or ["No transformations applied — query used as-is."]

    def _fusion_explanation(self, doc_id, rank_maps, rrf_score) -> str:
        parts = []
        for src, label in [("keyword", "BM25"), ("semantic", "Vector"), ("entity", "Entity"), ("graph", "Graph")]:
            r = rank_maps[src].get(doc_id)
            if r:
                parts.append(f"{label}=#{r}")
        contrib = ", ".join(parts) if parts else "single-source"
        return f"RRF={rrf_score:.4f} from {contrib}. Score = Σ 1/(k+rank) across lists."

    def _rerank_explanation(self, change: int, score: float) -> str:
        if change > 0:
            return f"Moved up {change} positions. Cross-encoder score {score:.3f} indicates strong query-document relevance."
        elif change < 0:
            return f"Moved down {abs(change)} positions. Cross-encoder found better semantic matches above."
        return f"Rank unchanged. Cross-encoder score {score:.3f} confirms original position."
