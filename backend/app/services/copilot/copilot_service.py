"""AI Research Copilot — intelligent research assistant with citations."""

import logging
from typing import AsyncGenerator, List, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.schemas import (
    AIResponse,
    Citation,
    CopilotRequest,
    SearchRequest,
)
from app.repositories.article_repository import ArticleRepository
from app.services.ai.ai_service import AIService
from app.services.search.search_service import SearchService
from app.config import Settings

logger = logging.getLogger(__name__)


class CopilotService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.search = SearchService(settings)
        self.ai = AIService()
        self.article_repo = ArticleRepository()

    async def research(
        self,
        session: AsyncSession,
        request: CopilotRequest,
    ) -> AIResponse:
        search_response = await self.search.search(
            session,
            SearchRequest(query=request.query, page_size=10),
        )

        article_ids = request.article_ids or [r.id for r in search_response.results]
        citations = self._build_citations(search_response.results)

        if request.action == "summarize":
            result = await self.ai.summarize(session, article_ids)
        elif request.action == "compare":
            result = await self.ai.compare(session, article_ids)
        elif request.action == "timeline":
            result = await self.ai.generate_timeline(session, article_ids)
        elif request.action == "report":
            result = await self.ai.generate_report(session, request.query, article_ids)
        elif request.action == "answer":
            result = await self._answer_with_citations(session, request.query, search_response.results)
        else:
            result = await self.ai.generate_report(session, request.query, article_ids)

        result.citations = citations
        result.confidence = self._compute_confidence(search_response.results)
        result.metadata["sources_used"] = len(citations)
        result.metadata["search_latency_ms"] = search_response.latency_ms
        return result

    async def stream_research(
        self,
        session: AsyncSession,
        request: CopilotRequest,
    ) -> AsyncGenerator[str, None]:
        import json

        search_response = await self.search.search(
            session,
            SearchRequest(query=request.query, page_size=10),
        )

        yield f"data: {json.dumps({'type': 'metadata', 'total_sources': len(search_response.results), 'intent': search_response.intent})}\n\n"

        citations = self._build_citations(search_response.results)
        yield f"data: {json.dumps({'type': 'citations', 'citations': [c.model_dump(mode='json') for c in citations]})}\n\n"

        result = await self._answer_with_citations(session, request.query, search_response.results)
        words = result.content.split()
        chunk_size = 8
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size])
            yield f"data: {json.dumps({'type': 'token', 'content': chunk + ' '})}\n\n"

        yield f"data: {json.dumps({'type': 'done', 'confidence': result.confidence})}\n\n"

    async def _answer_with_citations(self, session, query: str, results) -> AIResponse:
        if not results:
            return AIResponse(
                action="answer",
                content=f"I couldn't find relevant sources for \"{query}\". Try rephrasing your question or broadening your search terms.",
                confidence=0.1,
            )

        sections = [f"# Research Answer: {query}\n"]
        for i, r in enumerate(results[:5], 1):
            sections.append(f"## Source {i}: {r.title}")
            sections.append(f"*[{r.source or 'Unknown'}]({r.source_url or '#'})*\n")
            sections.append(r.snippet)
            sections.append("")

        sections.append("## Synthesis")
        sections.append(
            f"Based on {len(results[:5])} sources, here is what the evidence shows about **{query}**: "
        )
        key_points = []
        for r in results[:5]:
            key_points.append(f"- **{r.title}**: {r.snippet[:150]}...")
        sections.extend(key_points)

        confidence = self._compute_confidence(results)
        return AIResponse(
            action="answer",
            content="\n".join(sections),
            confidence=confidence,
            metadata={"query": query},
        )

    def _build_citations(self, results) -> List[Citation]:
        return [
            Citation(
                article_id=r.id,
                title=r.title,
                slug=r.slug,
                snippet=r.snippet[:200],
                source=r.source,
                relevance=r.score,
            )
            for r in results[:10]
        ]

    def _compute_confidence(self, results) -> float:
        if not results:
            return 0.0
        top_scores = [r.score for r in results[:3]]
        avg = sum(top_scores) / len(top_scores)
        return min(0.98, max(0.3, avg / 10.0 if avg > 1 else avg))
