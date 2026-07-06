"""AI-powered search features."""

import logging
from typing import List
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.schemas import AIResponse
from app.repositories.article_repository import ArticleRepository

logger = logging.getLogger(__name__)


class AIService:
    def __init__(self):
        self.article_repo = ArticleRepository()

    async def summarize(
        self,
        session: AsyncSession,
        article_ids: List[UUID],
    ) -> AIResponse:
        summaries = []
        for aid in article_ids[:5]:
            article = await self.article_repo.get_by_id(session, aid)
            if article:
                summary = article.summary or article.content[:500]
                summaries.append(f"**{article.title}**\n{summary}")

        content = "\n\n---\n\n".join(summaries) if summaries else "No articles found."
        if len(summaries) > 1:
            content = f"## Summary of {len(summaries)} Articles\n\n" + content

        return AIResponse(
            action="summarize",
            content=content,
            metadata={"article_count": len(summaries)},
        )

    async def compare(
        self,
        session: AsyncSession,
        article_ids: List[UUID],
    ) -> AIResponse:
        articles = []
        for aid in article_ids[:3]:
            article = await self.article_repo.get_by_id(session, aid)
            if article:
                articles.append(article)

        if len(articles) < 2:
            return AIResponse(
                action="compare",
                content="Please select at least 2 articles to compare.",
            )

        lines = ["## Article Comparison\n"]
        for article in articles:
            entities = [m.entity.canonical_name for m in article.entity_mentions[:5]]
            lines.append(f"### {article.title}")
            lines.append(f"- **Source:** {article.source or 'Unknown'}")
            lines.append(f"- **Author:** {article.author or 'Unknown'}")
            lines.append(f"- **Reading Time:** {article.reading_time_minutes} min")
            lines.append(f"- **Key Entities:** {', '.join(entities) or 'None'}")
            lines.append(f"- **Summary:** {article.summary or article.content[:200]}")
            lines.append("")

        return AIResponse(action="compare", content="\n".join(lines))

    async def generate_timeline(
        self,
        session: AsyncSession,
        article_ids: List[UUID],
    ) -> AIResponse:
        articles = []
        for aid in article_ids:
            article = await self.article_repo.get_by_id(session, aid)
            if article and article.published_at:
                articles.append(article)

        articles.sort(key=lambda a: a.published_at)
        lines = ["## Timeline\n"]
        for article in articles:
            date_str = article.published_at.strftime("%Y-%m-%d") if article.published_at else "Unknown"
            lines.append(f"- **{date_str}** — [{article.title}](/article/{article.slug})")

        return AIResponse(
            action="timeline",
            content="\n".join(lines) if articles else "No dated articles found.",
        )

    async def generate_report(
        self,
        session: AsyncSession,
        query: str,
        article_ids: List[UUID],
    ) -> AIResponse:
        articles = []
        for aid in article_ids[:10]:
            article = await self.article_repo.get_by_id(session, aid)
            if article:
                articles.append(article)

        lines = [f"# Research Report: {query}\n"]
        lines.append(f"Based on {len(articles)} sources.\n")

        for i, article in enumerate(articles, 1):
            lines.append(f"## {i}. {article.title}")
            lines.append(f"*Source: {article.source or 'Unknown'} | {article.published_at.strftime('%Y-%m-%d') if article.published_at else 'N/A'}*\n")
            lines.append(article.summary or article.content[:400])
            lines.append("")

        lines.append("## Key Findings")
        all_entities = {}
        for article in articles:
            for mention in article.entity_mentions:
                name = mention.entity.canonical_name
                all_entities[name] = all_entities.get(name, 0) + 1
        top_entities = sorted(all_entities.items(), key=lambda x: x[1], reverse=True)[:10]
        for name, count in top_entities:
            lines.append(f"- **{name}** (mentioned in {count} articles)")

        return AIResponse(
            action="report",
            content="\n".join(lines),
            metadata={"query": query, "source_count": len(articles)},
        )

    async def rewrite_query(self, query: str) -> AIResponse:
        expanded = query
        expansions = {
            "ai": "artificial intelligence machine learning",
            "ml": "machine learning deep learning",
            "nlp": "natural language processing text analysis",
        }
        for abbr, full in expansions.items():
            if abbr in query.lower().split():
                expanded = query.replace(abbr, full)

        return AIResponse(
            action="rewrite",
            content=expanded,
            metadata={"original": query},
        )
