"""Model Context Protocol server for Nexus Search AI."""

import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search",
        "description": "Hybrid search across articles using BM25, semantic vectors, entity matching, and knowledge graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "page": {"type": "integer", "default": 1},
                "page_size": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_article",
        "description": "Retrieve a full article by slug.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Article slug"},
            },
            "required": ["slug"],
        },
    },
    {
        "name": "get_entity",
        "description": "Get entity profile with aliases, relationships, and timeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Entity slug"},
            },
            "required": ["slug"],
        },
    },
    {
        "name": "graph_neighbors",
        "description": "Get knowledge graph neighbors for an entity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "graph_path",
        "description": "Find shortest path between two entities in the knowledge graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_id": {"type": "string"},
                "target_id": {"type": "string"},
            },
            "required": ["source_id", "target_id"],
        },
    },
    {
        "name": "copilot_research",
        "description": "AI research copilot with citations from indexed articles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "action": {"type": "string", "enum": ["research", "summarize", "compare", "timeline", "report", "answer"]},
            },
            "required": ["query"],
        },
    },
    {
        "name": "suggestions",
        "description": "Get autocomplete suggestions for a query prefix.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "analytics",
        "description": "Get search analytics and system metrics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "index_article",
        "description": "Index a new article into the search pipeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
                "source": {"type": "string"},
                "author": {"type": "string"},
            },
            "required": ["title", "content"],
        },
    },
]


class MCPServer:
    def __init__(self, container):
        self.container = container

    def list_tools(self) -> List[Dict[str, Any]]:
        return TOOLS

    async def call_tool(self, name: str, arguments: Dict[str, Any], session) -> Dict[str, Any]:
        from app.core.telemetry import MCP_REQUESTS
        MCP_REQUESTS.labels(tool=name).inc()

        if name == "search":
            from app.models.schemas import SearchRequest
            result = await self.container.search_service.search(
                session, SearchRequest(**arguments)
            )
            return {"content": [{"type": "text", "text": result.model_dump_json()}]}

        if name == "get_article":
            article = await self.container.article_repository.get_by_slug(session, arguments["slug"])
            if not article:
                return {"content": [{"type": "text", "text": "Article not found"}], "isError": True}
            from app.api.routes.articles import _article_to_response
            return {"content": [{"type": "text", "text": _article_to_response(article).model_dump_json()}]}

        if name == "get_entity":
            entity = await self.container.entity_repository.get_by_slug(session, arguments["slug"])
            if not entity:
                return {"content": [{"type": "text", "text": "Entity not found"}], "isError": True}
            return {"content": [{"type": "text", "text": json.dumps({"name": entity.canonical_name, "type": entity.entity_type.value, "mentions": entity.mention_count})}]}

        if name == "graph_neighbors":
            from app.services.graph.knowledge_graph import KnowledgeGraphService
            from app.config import get_settings
            graph = KnowledgeGraphService(get_settings())
            neighbors = await graph.get_neighbors(arguments["entity_id"], limit=arguments.get("limit", 20))
            return {"content": [{"type": "text", "text": json.dumps(neighbors)}]}

        if name == "graph_path":
            from app.services.graph.knowledge_graph import KnowledgeGraphService
            from app.config import get_settings
            graph = KnowledgeGraphService(get_settings())
            path = await graph.shortest_path(arguments["source_id"], arguments["target_id"])
            return {"content": [{"type": "text", "text": json.dumps(path or {})}]}

        if name == "copilot_research":
            from app.services.copilot.copilot_service import CopilotService
            from app.models.schemas import CopilotRequest
            from app.config import get_settings
            copilot = CopilotService(get_settings())
            result = await copilot.research(session, CopilotRequest(**arguments))
            return {"content": [{"type": "text", "text": result.model_dump_json()}]}

        if name == "suggestions":
            result = await self.container.autocomplete_service.get_suggestions(
                session, arguments.get("query", "")
            )
            return {"content": [{"type": "text", "text": result.model_dump_json()}]}

        if name == "analytics":
            from app.api.routes.misc import get_analytics
            result = await get_analytics(session)
            return {"content": [{"type": "text", "text": result.model_dump_json()}]}

        if name == "index_article":
            from app.services.indexing.indexing_service import IndexingService
            from app.config import get_settings
            svc = IndexingService(get_settings())
            article_id, job_id = await svc.index_new_article(session, **arguments)
            return {"content": [{"type": "text", "text": json.dumps({"article_id": str(article_id), "job_id": str(job_id)})}]}

        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
