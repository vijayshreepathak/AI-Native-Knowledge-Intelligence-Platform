"""OpenSearch BM25 keyword search."""

import logging
from typing import Any, Dict, List, Optional, Tuple

from opensearchpy._async.client import AsyncOpenSearch

from app.config import Settings

logger = logging.getLogger(__name__)

ARTICLE_MAPPING = {
    "settings": {
        "analysis": {
            "analyzer": {
                "nexus_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "english_stemmer"],
                }
            },
            "filter": {
                "english_stemmer": {"type": "stemmer", "language": "english"}
            },
        },
        "number_of_shards": 1,
        "number_of_replicas": 0,
    },
    "mappings": {
        "properties": {
            "article_id": {"type": "keyword"},
            "title": {"type": "text", "analyzer": "nexus_analyzer", "boost": 3.0},
            "content": {"type": "text", "analyzer": "nexus_analyzer"},
            "summary": {"type": "text", "analyzer": "nexus_analyzer", "boost": 2.0},
            "author": {"type": "keyword"},
            "source": {"type": "keyword"},
            "category": {"type": "keyword"},
            "language": {"type": "keyword"},
            "keywords": {"type": "text", "analyzer": "nexus_analyzer", "boost": 2.5},
            "headings": {"type": "text", "analyzer": "nexus_analyzer", "boost": 2.0},
            "entities": {"type": "text", "analyzer": "nexus_analyzer", "boost": 2.5},
            "entity_names": {"type": "keyword"},
            "published_at": {"type": "date"},
            "reading_time_minutes": {"type": "integer"},
        }
    },
}


class BM25SearchService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: Optional[AsyncOpenSearch] = None

    async def get_client(self) -> AsyncOpenSearch:
        if self._client is None:
            self._client = AsyncOpenSearch(
                hosts=[self.settings.opensearch_url],
                use_ssl=False,
                verify_certs=False,
                timeout=30,
            )
        return self._client

    async def ensure_index(self) -> None:
        client = await self.get_client()
        index = self.settings.opensearch_index
        exists = await client.indices.exists(index=index)
        if not exists:
            await client.indices.create(index=index, body=ARTICLE_MAPPING)
            logger.info("Created OpenSearch index: %s", index)

    async def index_document(self, doc: Dict[str, Any]) -> None:
        client = await self.get_client()
        await self.ensure_index()
        await client.index(
            index=self.settings.opensearch_index,
            id=doc["article_id"],
            body=doc,
            refresh=True,
        )

    async def delete_document(self, article_id: str) -> None:
        client = await self.get_client()
        try:
            await client.delete(
                index=self.settings.opensearch_index,
                id=article_id,
                refresh=True,
            )
        except Exception:
            pass

    async def search(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        size: int = 50,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        client = await self.get_client()
        await self.ensure_index()

        must_clauses = [
            {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "title^3",
                        "headings^2",
                        "keywords^2.5",
                        "entities^2.5",
                        "summary^2",
                        "content",
                    ],
                    "type": "best_fields",
                    "fuzziness": "AUTO",
                    "operator": "or",
                }
            }
        ]

        filter_clauses = []
        if filters:
            if filters.get("source"):
                filter_clauses.append({"term": {"source": filters["source"]}})
            if filters.get("author"):
                filter_clauses.append({"term": {"author": filters["author"]}})
            if filters.get("category"):
                filter_clauses.append({"term": {"category": filters["category"]}})
            if filters.get("language"):
                filter_clauses.append({"term": {"language": filters["language"]}})
            if filters.get("date_from") or filters.get("date_to"):
                date_range: Dict[str, str] = {}
                if filters.get("date_from"):
                    date_range["gte"] = filters["date_from"]
                if filters.get("date_to"):
                    date_range["lte"] = filters["date_to"]
                filter_clauses.append({"range": {"published_at": date_range}})

        body = {
            "query": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses,
                }
            },
            "highlight": {
                "fields": {
                    "title": {},
                    "content": {"fragment_size": 200, "number_of_fragments": 1},
                    "summary": {},
                },
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
            },
            "size": size,
        }

        try:
            response = await client.search(index=self.settings.opensearch_index, body=body)
        except Exception as e:
            logger.error("BM25 search error: %s", e)
            return []

        results = []
        for hit in response["hits"]["hits"]:
            doc_id = hit["_source"]["article_id"]
            score = hit["_score"]
            highlight = hit.get("highlight", {})
            results.append((doc_id, score, {"highlight": highlight, "source": hit["_source"]}))

        return results

    async def suggest(self, prefix: str, size: int = 10) -> List[str]:
        client = await self.get_client()
        await self.ensure_index()

        body = {
            "suggest": {
                "title_suggest": {
                    "prefix": prefix,
                    "completion": {"field": "title", "size": size, "skip_duplicates": True},
                }
            }
        }

        try:
            response = await client.search(index=self.settings.opensearch_index, body=body)
            suggestions = []
            for option in response.get("suggest", {}).get("title_suggest", [{}])[0].get("options", []):
                suggestions.append(option.get("text", ""))
            return suggestions
        except Exception:
            return []

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None
