"""Neo4j knowledge graph service."""

import logging
from typing import Any, Dict, List, Optional

from app.config import Settings

logger = logging.getLogger(__name__)

_driver = None


def _get_driver(settings: Settings):
    global _driver
    if _driver is None:
        try:
            from neo4j import AsyncGraphDatabase

            _driver = AsyncGraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            logger.info("Connected to Neo4j at %s", settings.neo4j_uri)
        except Exception as e:
            logger.warning("Neo4j unavailable: %s", e)
            _driver = False
    return _driver if _driver is not False else None


class KnowledgeGraphService:
    NODE_LABELS = ["Person", "Organization", "Location", "Event", "Product", "Article", "Topic", "Team", "Country"]

    def __init__(self, settings: Settings):
        self.settings = settings

    async def ensure_constraints(self) -> None:
        driver = _get_driver(self.settings)
        if not driver:
            return
        async with driver.session() as session:
            await session.run(
                "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )

    async def upsert_entity_node(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        driver = _get_driver(self.settings)
        if not driver:
            return

        label = self._type_to_label(entity_type)
        props = properties or {}
        async with driver.session() as session:
            await session.run(
                f"""
                MERGE (n:Entity:{label} {{id: $id}})
                SET n.name = $name, n.type = $type, n.updated_at = datetime()
                SET n += $props
                """,
                id=entity_id,
                name=name,
                type=entity_type,
                props=props,
            )

    async def upsert_article_node(
        self,
        article_id: str,
        title: str,
        source: Optional[str] = None,
    ) -> None:
        driver = _get_driver(self.settings)
        if not driver:
            return

        async with driver.session() as session:
            await session.run(
                """
                MERGE (a:Article:Entity {id: $id})
                SET a.name = $title, a.type = 'ARTICLE', a.source = $source
                """,
                id=article_id,
                title=title,
                source=source or "",
            )

    async def create_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str = "RELATED_TO",
        weight: float = 1.0,
    ) -> None:
        driver = _get_driver(self.settings)
        if not driver:
            return

        async with driver.session() as session:
            await session.run(
                f"""
                MATCH (a:Entity {{id: $source_id}}), (b:Entity {{id: $target_id}})
                MERGE (a)-[r:{rel_type}]->(b)
                SET r.weight = coalesce(r.weight, 0) + $weight
                """,
                source_id=source_id,
                target_id=target_id,
                weight=weight,
            )

    async def link_entity_to_article(
        self,
        entity_id: str,
        article_id: str,
        mention_text: str = "",
    ) -> None:
        driver = _get_driver(self.settings)
        if not driver:
            return

        async with driver.session() as session:
            await session.run(
                """
                MATCH (e:Entity {id: $entity_id}), (a:Article {id: $article_id})
                MERGE (e)-[r:MENTIONED_IN]->(a)
                SET r.mention = $mention
                """,
                entity_id=entity_id,
                article_id=article_id,
                mention=mention_text,
            )

    async def search_by_graph(
        self,
        entity_ids: List[str],
        limit: int = 50,
    ) -> List[tuple[str, float, Dict[str, Any]]]:
        driver = _get_driver(self.settings)
        if not driver or not entity_ids:
            return []

        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (e:Entity)-[:MENTIONED_IN]->(a:Article)
                WHERE e.id IN $entity_ids
                WITH a.id AS article_id, count(e) AS connections, collect(e.name) AS entities
                RETURN article_id, connections, entities
                ORDER BY connections DESC
                LIMIT $limit
                """,
                entity_ids=entity_ids,
                limit=limit,
            )
            records = await result.data()
            return [
                (r["article_id"], float(r["connections"]) * 1.5, {"entities": r["entities"]})
                for r in records
            ]

    async def get_neighbors(
        self,
        entity_id: str,
        depth: int = 1,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        driver = _get_driver(self.settings)
        if not driver:
            return []

        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (e:Entity {id: $entity_id})-[r]-(neighbor:Entity)
                RETURN neighbor.id AS id, neighbor.name AS name, neighbor.type AS type,
                       type(r) AS relationship, r.weight AS weight
                ORDER BY r.weight DESC
                LIMIT $limit
                """,
                entity_id=entity_id,
                limit=limit,
            )
            return await result.data()

    async def shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 4,
    ) -> Optional[List[Dict[str, Any]]]:
        driver = _get_driver(self.settings)
        if not driver:
            return None

        max_depth = max(1, min(int(max_depth), 6))

        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH path = shortestPath(
                    (a:Entity {{id: $source_id}})-[*..{max_depth}]-(b:Entity {{id: $target_id}})
                )
                RETURN [n IN nodes(path) | {{id: n.id, name: n.name, type: n.type}}] AS nodes,
                       [r IN relationships(path) | type(r)] AS relationships
                """,
                source_id=source_id,
                target_id=target_id,
            )
            record = await result.single()
            if record:
                return {"nodes": record["nodes"], "relationships": record["relationships"]}
            return None

    async def get_subgraph(
        self,
        entity_id: str,
        depth: int = 2,
        limit: int = 50,
    ) -> Dict[str, Any]:
        driver = _get_driver(self.settings)
        if not driver:
            return {"nodes": [], "edges": []}

        depth = max(1, min(int(depth), 5))

        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH path = (center:Entity {{id: $entity_id}})-[*1..{depth}]-(connected:Entity)
                WITH center, connected, relationships(path) AS rels
                UNWIND rels AS r
                WITH center, connected, r, startNode(r) AS src, endNode(r) AS tgt
                RETURN DISTINCT
                    collect(DISTINCT {{id: center.id, name: center.name, type: center.type, group: 0}}) +
                    collect(DISTINCT {{id: connected.id, name: connected.name, type: connected.type, group: 1}}) AS nodes,
                    collect(DISTINCT {{source: src.id, target: tgt.id, type: type(r), weight: coalesce(r.weight, 1)}}) AS edges
                LIMIT $limit
                """,
                entity_id=entity_id,
                limit=limit,
            )
            record = await result.single()
            if record:
                nodes = {n["id"]: n for n in record["nodes"] if n}.values() if record["nodes"] else []
                edges = record["edges"] or []
                return {"nodes": list(nodes), "edges": edges}
            return {"nodes": [], "edges": []}

    async def close(self) -> None:
        global _driver
        if _driver and _driver is not False:
            await _driver.close()
            _driver = None

    def _type_to_label(self, entity_type: str) -> str:
        mapping = {
            "PERSON": "Person",
            "ORG": "Organization",
            "LOCATION": "Location",
            "EVENT": "Event",
            "PRODUCT": "Product",
            "DATE": "Event",
        }
        return mapping.get(entity_type.upper(), "Entity")
