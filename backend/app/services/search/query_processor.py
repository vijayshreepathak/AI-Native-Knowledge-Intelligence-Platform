"""Enterprise query processing: expansion, classification, typo correction."""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class QueryIntent(str, Enum):
    GENERAL = "general"
    PERSON_LOOKUP = "person_lookup"
    LOCATION_LOOKUP = "location_lookup"
    TEMPORAL = "temporal"
    HOW_TO = "how_to"
    COMPARISON = "comparison"
    DEFINITION = "definition"
    NEWS = "news"
    ENTITY_RELATION = "entity_relation"


@dataclass
class ProcessedQuery:
    original: str
    normalized: str
    expanded: str
    intent: QueryIntent
    did_you_mean: Optional[str] = None
    synonyms_added: List[str] = field(default_factory=list)
    entities_detected: List[str] = field(default_factory=list)
    classification_confidence: float = 0.0


ABBREVIATIONS: Dict[str, str] = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "llm": "large language model",
    "ceo": "chief executive officer",
    "usa": "united states",
    "uk": "united kingdom",
}

SYNONYMS: Dict[str, List[str]] = {
    "car": ["automobile", "vehicle"],
    "company": ["organization", "corporation", "firm"],
    "startup": ["company", "venture"],
    "cricket": ["sport", "batting"],
    "search": ["find", "lookup", "query"],
    "article": ["document", "publication", "post"],
}

SPELLING_CORRECTIONS: Dict[str, str] = {
    "serach": "search",
    "serch": "search",
    "seraching": "searching",
    "artifical": "artificial",
    "inteligence": "intelligence",
    "machien": "machine",
    "learnign": "learning",
    "googel": "google",
    "microsft": "microsoft",
    "teh": "the",
    "recieve": "receive",
    "occured": "occurred",
}

INTENT_PATTERNS: Dict[QueryIntent, List[str]] = {
    QueryIntent.PERSON_LOOKUP: ["who is", "who was", "biography of", "profile of"],
    QueryIntent.LOCATION_LOOKUP: ["where is", "location of", "city of", "country of"],
    QueryIntent.TEMPORAL: ["when did", "when was", "date of", "timeline of"],
    QueryIntent.HOW_TO: ["how to", "how do", "tutorial", "guide to", "steps to"],
    QueryIntent.COMPARISON: ["compare", " vs ", " versus ", "difference between"],
    QueryIntent.DEFINITION: ["what is", "what are", "define", "meaning of"],
    QueryIntent.NEWS: ["latest", "recent", "breaking", "news about"],
    QueryIntent.ENTITY_RELATION: ["related to", "connected to", "relationship between"],
}


class QueryProcessor:
    def process(self, query: str) -> ProcessedQuery:
        normalized = " ".join(query.lower().strip().split())
        did_you_mean = self._correct_spelling(normalized)
        working = did_you_mean or normalized

        expanded, synonyms = self._expand_query(working)
        intent, confidence = self._classify(working)
        entities = self._detect_query_entities(working)

        return ProcessedQuery(
            original=query,
            normalized=normalized,
            expanded=expanded,
            intent=intent,
            did_you_mean=did_you_mean if did_you_mean != normalized else None,
            synonyms_added=synonyms,
            entities_detected=entities,
            classification_confidence=confidence,
        )

    def _correct_spelling(self, query: str) -> str:
        words = query.split()
        corrected = [SPELLING_CORRECTIONS.get(w, w) for w in words]
        return " ".join(corrected)

    def _expand_query(self, query: str) -> tuple[str, List[str]]:
        words = query.split()
        expanded_words: List[str] = []
        synonyms_added: List[str] = []

        for word in words:
            expanded_words.append(word)
            if word in ABBREVIATIONS:
                expansion = ABBREVIATIONS[word]
                expanded_words.append(expansion)
                synonyms_added.append(expansion)
            if word in SYNONYMS:
                for syn in SYNONYMS[word][:2]:
                    expanded_words.append(syn)
                    synonyms_added.append(syn)

        return " ".join(expanded_words), synonyms_added

    def _classify(self, query: str) -> tuple[QueryIntent, float]:
        best_intent = QueryIntent.GENERAL
        best_score = 0.0

        for intent, patterns in INTENT_PATTERNS.items():
            for pattern in patterns:
                if pattern in query:
                    score = len(pattern) / max(len(query), 1)
                    if score > best_score:
                        best_score = score
                        best_intent = intent

        confidence = min(0.95, 0.5 + best_score) if best_intent != QueryIntent.GENERAL else 0.6
        return best_intent, confidence

    def _detect_query_entities(self, query: str) -> List[str]:
        entities = []
        for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", query):
            entities.append(match.group(1))
        quoted = re.findall(r'"([^"]+)"', query)
        entities.extend(quoted)
        return entities
