"""Named Entity Recognition with spaCy."""

import logging
from dataclasses import dataclass
from typing import List, Optional

from app.models.database import EntityType

logger = logging.getLogger(__name__)

_nlp = None

SPACY_TO_ENTITY_TYPE = {
    "PERSON": EntityType.PERSON,
    "ORG": EntityType.ORG,
    "GPE": EntityType.LOCATION,
    "LOC": EntityType.LOCATION,
    "FAC": EntityType.LOCATION,
    "EVENT": EntityType.EVENT,
    "DATE": EntityType.DATE,
    "TIME": EntityType.DATE,
    "PRODUCT": EntityType.PRODUCT,
    "WORK_OF_ART": EntityType.PRODUCT,
    "LAW": EntityType.EVENT,
    "NORP": EntityType.ORG,
}


@dataclass
class ExtractedEntity:
    text: str
    entity_type: EntityType
    start: int
    end: int
    confidence: float = 1.0


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy

            _nlp = spacy.load("en_core_web_sm")
            logger.info("Loaded spaCy model: en_core_web_sm")
        except Exception as e:
            logger.warning("Failed to load spaCy: %s", e)
            _nlp = False
    return _nlp if _nlp is not False else None


class NERService:
    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        nlp = _get_nlp()
        if nlp is None:
            return self._fallback_extract(text)

        doc = nlp(text[:100000])
        entities = []
        seen = set()

        for ent in doc.ents:
            entity_type = SPACY_TO_ENTITY_TYPE.get(ent.label_)
            if entity_type is None:
                continue

            key = (ent.text.lower().strip(), entity_type)
            if key in seen:
                continue
            seen.add(key)

            entities.append(
                ExtractedEntity(
                    text=ent.text.strip(),
                    entity_type=entity_type,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=0.9,
                )
            )

        return entities

    def _fallback_extract(self, text: str) -> List[ExtractedEntity]:
        """Rule-based fallback when spaCy is unavailable."""
        import re

        entities = []
        patterns = [
            (r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", EntityType.PERSON),
            (r"\b(Google|Apple|Microsoft|Amazon|Meta|Tesla|OpenAI|Anthropic)\b", EntityType.ORG),
            (r"\b(India|USA|United States|London|New York|California|Europe|Asia)\b", EntityType.LOCATION),
        ]

        seen = set()
        for pattern, etype in patterns:
            for match in re.finditer(pattern, text):
                name = match.group(1) if match.lastindex else match.group(0)
                key = (name.lower(), etype)
                if key not in seen:
                    seen.add(key)
                    entities.append(
                        ExtractedEntity(
                            text=name,
                            entity_type=etype,
                            start=match.start(),
                            end=match.end(),
                        )
                    )
        return entities

    def extract_keywords(self, text: str, max_keywords: int = 20) -> List[str]:
        nlp = _get_nlp()
        if nlp is None:
            words = text.lower().split()
            stop = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or"}
            return list({w for w in words if len(w) > 3 and w not in stop})[:max_keywords]

        doc = nlp(text[:50000])
        keywords = []
        seen = set()
        for token in doc:
            if (
                not token.is_stop
                and not token.is_punct
                and token.is_alpha
                and len(token.text) > 2
                and token.pos_ in ("NOUN", "PROPN", "ADJ")
            ):
                lemma = token.lemma_.lower()
                if lemma not in seen:
                    seen.add(lemma)
                    keywords.append(lemma)
                    if len(keywords) >= max_keywords:
                        break
        return keywords
