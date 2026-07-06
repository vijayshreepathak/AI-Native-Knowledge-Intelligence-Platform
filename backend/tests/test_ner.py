"""NER service tests."""

from app.services.ner.ner_service import NERService


def test_extract_keywords():
    ner = NERService()
    text = "Machine learning and artificial intelligence are transforming technology."
    keywords = ner.extract_keywords(text)
    assert len(keywords) > 0


def test_fallback_entity_extraction():
    ner = NERService()
    text = "Virat Kohli scored a century in Bangalore, India for the Indian cricket team."
    entities = ner._fallback_extract(text)
    assert len(entities) > 0
    types = {e.entity_type.value for e in entities}
    assert "PERSON" in types or "LOCATION" in types
