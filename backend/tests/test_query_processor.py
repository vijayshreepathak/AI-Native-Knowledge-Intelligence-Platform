"""Tests for query processor."""

from app.services.search.query_processor import QueryIntent, QueryProcessor


def test_spelling_correction():
    qp = QueryProcessor()
    result = qp.process("artifical inteligence serach")
    assert result.did_you_mean == "artificial intelligence search"


def test_query_expansion():
    qp = QueryProcessor()
    result = qp.process("ai ml")
    assert "artificial intelligence" in result.expanded
    assert "machine learning" in result.expanded


def test_intent_classification():
    qp = QueryProcessor()
    result = qp.process("who is Virat Kohli")
    assert result.intent == QueryIntent.PERSON_LOOKUP
    assert result.classification_confidence > 0.5


def test_comparison_intent():
    qp = QueryProcessor()
    result = qp.process("compare Google vs Microsoft")
    assert result.intent == QueryIntent.COMPARISON
