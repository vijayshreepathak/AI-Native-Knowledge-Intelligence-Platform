"""Tests for search explainability."""

from app.services.search.explainability import ExplainabilityEngine


def test_explain_with_keyword_match():
    engine = ExplainabilityEngine()
    explanation = engine.explain(
        doc_id="abc",
        final_score=8.5,
        rrf_score=0.03,
        rerank_score=8.5,
        scores={"keyword": 12.0, "semantic": 0.85, "entity": 4.0, "graph": 0.0},
        ranks={"keyword": 1, "semantic": 3, "entity": 2, "graph": None},
    )
    assert explanation.final_score == 8.5
    assert len(explanation.matched_signals) >= 2
    assert "Keyword match" in explanation.matched_signals[0]
    assert explanation.summary


def test_explain_empty_scores():
    engine = ExplainabilityEngine()
    explanation = engine.explain(
        doc_id="xyz",
        final_score=0.5,
        rrf_score=0.01,
        rerank_score=0.5,
        scores={"keyword": 0, "semantic": 0, "entity": 0, "graph": 0},
        ranks={"keyword": None, "semantic": None, "entity": None, "graph": None},
    )
    assert "hybrid fusion" in explanation.summary.lower()
