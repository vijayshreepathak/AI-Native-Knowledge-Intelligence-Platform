"""Search service tests."""

import pytest

from app.services.search.rrf import reciprocal_rank_fusion


def test_rrf_basic():
    list1 = [("doc1", 10.0), ("doc2", 8.0), ("doc3", 6.0)]
    list2 = [("doc2", 9.0), ("doc1", 7.0), ("doc4", 5.0)]
    list3 = [("doc3", 8.0), ("doc1", 6.0), ("doc5", 4.0)]

    merged = reciprocal_rank_fusion([list1, list2, list3], k=60)

    assert len(merged) == 5
    doc_ids = [doc_id for doc_id, _ in merged]
    assert "doc1" in doc_ids
    assert "doc2" in doc_ids
    assert merged[0][1] > merged[-1][1]


def test_rrf_single_list():
    ranked = [("a", 1.0), ("b", 0.5)]
    merged = reciprocal_rank_fusion([ranked])
    assert merged[0][0] == "a"
    assert merged[1][0] == "b"


def test_rrf_empty():
    merged = reciprocal_rank_fusion([])
    assert merged == []
