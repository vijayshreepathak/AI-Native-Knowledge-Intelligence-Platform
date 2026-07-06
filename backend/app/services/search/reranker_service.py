"""Cross-encoder reranking service."""

import logging
from typing import List, Optional, Tuple

from app.config import Settings

logger = logging.getLogger(__name__)

_reranker = None


def _get_reranker(settings: Settings):
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(settings.reranker_model)
            logger.info("Loaded reranker model: %s", settings.reranker_model)
        except Exception as e:
            logger.warning("Failed to load reranker: %s", e)
            _reranker = False
    return _reranker if _reranker is not False else None


class RerankerService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str, float]],
        top_k: int = 20,
    ) -> List[Tuple[str, float]]:
        """
        Rerank candidates using cross-encoder.

        Args:
            query: Search query
            candidates: List of (doc_id, text_for_reranking, preliminary_score)
            top_k: Number of results to return

        Returns:
            List of (doc_id, rerank_score) sorted by score descending
        """
        if not candidates:
            return []

        reranker = _get_reranker(self.settings)
        if reranker is None:
            return [(doc_id, score) for doc_id, _, score in candidates[:top_k]]

        pairs = [(query, text) for _, text, _ in candidates]
        try:
            scores = reranker.predict(pairs)
            ranked = sorted(
                zip([c[0] for c in candidates], scores),
                key=lambda x: x[1],
                reverse=True,
            )
            return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]
        except Exception as e:
            logger.error("Reranking error: %s", e)
            return [(doc_id, score) for doc_id, _, score in candidates[:top_k]]
