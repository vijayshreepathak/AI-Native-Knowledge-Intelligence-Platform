"""Embedding generation service."""

import logging
from typing import List, Optional

from app.config import Settings

logger = logging.getLogger(__name__)

_embedder = None


def _get_embedder(settings: Settings):
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer

            _embedder = SentenceTransformer(settings.embedding_model)
            logger.info("Loaded embedding model: %s", settings.embedding_model)
        except Exception as e:
            logger.warning("Failed to load embedder: %s", e)
            _embedder = False
    return _embedder if _embedder is not False else None


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def encode(self, texts: List[str]) -> List[List[float]]:
        embedder = _get_embedder(self.settings)
        if embedder is None:
            import hashlib

            return [
                [float(int(hashlib.md5(t.encode()).hexdigest()[i : i + 2], 16)) / 255.0
                 for i in range(0, min(384, 32), 2)] + [0.0] * max(0, 384 - 16)
                for t in texts
            ]

        embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [e.tolist() for e in embeddings]

    def encode_query(self, query: str) -> List[float]:
        return self.encode([query])[0]
