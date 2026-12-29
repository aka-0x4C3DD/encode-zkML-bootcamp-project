"""Semantic post filtering and deterministic reranking using text embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from zkml_emotion.domain.models import PostRecord


class TextEmbedder(Protocol):
    """Protocol for encoding strings into fixed-width dense vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into shape (N, D) float32 vectors."""


class SemanticPostReranker:
    """Cosine-similarity post filter and reranker reusing the loaded encoder."""

    def __init__(self, min_similarity: float = 0.12, min_keep: int = 3) -> None:
        """Configure similarity threshold and minimum fallback retention count."""
        self._min_similarity = min_similarity
        self._min_keep = max(1, min_keep)

    @staticmethod
    def _rank_posts(
        question: str,
        posts: Sequence[PostRecord],
        embedder: TextEmbedder,
    ) -> list[tuple[float, int, PostRecord]]:
        """Encode query + posts and return similarity-sorted PostRecord tuples."""
        texts = [question, *(post.text for post in posts)]
        vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedder returned unexpected vector shape during reranking.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.where(norms > 1e-12, norms, 1.0)
        sims = normalized[1:] @ normalized[0]

        indexed = [
            (
                float(sims[idx]),
                idx,
                PostRecord(
                    text=post.text,
                    uri=post.uri,
                    created_at=post.created_at,
                    similarity_score=round(float(sims[idx]), 6),
                    source=post.source,
                ),
            )
            for idx, post in enumerate(posts)
        ]
        indexed.sort(key=lambda item: (-item[0], item[1]))
        return indexed

    def rerank(
        self,
        question: str,
        posts: Sequence[PostRecord],
        embedder: TextEmbedder,
        limit: int,
    ) -> list[PostRecord]:
        """Rank posts by cosine similarity to question and prune off-topic items."""
        if not posts or limit <= 0:
            return []

        indexed = self._rank_posts(question, posts, embedder)
        filtered = [record for sim, _, record in indexed if sim >= self._min_similarity]
        if len(filtered) >= min(self._min_keep, len(indexed)):
            return filtered[:limit]

        keep_count = min(max(self._min_keep, len(filtered)), limit, len(indexed))
        return [record for _, _, record in indexed[:keep_count]]
