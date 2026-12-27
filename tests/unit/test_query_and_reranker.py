"""Unit tests for deterministic Bluesky query building and semantic reranking."""

from collections.abc import Sequence

import numpy as np
import pytest

from zkml_emotion.domain.exceptions import ValidationError
from zkml_emotion.domain.models import PostRecord
from zkml_emotion.ingestion.query_builder import BlueskyQueryBuilder
from zkml_emotion.ingestion.reranker import SemanticPostReranker


def test_query_builder_strips_noise_and_preserves_tech_tokens() -> None:
    """Retain technical terms, phrases, hashtags, and cashtags while dropping noise words."""
    qb = BlueskyQueryBuilder()
    plan = qb.build_query_plan(
        'How do people feel about "zero knowledge" Ethereum zkML #privacy $ETH?'
    )
    assert '"zero knowledge"' in plan.keywords
    assert "Ethereum" in plan.keywords
    assert "zkML" in plan.keywords
    assert "#privacy" in plan.keywords
    assert "$ETH" in plan.keywords
    assert "people" not in plan.keywords
    assert "feel" not in plan.keywords


def test_word_boundary_prevents_ai_ar_false_positives() -> None:
    """Ensure short domain tokens do not trigger substring false positives."""
    qb = BlueskyQueryBuilder()
    plan = qb.build_query_plan("Someone said email about a car crash")
    lowered = [k.lower() for k in plan.keywords]
    assert "ai" not in lowered
    assert "ar" not in lowered
    assert "email" in lowered
    assert "crash" in lowered


def test_stopword_only_question_falls_back_cleanly() -> None:
    """Fall back to non-empty query terms when a question contains only stopwords."""
    qb = BlueskyQueryBuilder()
    plan = qb.build_query_plan("how do people feel right now?")
    assert plan.primary_query
    assert len(plan.keywords) >= 1


def test_empty_or_oversized_question_rejected() -> None:
    """Reject whitespace-only and overly long questions with ValidationError."""
    qb = BlueskyQueryBuilder(max_question_length=50)
    with pytest.raises(ValidationError):
        qb.build_query_plan("   \t\n  ")
    with pytest.raises(ValidationError):
        qb.build_query_plan("x" * 51)


class _DeterministicEmbedder:
    """Minimal stub embedder mapping known test strings to fixed vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return deterministic embedding rows for known test texts."""
        mapping = {
            "ethereum zkml": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "great zkml proof": np.array([0.95, 0.05, 0.0], dtype=np.float32),
            "random cat video": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "another zk rollup": np.array([0.85, 0.15, 0.0], dtype=np.float32),
            "sunny weather": np.array([-0.5, 0.8, 0.0], dtype=np.float32),
        }
        return np.vstack([mapping[t] for t in texts])


def test_semantic_reranker_prunes_off_topic_and_orders_deterministically() -> None:
    """Prune off-topic posts below similarity threshold and sort by descending similarity."""
    reranker = SemanticPostReranker(min_similarity=0.5, min_keep=1)
    posts = [
        PostRecord(text="random cat video"),
        PostRecord(text="another zk rollup"),
        PostRecord(text="great zkml proof"),
        PostRecord(text="sunny weather"),
    ]
    ranked = reranker.rerank("ethereum zkml", posts, _DeterministicEmbedder(), limit=10)
    assert [p.text for p in ranked] == ["great zkml proof", "another zk rollup"]
    assert ranked[0].similarity_score > ranked[1].similarity_score
