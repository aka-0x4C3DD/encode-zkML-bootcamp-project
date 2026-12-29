"""Unit tests for source attribution, reranker source preservation, and analyze_texts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import FakeEmotionClassifier, FakePostFetcher, make_synthetic_head_spec
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import (
    ExternalServiceError,
    PrivacyBackendError,
    ValidationError,
)
from zkml_emotion.domain.models import (
    AnalysisResult,
    ClassificationHeadSpec,
    PostRecord,
    PrivacyExecutionResult,
    QueryPlan,
)
from zkml_emotion.ingestion.bluesky import BlueskyClient, _extract_posts_from_items
from zkml_emotion.ingestion.reranker import SemanticPostReranker
from zkml_emotion.ml.head import forward_head
from zkml_emotion.services.pipeline import AnalysisService, result_to_dict


def _make_service(
    tmp_path: Path,
    *,
    posts: list[PostRecord] | None = None,
    max_post_limit: int = 10,
    max_zkp_posts: int = 2,
    fetcher: object | None = None,
) -> tuple[AnalysisService, ClassificationHeadSpec]:
    """Build an offline AnalysisService with deterministic fakes."""
    spec = make_synthetic_head_spec(tmp_path)
    clf = FakeEmotionClassifier(spec)
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "runtime",
        privacy_backend="plaintext",
        max_post_limit=max_post_limit,
        max_zkp_posts=max_zkp_posts,
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )
    active_fetcher = fetcher if fetcher is not None else FakePostFetcher(posts=posts)
    service = AnalysisService(
        settings=cfg,
        classifier=clf,
        fetcher=active_fetcher,  # type: ignore[arg-type]
    )
    return service, spec


class _ConstantEmbedder:
    """Stub embedder returning deterministic vectors for reranker tests."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode all inputs identically to exercise tie-breaking and source preservation."""
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))


def test_model_defaults_for_post_source_and_analysis_data_source() -> None:
    """Verify backward-compatible defaults on PostRecord.source and AnalysisResult.data_source."""
    record = PostRecord(text="Hello zkML")
    assert record.source == "search"

    plan = QueryPlan(original_question="zkML", primary_query="zkML")
    result = AnalysisResult(
        question="zkML",
        query_plan=plan,
        post_count=0,
        fetched_count=0,
        overall_emotion="neutral",
        emotion_counts={"neutral": 0},
        emotion_scores={"neutral": 0.0},
        colors=["#A9A9A9"],
        emotions_data=[],
        sample_posts=[],
        privacy={"mode": "plaintext", "verified": False, "is_mock": False},
        classifier_profile="potion_8m",
        head_architecture="poly_mlp_2layer",
    )
    assert result.data_source == "bluesky_search"


def test_bluesky_client_tags_search_source() -> None:
    """Verify BlueskyClient tags normal searchPosts results with source='search'."""
    raw_item = SimpleNamespace(
        uri="at://post/1",
        record=SimpleNamespace(text="zkML privacy rocks", created_at="2026-01-01T00:00:00Z"),
    )
    assert _extract_posts_from_items([raw_item])[0].source == "search"
    assert (
        _extract_posts_from_items([raw_item], source="public_feed_fallback")[0].source
        == "public_feed_fallback"
    )

    search_feed = SimpleNamespace(search_posts=lambda **_kw: SimpleNamespace(posts=[raw_item]))
    search_client = BlueskyClient(
        client_factory=lambda **_: SimpleNamespace(
            app=SimpleNamespace(bsky=SimpleNamespace(feed=search_feed))
        ),
        max_retries=0,
    )
    search_posts = search_client.search(QueryPlan(original_question="zkML", primary_query="zkML"))
    assert len(search_posts) == 1
    assert search_posts[0].source == "search"


def test_bluesky_client_tags_fallback_source() -> None:
    """Verify public_feed_fallback tagging and ExternalServiceError on 0 topic matches."""
    raw_item = SimpleNamespace(
        uri="at://post/1",
        record=SimpleNamespace(text="zkML privacy rocks", created_at="2026-01-01T00:00:00Z"),
    )
    fallback_feed = SimpleNamespace(
        search_posts=lambda **_kw: (_ for _ in ()).throw(TimeoutError("search blocked")),
        get_feed=lambda **_kw: SimpleNamespace(feed=[SimpleNamespace(post=raw_item)]),
    )
    fallback_client = BlueskyClient(
        client_factory=lambda **_: SimpleNamespace(
            app=SimpleNamespace(bsky=SimpleNamespace(feed=fallback_feed))
        ),
        max_retries=0,
    )
    fb_posts = fallback_client.search(
        QueryPlan(original_question="zkML privacy", primary_query="zkML", keywords=("zkml",))
    )
    assert len(fb_posts) == 1
    assert fb_posts[0].source == "public_feed_fallback"

    with pytest.raises(ExternalServiceError):
        fallback_client.search(
            QueryPlan(
                original_question="astronomy galaxies",
                primary_query="astronomy",
                keywords=("astronomy",),
            )
        )


def test_bluesky_client_fallback_outage_raises() -> None:
    """Verify ExternalServiceError is raised when both searchPosts and getFeed fail."""
    broken_feed = SimpleNamespace(
        search_posts=lambda **_kw: (_ for _ in ()).throw(TimeoutError("search blocked")),
        get_feed=lambda **_kw: (_ for _ in ()).throw(RuntimeError("feed down")),
    )
    broken_client = BlueskyClient(
        client_factory=lambda **_: SimpleNamespace(
            app=SimpleNamespace(bsky=SimpleNamespace(feed=broken_feed))
        ),
        max_retries=0,
    )
    with pytest.raises(ExternalServiceError):
        broken_client.search(QueryPlan(original_question="zkML", primary_query="zkML"))


def test_reranker_preserves_post_source() -> None:
    """Verify SemanticPostReranker preserves each PostRecord's source field."""
    reranker = SemanticPostReranker(min_similarity=0.0, min_keep=1)
    posts = [
        PostRecord(text="First", uri="at://1", source="search"),
        PostRecord(text="Second", uri="at://2", source="public_feed_fallback"),
        PostRecord(text="Third", uri="user://text/0", source="user_text"),
    ]
    ranked = reranker.rerank("query", posts, _ConstantEmbedder(), limit=3)
    assert [post.source for post in ranked] == ["search", "public_feed_fallback", "user_text"]


def test_analyze_question_data_source_and_custom_runner(tmp_path: Path) -> None:
    """Verify analyze_question sets data_source for search, fallback, and custom runner."""
    svc_search, spec = _make_service(
        tmp_path / "s1",
        posts=[PostRecord(text="Happy zkML launch!", uri="at://1", source="search")],
    )
    res_search = svc_search.analyze_question("zkML launch", limit=1, backend_mode="plaintext")
    assert res_search.data_source == "bluesky_search"

    svc_fallback, _ = _make_service(
        tmp_path / "s2",
        posts=[
            PostRecord(
                text="Fallback zkML post",
                uri="at://fb/1",
                source="public_feed_fallback",
            )
        ],
    )
    seen_shapes: list[tuple[int, ...]] = []

    def _custom_runner(
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
    ) -> PrivacyExecutionResult:
        seen_shapes.append(features.shape)
        return PrivacyExecutionResult(
            logits=forward_head(head_spec, features),
            mode="fhe",
            verified=True,
            is_mock=False,
            privacy_boundary="ephemeral_session_split_client_fhe",
            execution_ms=1.5,
            artifacts_digest=head_spec.manifest_sha256,
        )

    res_fallback = svc_fallback.analyze_question(
        "zkML launch",
        limit=1,
        backend_mode="fhe",
        custom_privacy_runner=_custom_runner,
    )
    assert res_fallback.data_source == "bluesky_public_feed_fallback"
    assert res_fallback.privacy["mode"] == "fhe"
    assert res_fallback.privacy["verified"] is True
    assert seen_shapes == [(1, spec.input_dim)]


def test_analyze_question_empty_and_upstream_failure(tmp_path: Path) -> None:
    """Verify analyze_question handles empty results and propagates ExternalServiceError."""
    empty_fetcher = FakePostFetcher(posts=[])
    empty_fetcher.posts = []
    svc_empty, _ = _make_service(tmp_path / "s3", fetcher=empty_fetcher)
    res_empty = svc_empty.analyze_question("zkML launch", limit=1, backend_mode="plaintext")
    assert res_empty.post_count == 0
    assert res_empty.data_source == "bluesky_search"

    failing_fetcher = SimpleNamespace(
        search=lambda *_a, **_kw: (_ for _ in ()).throw(ExternalServiceError("bluesky down")),
        verify_credentials=lambda *_a: False,
    )
    svc_fail, _ = _make_service(tmp_path / "s4", fetcher=failing_fetcher)
    with pytest.raises(ExternalServiceError, match="bluesky down"):
        svc_fail.analyze_question("zkML launch", limit=1, backend_mode="plaintext")


def test_analyze_texts_plaintext_strips_blanks(tmp_path: Path) -> None:
    """Verify analyze_texts strips blank entries, preserves order, and sets user_text."""
    svc, _ = _make_service(tmp_path)
    progress_events: list[tuple[int, str]] = []

    res = svc.analyze_texts(
        ["  ", "  I am thrilled about private ML!  ", "\n\t", "Steady technical progress."],
        backend_mode="plaintext",
        question_label="   ",
        progress_cb=lambda pct, msg: progress_events.append((pct, msg)),
    )
    assert res.data_source == "user_text"
    assert res.question == "Direct text analysis"
    assert res.post_count == 2
    assert res.fetched_count == 2
    assert res.sample_posts == [
        "I am thrilled about private ML!",
        "Steady technical progress.",
    ]
    assert res.privacy["mode"] == "plaintext"
    assert res.privacy["verified"] is False
    assert progress_events == [
        (20, "Validating user-entered texts"),
        (60, "Extracting features and executing plaintext backend"),
        (90, "Aggregating verified predictions"),
    ]
    payload = result_to_dict(res)
    assert payload["data_source"] == "user_text"
    assert payload["success"] is True


def test_analyze_texts_custom_privacy_runner(tmp_path: Path) -> None:
    """Verify analyze_texts passes extracted features to custom_privacy_runner."""
    svc, spec = _make_service(tmp_path)
    captured: dict[str, np.ndarray] = {}

    def _custom_fhe(
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
    ) -> PrivacyExecutionResult:
        captured["features"] = features
        return PrivacyExecutionResult(
            logits=forward_head(head_spec, features),
            mode="fhe",
            verified=True,
            is_mock=False,
            privacy_boundary="ephemeral_session_split_client_fhe",
            execution_ms=2.0,
            artifacts_digest=head_spec.manifest_sha256,
        )

    res_custom = svc.analyze_texts(
        ["Custom FHE text entry"],
        backend_mode="fhe",
        question_label="Visitor text check",
        custom_privacy_runner=_custom_fhe,
    )
    assert res_custom.data_source == "user_text"
    assert res_custom.question == "Visitor text check"
    assert res_custom.privacy["mode"] == "fhe"
    assert res_custom.privacy["privacy_boundary"] == "ephemeral_session_split_client_fhe"
    assert captured["features"].shape == (1, spec.input_dim)


def test_analyze_texts_validation_errors(tmp_path: Path) -> None:
    """Verify analyze_texts rejects blank, oversized, and over-limit inputs."""
    svc, _ = _make_service(tmp_path, max_post_limit=4, max_zkp_posts=1)

    with pytest.raises(ValidationError, match="At least one non-empty text"):
        svc.analyze_texts([], backend_mode="plaintext")

    with pytest.raises(ValidationError, match="At least one non-empty text"):
        svc.analyze_texts(["   ", "\n\t"], backend_mode="plaintext")

    with pytest.raises(ValidationError, match="max_text_length must be positive"):
        svc.analyze_texts(["ok"], max_text_length=0)

    with pytest.raises(ValidationError, match="maximum length of 1500"):
        svc.analyze_texts(["x" * 1501], backend_mode="plaintext")

    with pytest.raises(ValidationError, match="maximum length of 2000"):
        svc.analyze_texts(["x" * 2001], backend_mode="plaintext", max_text_length=5000)

    bounded_ok = svc.analyze_texts(["x" * 2000], backend_mode="plaintext", max_text_length=5000)
    assert bounded_ok.post_count == 1

    with pytest.raises(ValidationError, match="At most 4 text entries"):
        svc.analyze_texts(["a", "b", "c", "d", "e"], backend_mode="plaintext")


def test_analyze_texts_zkp_guards(tmp_path: Path) -> None:
    """Verify analyze_texts rejects over-limit ZKP requests and unverified ZKP proofs."""
    svc, _ = _make_service(tmp_path, max_post_limit=4, max_zkp_posts=1)

    with pytest.raises(ValidationError, match="ZKP mode supports at most 1 text entries"):
        svc.analyze_texts(["first", "second"], backend_mode="zkp")

    def _unverified_zkp(
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
    ) -> PrivacyExecutionResult:
        return PrivacyExecutionResult(
            logits=forward_head(head_spec, features),
            mode="zkp",
            verified=False,
            is_mock=False,
            privacy_boundary="classification_head_only",
            execution_ms=1.0,
            artifacts_digest=head_spec.manifest_sha256,
        )

    with pytest.raises(PrivacyBackendError, match="verification failed"):
        svc.analyze_texts(
            ["single zkp text"],
            backend_mode="zkp",
            custom_privacy_runner=_unverified_zkp,
        )
