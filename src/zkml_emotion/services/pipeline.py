"""End-to-end analysis orchestration tying ingestion, ML features, and privacy backends."""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import PrivacyBackendError, ValidationError
from zkml_emotion.domain.models import (
    EMOTION_COLORS,
    EMOTION_LABELS,
    AnalysisResult,
    BackendReadiness,
    ClassificationHeadSpec,
    PostRecord,
    PrivacyExecutionResult,
    PrivacyMode,
    QueryPlan,
)
from zkml_emotion.ingestion.bluesky import BlueskyClient, PostFetcher
from zkml_emotion.ingestion.query_builder import BlueskyQueryBuilder, QueryBuilder
from zkml_emotion.ingestion.reranker import SemanticPostReranker
from zkml_emotion.ml.classifier import EmotionClassifier, create_classifier
from zkml_emotion.ml.onnx_exporter import ExportedHeadOnnx, export_head_to_onnx
from zkml_emotion.privacy.base import PrivacyBackend
from zkml_emotion.privacy.factory import create_privacy_backend


class AnalysisService:
    """Thread-safe coordinator executing ingestion -> rerank -> feature extraction -> privacy."""

    def __init__(
        self,
        settings: Settings,
        classifier: EmotionClassifier | None = None,
        fetcher: PostFetcher | None = None,
        query_builder: QueryBuilder | None = None,
        reranker: SemanticPostReranker | None = None,
        backends: dict[PrivacyMode, PrivacyBackend] | None = None,
    ) -> None:
        """Initialize service dependencies with safe defaults from Settings."""
        self._settings = settings
        self._classifier = classifier or create_classifier(settings)
        self._fetcher: PostFetcher = fetcher or BlueskyClient(
            public_appview=settings.bluesky_public_appview,
            timeout_sec=settings.bluesky_timeout_sec,
        )
        self._query_builder: QueryBuilder = query_builder or BlueskyQueryBuilder(
            max_question_length=settings.max_question_length,
        )
        self._reranker = reranker or SemanticPostReranker(
            min_similarity=settings.min_similarity,
        )
        self._backends: dict[PrivacyMode, PrivacyBackend] = dict(backends or {})
        self._backend_lock = threading.Lock()

    @property
    def settings(self) -> Settings:
        """Return active application settings."""
        return self._settings

    @property
    def classifier(self) -> EmotionClassifier:
        """Return active emotion classifier."""
        return self._classifier

    def get_backend(self, mode: PrivacyMode | None = None) -> PrivacyBackend:
        """Lazily instantiate and cache a PrivacyBackend for the requested mode."""
        target = mode or self._settings.privacy_backend
        with self._backend_lock:
            backend = self._backends.get(target)
            if backend is None:
                backend = create_privacy_backend(self._settings, mode_override=target)
                self._backends[target] = backend
            return backend

    def resolve_artifact_dir(self, mode: PrivacyMode | None = None) -> Path:
        """Return isolated artifact directory for the specified privacy backend."""
        target = mode or self._settings.privacy_backend
        if target == "fhe":
            return self._settings.resolve_fhe_dir()
        if target == "zkp":
            return self._settings.resolve_ezkl_dir()
        return self._settings.resolve_runtime_dir() / target

    def export_head_onnx(self, output_path: Path | None = None) -> ExportedHeadOnnx:
        """Export active classification head to fixed-shape ONNX with ORT parity check."""
        target = output_path or (self._settings.resolve_models_dir() / "emotion_head.onnx")
        return export_head_to_onnx(self._classifier.head_spec(), target)

    def prepare_backend(self, mode: PrivacyMode | None = None) -> BackendReadiness:
        """Prepare artifacts and SHA-256 manifests for the target privacy backend."""
        target = mode or self._settings.privacy_backend
        backend = self.get_backend(target)
        return backend.prepare(
            self._classifier.head_spec(),
            self.resolve_artifact_dir(target),
        )

    def is_backend_prepared(self, mode: PrivacyMode | None = None) -> bool:
        """Return True iff the target backend's pinned artifacts exist and verify."""
        target = mode or self._settings.privacy_backend
        try:
            backend = self.get_backend(target)
            return backend.is_prepared(
                self._classifier.head_spec(),
                self.resolve_artifact_dir(target),
            )
        except Exception:
            return False

    def verify_credentials(self, username: str, password: str) -> bool:
        """Validate Bluesky credentials via the configured PostFetcher."""
        return self._fetcher.verify_credentials(username, password)

    def evaluate_split_client_fhe(
        self,
        public_context_bytes: bytes,
        encrypted_features_payload: bytes,
    ) -> bytes:
        """Evaluate client-encrypted features using only a public CKKS context."""
        from zkml_emotion.privacy.fhe_tenseal import FHEPublicEvaluator

        evaluator = FHEPublicEvaluator()
        return evaluator.evaluate_encrypted(
            public_context_bytes=public_context_bytes,
            encrypted_features_payload=encrypted_features_payload,
            head_spec=self._classifier.head_spec(),
        )

    def _empty_analysis_result(
        self,
        query_plan: QueryPlan,
        mode: PrivacyMode,
        head_spec: ClassificationHeadSpec,
        data_source: str = "bluesky_search",
    ) -> AnalysisResult:
        """Build an empty AnalysisResult when no Bluesky posts match."""
        empty_counts = {label: 0 for label in EMOTION_LABELS}
        return AnalysisResult(
            question=query_plan.original_question,
            query_plan=query_plan,
            post_count=0,
            fetched_count=0,
            overall_emotion="neutral",
            emotion_counts=empty_counts,
            emotion_scores={label: 0.0 for label in EMOTION_LABELS},
            colors=[EMOTION_COLORS[label] for label in empty_counts],
            emotions_data=[],
            sample_posts=[],
            privacy={
                "mode": mode,
                "verified": False,
                "is_mock": mode == "mock_zk",
                "privacy_boundary": "none",
            },
            classifier_profile=self._classifier.profile_name,
            head_architecture=head_spec.architecture,
            data_source=data_source,
        )

    def _run_privacy_stage(
        self,
        ranked: Sequence[PostRecord],
        mode: PrivacyMode,
        head_spec: ClassificationHeadSpec,
    ) -> PrivacyExecutionResult:
        """Extract features and run the configured privacy backend inside an isolated dir."""
        features = self._classifier.extract_features([post.text for post in ranked])
        backend = self.get_backend(mode)
        artifact_dir = self.resolve_artifact_dir(mode)
        with tempfile.TemporaryDirectory(prefix="zkml_job_") as tmp_dir:
            privacy_res = backend.execute(features, head_spec, artifact_dir, Path(tmp_dir))
        if privacy_res.mode == "zkp" and not privacy_res.verified:
            raise PrivacyBackendError("Zero-knowledge proof verification failed.")
        return privacy_res

    def _execute_privacy_stage(
        self,
        records: Sequence[PostRecord],
        mode: PrivacyMode,
        head_spec: ClassificationHeadSpec,
        custom_privacy_runner: Callable[
            [np.ndarray, ClassificationHeadSpec], PrivacyExecutionResult
        ]
        | None = None,
    ) -> PrivacyExecutionResult:
        """Execute either custom privacy runner or configured backend and verify ZKP."""
        if custom_privacy_runner is None:
            return self._run_privacy_stage(records, mode, head_spec)
        features = self._classifier.extract_features([post.text for post in records])
        privacy_res = custom_privacy_runner(features, head_spec)
        if privacy_res.mode == "zkp" and not privacy_res.verified:
            raise PrivacyBackendError("Zero-knowledge proof verification failed.")
        return privacy_res

    def _build_analysis_result(
        self,
        query_plan: QueryPlan,
        ranked: Sequence[PostRecord],
        fetched_count: int,
        privacy_res: PrivacyExecutionResult,
        head_spec: ClassificationHeadSpec,
        data_source: str,
    ) -> AnalysisResult:
        """Aggregate logits into a complete AnalysisResult."""
        agg = self._classifier.aggregate_from_logits(ranked, privacy_res.logits)
        return AnalysisResult(
            question=query_plan.original_question,
            query_plan=query_plan,
            post_count=len(ranked),
            fetched_count=fetched_count,
            overall_emotion=agg.overall_emotion,
            emotion_counts=agg.emotion_counts,
            emotion_scores=agg.emotion_scores,
            colors=agg.colors,
            emotions_data=agg.emotions_data,
            sample_posts=[post.text for post in ranked],
            privacy=_privacy_result_payload(privacy_res),
            classifier_profile=self._classifier.profile_name,
            head_architecture=head_spec.architecture,
            data_source=data_source,
        )

    def _validate_user_text_bounds(
        self,
        cleaned: list[str],
        mode: PrivacyMode,
        effective_max_len: int,
    ) -> None:
        """Validate cleaned user text count and per-item character limit."""
        if not cleaned:
            raise ValidationError("At least one non-empty text entry is required.")
        if len(cleaned) > self._settings.max_post_limit:
            raise ValidationError(
                f"At most {self._settings.max_post_limit} text entries are allowed per request."
            )
        if mode == "zkp" and len(cleaned) > self._settings.max_zkp_posts:
            raise ValidationError(
                f"ZKP mode supports at most {self._settings.max_zkp_posts} text entries."
            )
        if max(map(len, cleaned)) > effective_max_len:
            raise ValidationError(
                f"Text entry exceeds maximum length of {effective_max_len} characters."
            )

    def _prepare_user_records(
        self,
        texts: Sequence[str],
        mode: PrivacyMode,
        max_text_length: int,
    ) -> list[PostRecord]:
        """Strip, validate, and wrap direct user-entered texts into PostRecord items."""
        if max_text_length <= 0:
            raise ValidationError("max_text_length must be positive.")
        effective_max_len = min(max_text_length, 2000)
        cleaned = [stripped for item in texts if (stripped := item.strip())]
        self._validate_user_text_bounds(cleaned, mode, effective_max_len)
        return [
            PostRecord(text=item, uri=f"user://text/{idx}", source="user_text")
            for idx, item in enumerate(cleaned)
        ]

    def analyze_texts(
        self,
        texts: Sequence[str],
        *,
        backend_mode: PrivacyMode | None = None,
        question_label: str = "Direct text analysis",
        max_text_length: int = 1500,
        progress_cb: Callable[[int, str], None] | None = None,
        custom_privacy_runner: Callable[
            [np.ndarray, ClassificationHeadSpec], PrivacyExecutionResult
        ]
        | None = None,
    ) -> AnalysisResult:
        """Analyze visitor-entered texts directly via the shared classifier and privacy stages."""
        mode = backend_mode or self._settings.privacy_backend
        _notify(progress_cb, 20, "Validating user-entered texts")
        records = self._prepare_user_records(texts, mode, max_text_length)
        label = question_label.strip() or "Direct text analysis"
        query_plan = QueryPlan(original_question=label, primary_query=label)
        head_spec = self._classifier.head_spec()

        _notify(progress_cb, 60, f"Extracting features and executing {mode} backend")
        privacy_res = self._execute_privacy_stage(records, mode, head_spec, custom_privacy_runner)
        _notify(progress_cb, 90, "Aggregating verified predictions")
        return self._build_analysis_result(
            query_plan=query_plan,
            ranked=records,
            fetched_count=len(records),
            privacy_res=privacy_res,
            head_spec=head_spec,
            data_source="user_text",
        )

    def _rank_candidate_posts(
        self,
        query_plan: QueryPlan,
        candidates: Sequence[PostRecord],
        effective_limit: int,
        mode: PrivacyMode,
    ) -> tuple[list[PostRecord], str]:
        """Rerank fetched posts, enforce ZKP cap, and derive Bluesky data source."""
        ranked = self._reranker.rerank(
            query_plan.original_question,
            candidates,
            embedder=self._classifier,
            limit=effective_limit,
        )
        if mode == "zkp":
            ranked = ranked[: self._settings.max_zkp_posts]
        data_source = (
            "bluesky_public_feed_fallback"
            if any(post.source == "public_feed_fallback" for post in ranked)
            else "bluesky_search"
        )
        return ranked, data_source

    def analyze_question(
        self,
        question: str,
        limit: int | None = None,
        backend_mode: PrivacyMode | None = None,
        credentials: tuple[str, str] | None = None,
        progress_cb: Callable[[int, str], None] | None = None,
        custom_privacy_runner: Callable[
            [np.ndarray, ClassificationHeadSpec], PrivacyExecutionResult
        ]
        | None = None,
    ) -> AnalysisResult:
        """Run query planning, Bluesky fetch, semantic reranking, and private inference."""
        mode = backend_mode or self._settings.privacy_backend
        effective_limit = min(
            max(1, limit or self._settings.default_post_limit),
            self._settings.max_post_limit,
        )
        _notify(progress_cb, 20, "Building search query plan")
        query_plan = self._query_builder.build_query_plan(question)

        _notify(progress_cb, 35, "Fetching public Bluesky posts")
        candidates = self._fetcher.search(
            query_plan, limit=effective_limit, credentials=credentials
        )
        head_spec = self._classifier.head_spec()
        if not candidates:
            return self._empty_analysis_result(
                query_plan, mode, head_spec, data_source="bluesky_search"
            )

        _notify(progress_cb, 55, "Reranking posts by semantic relevance")
        ranked, data_source = self._rank_candidate_posts(
            query_plan, candidates, effective_limit, mode
        )
        _notify(progress_cb, 70, f"Extracting features and executing {mode} backend")
        privacy_res = self._execute_privacy_stage(ranked, mode, head_spec, custom_privacy_runner)
        _notify(progress_cb, 90, "Aggregating verified predictions")
        return self._build_analysis_result(
            query_plan=query_plan,
            ranked=ranked,
            fetched_count=len(candidates),
            privacy_res=privacy_res,
            head_spec=head_spec,
            data_source=data_source,
        )


def _privacy_result_payload(privacy_res: PrivacyExecutionResult) -> dict[str, Any]:
    """Serialize PrivacyExecutionResult fields into the API privacy dict."""
    return {
        "mode": privacy_res.mode,
        "verified": privacy_res.verified,
        "is_mock": privacy_res.is_mock,
        "privacy_boundary": privacy_res.privacy_boundary,
        "execution_ms": privacy_res.execution_ms,
        "artifacts_digest": privacy_res.artifacts_digest,
        "metadata": privacy_res.metadata,
    }


def result_to_dict(result: AnalysisResult) -> dict[str, Any]:
    """Convert an AnalysisResult into a JSON-serializable response payload."""
    payload = asdict(result)
    payload["success"] = True
    return payload


def _notify(
    cb: Callable[[int, str], None] | None,
    progress: int,
    message: str,
) -> None:
    """Invoke progress callback if supplied."""
    if cb is not None:
        cb(progress, message)
