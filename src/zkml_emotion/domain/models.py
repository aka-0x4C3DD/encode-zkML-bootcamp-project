"""Typed domain contracts, canonical emotion labels, and head specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

PrivacyMode = Literal["fhe", "zkp", "mock_zk", "plaintext"]
ClassifierProfile = Literal["potion_8m", "distilroberta_hartmann", "twitter_roberta"]
HeadArchitecture = Literal["poly_mlp_2layer", "linear"]
JobStatus = Literal["queued", "running", "completed", "failed"]

EMOTION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
)

EMOTION_COLORS: dict[str, str] = {
    "joy": "#FFD700",
    "surprise": "#FF8C00",
    "neutral": "#A9A9A9",
    "sadness": "#1E90FF",
    "fear": "#800080",
    "anger": "#FF0000",
    "disgust": "#006400",
}


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Deterministic Bluesky search plan derived from a user question."""

    original_question: str
    primary_query: str
    fallback_queries: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PostRecord:
    """Normalized social post or user-entered text record."""

    text: str
    uri: str = ""
    created_at: str = ""
    similarity_score: float = 0.0
    source: str = "search"


@dataclass(frozen=True, slots=True)
class ClassificationHeadSpec:
    """Mathematical specification for an emotion classification head."""

    architecture: HeadArchitecture
    input_dim: int
    output_dim: int
    labels: tuple[str, ...]
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray | None = None
    b2: np.ndarray | None = None
    poly_coeffs: tuple[float, float, float] = (0.125, 0.5, 0.0)
    manifest_sha256: str = ""
    profile_name: str = ""


@dataclass(frozen=True, slots=True)
class BackendReadiness:
    """Readiness status and pinned manifest metadata for a privacy backend."""

    backend: PrivacyMode
    classifier_profile: ClassifierProfile
    prepared: bool
    artifact_dir: str
    artifacts_digest: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PrivacyExecutionResult:
    """Result returned by a PrivacyBackend after executing inference on features."""

    logits: np.ndarray
    mode: PrivacyMode
    verified: bool
    is_mock: bool
    privacy_boundary: str
    execution_ms: float
    artifacts_digest: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PostEmotionBreakdown:
    """Per-post predicted emotion distribution."""

    post_index: int
    dominant_emotion: str
    dominant_score: float
    emotions: dict[str, float]
    similarity_score: float = 0.0


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Complete end-to-end emotion analysis response."""

    question: str
    query_plan: QueryPlan
    post_count: int
    fetched_count: int
    overall_emotion: str
    emotion_counts: dict[str, int]
    emotion_scores: dict[str, float]
    colors: list[str]
    emotions_data: list[PostEmotionBreakdown]
    sample_posts: list[str]
    privacy: dict[str, Any]
    classifier_profile: str
    head_architecture: str
    data_source: str = "bluesky_search"


@dataclass(slots=True)
class JobRecord:
    """Mutable state record for an asynchronous analysis job."""

    job_id: str
    status: JobStatus
    created_at: float
    updated_at: float
    progress: int = 0
    message: str = "Queued"
    result: dict[str, Any] | None = None
    error: str | None = None
