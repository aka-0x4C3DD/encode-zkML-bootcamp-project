"""Offline fixtures and deterministic fakes for zkml_emotion tests."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from zkml_emotion.config import Settings
from zkml_emotion.domain.models import (
    EMOTION_LABELS,
    ClassificationHeadSpec,
    ClassifierProfile,
    PostEmotionBreakdown,
    PostRecord,
    QueryPlan,
)
from zkml_emotion.ml.classifier import AggregatePredictions, aggregate_predictions
from zkml_emotion.ml.head import save_head_spec_to_npz

APP_JS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "zkml_emotion"
    / "web"
    / "static"
    / "js"
    / "app.js"
)


def extract_csrf_token(html: str) -> str:
    """Extract the CSRF meta token from rendered index HTML."""
    match = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    assert match is not None, "CSRF meta token missing from index.html"
    return match.group(1)


class FakePostFetcher:
    """Deterministic offline Bluesky PostFetcher fake."""

    def __init__(self, posts: list[PostRecord] | None = None, valid_creds: bool = True) -> None:
        """Initialize the fake post fetcher with canned posts and credential validity."""
        self.posts = posts or [
            PostRecord(text="I love building private zkML systems on Bluesky!", uri="at://1"),
            PostRecord(text="This security bug makes me furious today.", uri="at://2"),
            PostRecord(text="The cryptographic proof verified cleanly.", uri="at://3"),
        ]
        self.valid_creds = valid_creds
        self.calls: list[tuple[QueryPlan, int]] = []

    def search(
        self,
        query_plan: QueryPlan,
        limit: int = 20,
        credentials: tuple[str, str] | None = None,
    ) -> list[PostRecord]:
        """Record the query plan call and return up to ``limit`` canned posts."""
        del credentials
        self.calls.append((query_plan, limit))
        return list(self.posts[:limit])

    def verify_credentials(self, username: str, password: str) -> bool:
        """Return whether fake credentials are accepted."""
        return self.valid_creds and bool(username.strip()) and bool(password)


class FakeEmotionClassifier:
    """Deterministic offline EmotionClassifier using a small synthetic poly MLP head."""

    profile_name: ClassifierProfile = "potion_8m"

    def __init__(self, head_spec: ClassificationHeadSpec) -> None:
        """Store the synthetic classification head specification."""
        self._head_spec = head_spec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode input texts into deterministic unit-norm feature vectors."""
        rows: list[np.ndarray] = []
        dim = self._head_spec.input_dim
        for text in texts:
            seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % (2**31 - 1)
            rng = np.random.default_rng(seed=seed)
            vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            rows.append(vec / (norm if norm > 1e-12 else 1.0))
        return np.vstack(rows) if rows else np.empty((0, dim), dtype=np.float32)

    def extract_features(self, texts: Sequence[str]) -> np.ndarray:
        """Return deterministic feature vectors matching ``encode``."""
        return self.encode(texts)

    def head_spec(self) -> ClassificationHeadSpec:
        """Return the classification head specification."""
        return self._head_spec

    def aggregate_from_logits(
        self,
        posts: Sequence[PostRecord],
        logits: np.ndarray,
    ) -> AggregatePredictions:
        """Aggregate logits across posts using canonical emotion labels."""
        return aggregate_predictions(posts, logits, labels=self._head_spec.labels)


def make_synthetic_head_spec(tmp_dir: Path | None = None) -> ClassificationHeadSpec:
    """Create a deterministic 256 -> 64 -> poly -> 7 head spec for fast offline tests."""
    rng = np.random.default_rng(seed=1234)
    w1 = rng.normal(0.0, 0.08, size=(64, 256)).astype(np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    w2 = rng.normal(0.0, 0.15, size=(7, 64)).astype(np.float32)
    b2 = np.zeros(7, dtype=np.float32)
    spec = ClassificationHeadSpec(
        architecture="poly_mlp_2layer",
        input_dim=256,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        poly_coeffs=(0.125, 0.5, 0.0),
        profile_name="potion_8m",
    )
    if tmp_dir is not None:
        npz_path = tmp_dir / "head.npz"
        manifest_path = tmp_dir / "head.json"
        digest = save_head_spec_to_npz(spec, npz_path, manifest_path)
        return ClassificationHeadSpec(
            architecture=spec.architecture,
            input_dim=spec.input_dim,
            output_dim=spec.output_dim,
            labels=spec.labels,
            w1=spec.w1,
            b1=spec.b1,
            w2=spec.w2,
            b2=spec.b2,
            poly_coeffs=spec.poly_coeffs,
            manifest_sha256=digest,
            profile_name=spec.profile_name,
        )
    return spec


def make_linear_head_spec(
    profile_name: ClassifierProfile,
    *,
    seed: int = 11,
    input_dim: int = 64,
) -> ClassificationHeadSpec:
    """Create a deterministic linear classification head for profile-switching tests."""
    rng = np.random.default_rng(seed=seed)
    return ClassificationHeadSpec(
        architecture="linear",
        input_dim=input_dim,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=rng.normal(0.0, 0.05, size=(7, input_dim)).astype(np.float32),
        b1=np.zeros((7,), dtype=np.float32),
        profile_name=profile_name,
    )


@pytest.fixture()
def synthetic_head_spec(tmp_path: Path) -> ClassificationHeadSpec:
    """Provide a persisted synthetic polynomial MLP head spec fixture."""
    return make_synthetic_head_spec(tmp_path)


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide offline plaintext settings rooted in a temporary directory."""
    return Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "runtime",
        privacy_backend="plaintext",
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )


def dummy_breakdown() -> PostEmotionBreakdown:
    """Return a minimal neutral post emotion breakdown for test fixtures."""
    return PostEmotionBreakdown(
        post_index=0,
        dominant_emotion="neutral",
        dominant_score=1.0,
        emotions={lbl: (1.0 if lbl == "neutral" else 0.0) for lbl in EMOTION_LABELS},
    )
