"""Explicit plaintext baseline backend (zero privacy/verification claims)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from zkml_emotion.domain.models import (
    BackendReadiness,
    ClassificationHeadSpec,
    ClassifierProfile,
    PrivacyExecutionResult,
    PrivacyMode,
)
from zkml_emotion.io_safe import write_json_artifact
from zkml_emotion.ml.head import forward_head


class PlaintextBaselineBackend:
    """Evaluates the classification head directly in plaintext for baseline comparison."""

    mode: PrivacyMode = "plaintext"

    def __init__(self, classifier_profile: ClassifierProfile = "potion_8m") -> None:
        """Store classifier profile metadata for readiness reports."""
        self._classifier_profile = classifier_profile

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Mark baseline readiness without generating cryptographic keys."""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        write_json_artifact(
            artifact_dir,
            "plaintext.prepared.json",
            {
                "backend": self.mode,
                "head_sha256": head_spec.manifest_sha256,
            },
        )
        return BackendReadiness(
            backend=self.mode,
            classifier_profile=self._classifier_profile,
            prepared=True,
            artifact_dir=str(artifact_dir),
            artifacts_digest=head_spec.manifest_sha256,
        )

    def is_prepared(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> bool:
        """Baseline evaluation requires no precomputed cryptographic artifacts."""
        return True

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Run plaintext head inference and explicitly report verified=False."""
        start = time.perf_counter()
        logits = forward_head(head_spec, features)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return PrivacyExecutionResult(
            logits=logits,
            mode=self.mode,
            verified=False,
            is_mock=False,
            privacy_boundary="plaintext_baseline",
            execution_ms=elapsed_ms,
            artifacts_digest=head_spec.manifest_sha256,
            metadata={
                "sample_count": int(features.shape[0]),
                "note": "Plaintext head execution without FHE or zero-knowledge proofs.",
            },
        )
