"""Explicit opt-in mock ZK backend for offline tests and UI demos (never verified)."""

from __future__ import annotations

import hashlib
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


class MockZKBackend:
    """Honest mock ZKP backend that executes the real head and flags is_mock=True."""

    mode: PrivacyMode = "mock_zk"

    def __init__(self, classifier_profile: ClassifierProfile = "potion_8m") -> None:
        """Initialize mock backend metadata."""
        self._classifier_profile = classifier_profile

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Write deterministic mock readiness marker without touching real EZKL files."""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        write_json_artifact(
            artifact_dir,
            "mock_zk.prepared.json",
            {
                "backend": self.mode,
                "is_mock": True,
                "head_sha256": head_spec.manifest_sha256,
            },
        )
        return BackendReadiness(
            backend=self.mode,
            classifier_profile=self._classifier_profile,
            prepared=True,
            artifact_dir=str(artifact_dir),
            artifacts_digest=head_spec.manifest_sha256,
            details={"is_mock": True},
        )

    def is_prepared(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> bool:
        """Mock backend is always ready for offline UI/dev runs."""
        return True

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Compute real head logits, emit per-job mock envelope, and return verified=False."""
        start = time.perf_counter()
        logits = forward_head(head_spec, features)
        job_dir.mkdir(parents=True, exist_ok=True)
        envelope = {
            "is_mock": True,
            "verified": False,
            "sample_count": int(features.shape[0]),
            "input_commitment": hashlib.sha256(features.tobytes()).hexdigest(),
            "output_commitment": hashlib.sha256(logits.tobytes()).hexdigest(),
        }
        write_json_artifact(job_dir, "mock_proof.json", envelope)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return PrivacyExecutionResult(
            logits=logits,
            mode=self.mode,
            verified=False,
            is_mock=True,
            privacy_boundary="mock_non_cryptographic",
            execution_ms=elapsed_ms,
            artifacts_digest=head_spec.manifest_sha256,
            metadata=envelope,
        )
