"""Protocol contract for pluggable privacy backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from zkml_emotion.domain.models import (
    BackendReadiness,
    ClassificationHeadSpec,
    PrivacyExecutionResult,
    PrivacyMode,
)


class PrivacyBackend(Protocol):
    """Protocol implemented by TenSEAL FHE, EZKL ZKP, Mock ZK, and Plaintext backends."""

    mode: PrivacyMode

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Prepare backend artifacts and pin cryptographic digests."""

    def is_prepared(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> bool:
        """Return True if verified artifacts for head_spec exist on disk."""

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Evaluate features under the active privacy backend inside job_dir."""
