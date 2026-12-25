"""Factory for instantiating configured PrivacyBackend implementations."""

from __future__ import annotations

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ConfigurationError
from zkml_emotion.domain.models import PrivacyMode
from zkml_emotion.privacy.base import PrivacyBackend
from zkml_emotion.privacy.baseline import PlaintextBaselineBackend
from zkml_emotion.privacy.mock_zk import MockZKBackend


def create_privacy_backend(
    settings: Settings,
    mode_override: PrivacyMode | None = None,
) -> PrivacyBackend:
    """Instantiate the requested PrivacyBackend with explicit dependency isolation."""
    mode = mode_override or settings.privacy_backend
    if mode == "plaintext":
        return PlaintextBaselineBackend(classifier_profile=settings.classifier_profile)
    if mode == "mock_zk":
        return MockZKBackend(classifier_profile=settings.classifier_profile)
    if mode == "fhe":
        try:
            from zkml_emotion.privacy.fhe_tenseal import TenSEALFHEBackend
        except ImportError as exc:
            raise ConfigurationError(
                "FHE backend requires the [fhe] optional dependency extra (tenseal)."
            ) from exc
        return TenSEALFHEBackend(classifier_profile=settings.classifier_profile)
    if mode == "zkp":
        try:
            from zkml_emotion.privacy.zk_ezkl import EZKLBackend
        except ImportError as exc:
            raise ConfigurationError(
                "ZKP backend requires the [zkp] optional dependency extra (ezkl)."
            ) from exc
        return EZKLBackend(
            classifier_profile=settings.classifier_profile,
            max_zkp_posts=settings.max_zkp_posts,
            timeout_sec=settings.zkp_timeout_sec,
        )
    raise ConfigurationError(f"Unsupported privacy backend mode: {mode}")
