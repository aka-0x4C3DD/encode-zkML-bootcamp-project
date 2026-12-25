"""Pluggable privacy backends (TenSEAL CKKS FHE, EZKL Halo2 ZKP, Mock ZK, Plaintext)."""

from zkml_emotion.privacy.base import PrivacyBackend
from zkml_emotion.privacy.baseline import PlaintextBaselineBackend
from zkml_emotion.privacy.factory import create_privacy_backend
from zkml_emotion.privacy.framing import pack_frames, unpack_frames
from zkml_emotion.privacy.mock_zk import MockZKBackend

__all__ = [
    "MockZKBackend",
    "PlaintextBaselineBackend",
    "PrivacyBackend",
    "create_privacy_backend",
    "pack_frames",
    "unpack_frames",
]
