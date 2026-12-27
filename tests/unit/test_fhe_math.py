"""Unit and property tests for TenSEAL CKKS FHE security boundaries and math parity."""

import ast
import stat
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.conftest import make_linear_head_spec, make_synthetic_head_spec
from zkml_emotion.domain.exceptions import PrivacyBackendError
from zkml_emotion.ml.head import forward_head
from zkml_emotion.privacy.fhe_tenseal import (
    FHEClientKeyring,
    FHEPublicEvaluator,
    TenSEALFHEBackend,
)
from zkml_emotion.privacy.framing import pack_frames, unpack_frames


def test_src_contains_no_pickle_imports() -> None:
    """Verify no module in src/zkml_emotion imports pickle."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "zkml_emotion"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "pickle" for alias in node.names), py_file
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "pickle", py_file


def test_evaluator_has_zero_decrypt_calls() -> None:
    """Ensure FHEPublicEvaluator never references ``.decrypt`` anywhere in its class AST."""
    fhe_path = (
        Path(__file__).resolve().parents[2] / "src" / "zkml_emotion" / "privacy" / "fhe_tenseal.py"
    )
    tree = ast.parse(fhe_path.read_text(encoding="utf-8"))
    eval_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FHEPublicEvaluator"
    )
    for node in ast.walk(eval_cls):
        if isinstance(node, ast.Attribute):
            assert node.attr != "decrypt", "FHEPublicEvaluator must never call .decrypt()"


def test_framing_rejects_malformed_or_pickle_payloads() -> None:
    """Reject pickled streams, truncated payloads, and trailing bytes in ZKF1 framing."""
    blob = pack_frames([b"hello", b"world"])
    assert unpack_frames(blob) == [b"hello", b"world"]

    with pytest.raises(PrivacyBackendError):
        unpack_frames(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00.")
    with pytest.raises(PrivacyBackendError):
        unpack_frames(b"ZKF1\x01")
    with pytest.raises(PrivacyBackendError):
        unpack_frames(blob + b"\x00")


def test_public_evaluator_rejects_private_ckks_context(tmp_path: Path) -> None:
    """Refuse secret-key CKKS contexts supplied to the public evaluator."""
    spec = make_synthetic_head_spec(tmp_path)
    keyring = FHEClientKeyring.generate(spec.architecture)
    enc = keyring.encrypt_features(np.zeros((1, spec.input_dim), dtype=np.float32))
    evaluator = FHEPublicEvaluator()

    with pytest.raises(PrivacyBackendError, match="Refusing private CKKS context"):
        evaluator.evaluate_encrypted(keyring.secret_context_bytes(), enc, spec)


def test_tenseal_backend_prepares_executes_and_fails_closed_on_tamper(tmp_path: Path) -> None:
    """Prepare and execute TenSEAL FHE evaluation and fail closed on tampered contexts."""
    spec = make_synthetic_head_spec(tmp_path)
    backend = TenSEALFHEBackend()
    art_dir = tmp_path / "fhe_art"
    job_dir = tmp_path / "job"

    with pytest.raises(PrivacyBackendError):
        backend.execute(np.ones((1, 256), dtype=np.float32), spec, art_dir, job_dir)

    readiness = backend.prepare(spec, art_dir)
    assert readiness.prepared is True
    assert backend.is_prepared(spec, art_dir) is True
    keyring_path = art_dir / "client_keyring_context.ts"
    assert stat.S_IMODE(keyring_path.stat().st_mode) == 0o600

    rng = np.random.default_rng(seed=9)
    features = rng.normal(0.0, 0.1, size=(2, 256)).astype(np.float32)
    expected = forward_head(spec, features)

    res = backend.execute(features, spec, art_dir, job_dir)
    assert res.verified is True
    assert res.is_mock is False
    assert res.metadata["evaluator_context_is_private"] is False
    assert float(np.max(np.abs(res.logits - expected))) < 1e-3

    # Tampering with secret keyring invalidates SHA-256 manifest & cache key
    saved_keyring = keyring_path.read_bytes()
    keyring_path.write_bytes(b"tampered-secret-context")
    assert backend.is_prepared(spec, art_dir) is False
    with pytest.raises(PrivacyBackendError):
        backend.execute(features, spec, art_dir, job_dir)
    keyring_path.write_bytes(saved_keyring)
    assert backend.is_prepared(spec, art_dir) is True

    (art_dir / "public_context.ts").write_bytes(b"corrupted")
    assert backend.is_prepared(spec, art_dir) is False
    with pytest.raises(PrivacyBackendError):
        backend.execute(features, spec, art_dir, job_dir)


def test_tenseal_backend_invalidates_when_profile_or_linear_weights_change(tmp_path: Path) -> None:
    """Invalidate prepared FHE artifacts when classifier profile or linear weights change."""
    lin_a = make_linear_head_spec("distilroberta_hartmann", seed=17)
    lin_b = make_linear_head_spec("twitter_roberta", seed=18)
    art_dir = tmp_path / "fhe_lin"
    TenSEALFHEBackend(classifier_profile="distilroberta_hartmann").prepare(lin_a, art_dir)

    switched = TenSEALFHEBackend(classifier_profile="twitter_roberta")
    assert switched.is_prepared(lin_b, art_dir) is False
    reused = TenSEALFHEBackend(classifier_profile="distilroberta_hartmann")
    assert reused.is_prepared(lin_b, art_dir) is False


_SHARED_SPEC = make_synthetic_head_spec()
_SHARED_KEYRING = FHEClientKeyring.generate(_SHARED_SPEC.architecture)
_SHARED_PUB_BYTES = _SHARED_KEYRING.public_context_bytes()


@settings(max_examples=4, deadline=None)
@given(
    vec=st.lists(
        st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
        min_size=256,
        max_size=256,
    )
)
def test_property_fhe_poly_mlp_matches_plaintext(vec: list[float]) -> None:
    """Verify CKKS polynomial MLP evaluation matches plaintext logits within tolerance."""
    arr = np.asarray([vec], dtype=np.float32)
    expected = forward_head(_SHARED_SPEC, arr)
    enc = _SHARED_KEYRING.encrypt_features(arr)
    out_enc = FHEPublicEvaluator().evaluate_encrypted(_SHARED_PUB_BYTES, enc, _SHARED_SPEC)
    dec = _SHARED_KEYRING.decrypt_predictions(out_enc, _SHARED_SPEC.output_dim)
    assert float(np.max(np.abs(dec - expected))) < 1e-3
