"""Edge-case and validation coverage tests for schemas, heads, and framing."""

from __future__ import annotations

import base64
import json
import logging
import re
import struct
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError as PydanticValidationError

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import (
    ConfigurationError,
    ModelLoadError,
    PrivacyBackendError,
    ValidationError,
)
from zkml_emotion.domain.models import EMOTION_LABELS, ClassificationHeadSpec, PostRecord
from zkml_emotion.ingestion.reranker import SemanticPostReranker
from zkml_emotion.logging_config import SecretRedactingFilter, configure_logging
from zkml_emotion.ml.classifier import aggregate_predictions
from zkml_emotion.ml.head import (
    compute_file_sha256,
    forward_head,
    load_head_spec_from_npz,
    save_head_spec_to_npz,
    softmax,
)
from zkml_emotion.privacy import framing
from zkml_emotion.privacy.factory import create_privacy_backend
from zkml_emotion.privacy.framing import pack_frames, unpack_frames
from zkml_emotion.web.schemas import (
    AnalyzeRequest,
    AuthTestRequest,
    decode_strict_b64,
)


def test_analyze_request_strips_and_normalizes_whitespace_inputs() -> None:
    """Validate blank-question rejection, username trimming, and blank backend coercion."""
    with pytest.raises(PydanticValidationError, match="Question must not be blank"):
        AnalyzeRequest(question="   \t\n  ")

    req_none = AnalyzeRequest.model_validate(
        {"question": "  How   is   zkML? ", "username": None, "privacy_backend": "  "}
    )
    assert req_none.question == "How is zkML?"
    assert req_none.username is None
    assert req_none.privacy_backend is None

    req_blank_user = AnalyzeRequest(question="zkML", username="   ", privacy_backend="plaintext")
    assert req_blank_user.username is None
    assert req_blank_user.privacy_backend == "plaintext"

    req_trimmed = AnalyzeRequest(
        question="zkML",
        username="  alice.bsky.social  ",
        password=base64.b64encode(b"sample-auth-input").decode("ascii"),
    )
    assert req_trimmed.username == "alice.bsky.social"

    with pytest.raises(PydanticValidationError, match="Both username and password"):
        AnalyzeRequest(question="zkML", username="alice.bsky.social")


def test_auth_test_request_and_decode_strict_b64_edge_cases() -> None:
    """Verify AuthTestRequest blank username rejection and strict base64 decoding errors."""
    sample_token = base64.b64encode(b"sample-auth-input").decode("ascii")
    with pytest.raises(PydanticValidationError, match="Username must not be blank"):
        AuthTestRequest.model_validate({"username": "   ", "password": sample_token})

    valid_auth = AuthTestRequest.model_validate(
        {"username": "  bob.bsky.social  ", "password": sample_token}
    )
    assert valid_auth.username == "bob.bsky.social"

    encoded = base64.b64encode(b"zkml-payload").decode("ascii")
    assert decode_strict_b64(encoded, "public_context_b64") == b"zkml-payload"

    with pytest.raises(ValidationError, match="Malformed base64 payload in public_context_b64"):
        decode_strict_b64("café", "public_context_b64")

    with pytest.raises(ValidationError, match="Malformed base64 payload in encrypted_features_b64"):
        decode_strict_b64("not!valid!b64", "encrypted_features_b64")


def test_softmax_1d_and_forward_head_error_guards(
    synthetic_head_spec: ClassificationHeadSpec,
) -> None:
    """Verify 1D softmax stability and forward_head guards on shape and missing MLP weights."""
    probs = softmax(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert probs.shape == (3,)
    assert probs.dtype == np.float32
    assert np.isclose(float(np.sum(probs)), 1.0, atol=1e-6)
    assert probs[2] > probs[1] > probs[0]

    shifted = softmax(np.array([1001.0, 1002.0, 1003.0], dtype=np.float32))
    assert np.allclose(probs, shifted, atol=1e-6)

    with pytest.raises(ModelLoadError, match="Expected feature shape"):
        forward_head(synthetic_head_spec, np.zeros((256,), dtype=np.float32))
    with pytest.raises(ModelLoadError, match="Expected feature shape"):
        forward_head(synthetic_head_spec, np.zeros((2, 64), dtype=np.float32))

    incomplete = replace(synthetic_head_spec, w2=None, b2=None)
    with pytest.raises(ModelLoadError, match="missing second-layer weights"):
        forward_head(incomplete, np.zeros((1, 256), dtype=np.float32))


def test_load_head_spec_rejects_missing_corrupt_and_nonfinite_artifacts(tmp_path: Path) -> None:
    """Ensure missing files, invalid JSON manifests, and NaN weights fail closed."""
    npz_path = tmp_path / "head.npz"
    manifest_path = tmp_path / "head.json"
    with pytest.raises(ModelLoadError, match="Missing classification head artifacts"):
        load_head_spec_from_npz(npz_path, manifest_path)

    np.savez(npz_path, w1=np.zeros((7, 8), dtype=np.float32), b1=np.zeros((7,), dtype=np.float32))
    manifest_path.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Failed to parse head manifest"):
        load_head_spec_from_npz(npz_path, manifest_path)

    bad_w1 = np.zeros((7, 8), dtype=np.float32)
    bad_w1[0, 0] = np.nan
    np.savez(npz_path, w1=bad_w1, b1=np.zeros((7,), dtype=np.float32))
    digest = compute_file_sha256(npz_path)
    manifest_path.write_text(
        json.dumps(
            {
                "architecture": "linear",
                "input_dim": 8,
                "output_dim": 7,
                "labels": list(EMOTION_LABELS),
                "sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="Non-finite values found in head weight tensor w1"):
        load_head_spec_from_npz(npz_path, manifest_path)


def test_save_and_load_linear_head_with_extra_metadata(tmp_path: Path) -> None:
    """Verify linear head round-trip persistence without layer-2 arrays and extra metadata."""
    rng = np.random.default_rng(seed=77)
    w1 = rng.normal(0.0, 0.2, size=(7, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(7,)).astype(np.float32)
    spec = ClassificationHeadSpec(
        architecture="linear",
        input_dim=16,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=w1,
        b1=b1,
        profile_name="distilroberta_hartmann",
    )

    npz_path = tmp_path / "linear.npz"
    manifest_path = tmp_path / "linear.json"
    digest = save_head_spec_to_npz(
        spec,
        npz_path,
        manifest_path,
        extra_metadata={"source": "unit-test", "epoch": 3},
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["hidden_dim"] is None
    assert manifest["source"] == "unit-test"
    assert manifest["epoch"] == 3
    assert manifest["sha256"] == digest

    loaded = load_head_spec_from_npz(npz_path, manifest_path)
    assert loaded.w2 is None
    assert loaded.b2 is None
    assert loaded.manifest_sha256 == digest

    features = rng.normal(0.0, 1.0, size=(3, 16)).astype(np.float32)
    assert np.allclose(forward_head(loaded, features), features @ w1.T + b1, atol=1e-5)


@pytest.mark.parametrize(
    ("spec_overrides", "match_pattern"),
    [
        ({"output_dim": 5}, "output_dim must match"),
        ({"w1": np.zeros((64, 128), dtype=np.float32)}, "Invalid w1 shape"),
        ({"b1": np.zeros((32,), dtype=np.float32)}, "Invalid b1 shape"),
        (
            {
                "architecture": "linear",
                "w1": np.zeros((8, 256), dtype=np.float32),
                "b1": np.zeros((8,), dtype=np.float32),
                "w2": None,
                "b2": None,
            },
            "Linear head w1 rows",
        ),
        ({"w2": None, "b2": None}, "requires w2 and b2"),
        ({"w2": np.zeros((7, 32), dtype=np.float32)}, "Invalid w2 shape"),
        ({"b2": np.zeros((5,), dtype=np.float32)}, "Invalid b2 shape"),
    ],
)
def test_validate_head_shapes_rejects_mismatched_dimensions(
    tmp_path: Path,
    synthetic_head_spec: ClassificationHeadSpec,
    spec_overrides: dict[str, Any],
    match_pattern: str,
) -> None:
    """Ensure save_head_spec_to_npz rejects invalid linear and MLP tensor dimensions."""
    invalid = replace(synthetic_head_spec, **spec_overrides)
    with pytest.raises(ModelLoadError, match=match_pattern):
        save_head_spec_to_npz(invalid, tmp_path / "invalid.npz", tmp_path / "invalid.json")


def test_pack_frames_enforces_count_type_and_size_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pack_frames rejects excessive counts, non-bytes items, and oversized payloads."""
    assert unpack_frames(pack_frames([])) == []

    with pytest.raises(PrivacyBackendError, match="exceeds maximum"):
        pack_frames([b"x"] * (framing.MAX_FRAME_COUNT + 1))

    non_bytes_frames: Any = ["not-bytes"]
    with pytest.raises(PrivacyBackendError, match="must be bytes"):
        pack_frames(non_bytes_frames)

    monkeypatch.setattr(framing, "MAX_SINGLE_FRAME_BYTES", 8)
    with pytest.raises(PrivacyBackendError, match="Single frame exceeds"):
        pack_frames([b"012345678"])

    monkeypatch.setattr(framing, "MAX_TOTAL_PAYLOAD_BYTES", 10)
    with pytest.raises(PrivacyBackendError, match="Combined framed payload exceeds"):
        pack_frames([b"123456", b"123456"])


def test_unpack_frames_rejects_malformed_headers_counts_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unpack_frames validates total cap, magic/version, frame count, and truncation."""
    bad_version = struct.pack("<4sBI", b"ZKF1", 2, 0)
    with pytest.raises(PrivacyBackendError, match="Unsupported or malformed"):
        unpack_frames(bad_version)

    excess_count = struct.pack("<4sBI", b"ZKF1", 1, framing.MAX_FRAME_COUNT + 1)
    with pytest.raises(PrivacyBackendError, match="exceeds maximum"):
        unpack_frames(excess_count)

    trunc_len = struct.pack("<4sBI", b"ZKF1", 1, 1) + b"\x01\x00"
    with pytest.raises(PrivacyBackendError, match="Truncated frame length prefix"):
        unpack_frames(trunc_len)

    oversized_len = struct.pack("<4sBI", b"ZKF1", 1, 1) + struct.pack(
        "<I", framing.MAX_SINGLE_FRAME_BYTES + 1
    )
    with pytest.raises(PrivacyBackendError, match="frame length exceeds safety cap"):
        unpack_frames(oversized_len)

    trunc_body = struct.pack("<4sBI", b"ZKF1", 1, 1) + struct.pack("<I", 10) + b"abc"
    with pytest.raises(PrivacyBackendError, match="Truncated frame body"):
        unpack_frames(trunc_body)

    monkeypatch.setattr(framing, "MAX_TOTAL_PAYLOAD_BYTES", 12)
    monkeypatch.setattr(framing, "MAX_FRAME_COUNT", 2)
    oversized_payload = struct.pack("<4sBI", b"ZKF1", 1, 0) + (b"\x00" * 40)
    with pytest.raises(PrivacyBackendError, match="exceeds maximum allowed byte size"):
        unpack_frames(oversized_payload)


def test_aggregate_predictions_empty_posts_and_shape_mismatch() -> None:
    """Verify aggregate_predictions returns neutral defaults for empty posts and guards shapes."""
    empty_result = aggregate_predictions([], np.empty((0, 7), dtype=np.float32))
    assert empty_result.overall_emotion == "neutral"
    assert empty_result.emotions_data == []
    assert empty_result.emotion_counts == dict.fromkeys(EMOTION_LABELS, 0)
    assert empty_result.emotion_scores == dict.fromkeys(EMOTION_LABELS, 0.0)

    posts = [PostRecord(text="Private emotion check", uri="at://empty-check/1")]
    with pytest.raises(ModelLoadError, match="does not match"):
        aggregate_predictions(posts, np.zeros((2, 7), dtype=np.float32))


class _FixedEmbedder:
    """Deterministic fake embedder returning preconfigured vector rows."""

    def __init__(self, vectors: dict[str, list[float]] | np.ndarray) -> None:
        """Store either a per-text vector mapping or a fixed raw ndarray."""
        self._vectors = vectors

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return configured embeddings matching the requested texts."""
        if isinstance(self._vectors, np.ndarray):
            return self._vectors
        return np.asarray([self._vectors[text] for text in texts], dtype=np.float32)


def test_index_template_uses_external_css_without_inline_styles() -> None:
    """Verify index.html avoids inline style attributes and <style> tags."""
    web_dir = Path(__file__).resolve().parents[2] / "src" / "zkml_emotion" / "web"
    html = (web_dir / "templates" / "index.html").read_text(encoding="utf-8")
    css = (web_dir / "static" / "css" / "styles.css").read_text(encoding="utf-8")

    assert re.search(r"\bstyle\s*=", html, re.IGNORECASE) is None
    assert re.search(r"<style\b", html, re.IGNORECASE) is None
    assert 'class="progress job-progress mb-2"' in html
    assert "job-progress-bar" in html
    assert ".job-progress" in css
    assert ".job-progress-bar" in css


def test_create_privacy_backend_missing_extras_and_invalid_mode(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    """Ensure missing optional extras and unknown privacy modes raise ConfigurationError."""
    monkeypatch.setitem(sys.modules, "zkml_emotion.privacy.fhe_tenseal", None)
    with pytest.raises(ConfigurationError, match=r"\[fhe\]"):
        create_privacy_backend(test_settings, mode_override="fhe")

    monkeypatch.setitem(sys.modules, "zkml_emotion.privacy.zk_ezkl", None)
    with pytest.raises(ConfigurationError, match=r"\[zkp\]"):
        create_privacy_backend(test_settings, mode_override="zkp")

    with pytest.raises(ConfigurationError, match="Unsupported privacy backend mode"):
        create_privacy_backend(test_settings, mode_override=cast(Any, "invalid"))


def test_semantic_reranker_empty_invalid_shapes_and_fallback() -> None:
    """Exercise empty inputs, invalid embedder shapes, threshold filtering, and min_keep."""
    reranker = SemanticPostReranker(min_similarity=0.8, min_keep=2)
    sample_posts = [
        PostRecord(text="match1", uri="at://1"),
        PostRecord(text="match2", uri="at://2"),
        PostRecord(text="off", uri="at://3"),
    ]
    embedder = _FixedEmbedder(
        {
            "query": [1.0, 0.0],
            "match1": [1.0, 0.0],
            "match2": [0.95, 0.05],
            "off": [0.0, 1.0],
        }
    )

    assert reranker.rerank("query", [], embedder, limit=3) == []
    assert reranker.rerank("query", sample_posts, embedder, limit=0) == []

    for bad_vectors in (
        np.zeros((4,), dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="unexpected vector shape"):
            reranker.rerank("query", [sample_posts[0]], _FixedEmbedder(bad_vectors), limit=1)

    filtered_only = reranker.rerank("query", sample_posts, embedder, limit=1)
    assert [post.uri for post in filtered_only] == ["at://1"]

    fallback = reranker.rerank("query", [sample_posts[0], sample_posts[2]], embedder, limit=2)
    assert [post.uri for post in fallback] == ["at://1", "at://3"]


def _count_redacting_filters(handlers: Sequence[logging.Handler]) -> int:
    """Count SecretRedactingFilter instances attached across the given handlers."""
    return sum(
        isinstance(flt, SecretRedactingFilter) for handler in handlers for flt in handler.filters
    )


def test_secret_redacting_filter_scrubs_secrets_and_preserves_clean_records() -> None:
    """Verify SecretRedactingFilter scrubs sensitive tokens while leaving clean records intact."""
    redactor = SecretRedactingFilter()
    secret_record = logging.LogRecord(
        name="zkml.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Authorization: Bearer %s",
        args=("sample-bearer-val",),
        exc_info=None,
    )
    assert redactor.filter(secret_record) is True
    assert secret_record.getMessage() == "Authorization: Bearer [REDACTED]"
    assert secret_record.args == ()

    clean_record = logging.LogRecord(
        name="zkml.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Healthy offline analysis batch",
        args=(),
        exc_info=None,
    )
    assert redactor.filter(clean_record) is True
    assert clean_record.getMessage() == "Healthy offline analysis batch"


def test_configure_logging_initializes_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify configure_logging attaches one redacting filter per handler without leaking state."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    try:
        configure_logging("INFO")
        first_handler_count = len(root.handlers)
        assert first_handler_count >= 1
        assert _count_redacting_filters(root.handlers) == first_handler_count

        configure_logging("DEBUG")
        assert root.level == logging.DEBUG
        assert len(root.handlers) == first_handler_count
        assert _count_redacting_filters(root.handlers) == first_handler_count
    finally:
        for handler in list(root.handlers):
            handler.close()
        root.handlers.clear()
