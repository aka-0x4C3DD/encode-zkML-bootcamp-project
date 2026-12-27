"""Edge-case and validation coverage tests for schemas, heads, and framing."""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError as PydanticValidationError

from zkml_emotion.domain.exceptions import ModelLoadError, PrivacyBackendError, ValidationError
from zkml_emotion.domain.models import EMOTION_LABELS, ClassificationHeadSpec, PostRecord
from zkml_emotion.ml.classifier import aggregate_predictions
from zkml_emotion.ml.head import (
    compute_file_sha256,
    forward_head,
    load_head_spec_from_npz,
    save_head_spec_to_npz,
    softmax,
)
from zkml_emotion.privacy import framing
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

    req_trimmed = AnalyzeRequest(question="zkML", username="  alice.bsky.social  ")
    assert req_trimmed.username == "alice.bsky.social"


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
