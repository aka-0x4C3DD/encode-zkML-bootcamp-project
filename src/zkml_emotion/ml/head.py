"""Pure-NumPy emotion classification heads with SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from zkml_emotion.domain.exceptions import ModelLoadError
from zkml_emotion.domain.models import ClassificationHeadSpec
from zkml_emotion.io_safe import write_bytes_artifact, write_json_artifact


def compute_file_sha256(path: Path) -> str:
    """Compute hex-encoded SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_head_fingerprint(spec: ClassificationHeadSpec) -> str:
    """Compute deterministic SHA-256 fingerprint over head architecture, metadata, and weights."""
    digest = hashlib.sha256()
    header = json.dumps(
        {
            "profile_name": spec.profile_name,
            "architecture": spec.architecture,
            "input_dim": spec.input_dim,
            "output_dim": spec.output_dim,
            "labels": list(spec.labels),
            "poly_coeffs": [float(c) for c in spec.poly_coeffs],
            "manifest_sha256": spec.manifest_sha256,
        },
        sort_keys=True,
    ).encode("utf-8")
    digest.update(header)
    digest.update(b"\x00")
    digest.update(np.asarray(spec.w1, dtype=np.float32).tobytes())
    digest.update(np.asarray(spec.b1, dtype=np.float32).tobytes())
    if spec.w2 is not None:
        digest.update(np.asarray(spec.w2, dtype=np.float32).tobytes())
    if spec.b2 is not None:
        digest.update(np.asarray(spec.b2, dtype=np.float32).tobytes())
    return digest.hexdigest()


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        exp_arr = np.exp(shifted)
        return (exp_arr / np.sum(exp_arr)).astype(np.float32)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_arr = np.exp(shifted)
    return (exp_arr / np.sum(exp_arr, axis=1, keepdims=True)).astype(np.float32)


def forward_head(spec: ClassificationHeadSpec, features: np.ndarray) -> np.ndarray:
    """Evaluate linear or 2-layer polynomial MLP head on (N, input_dim) features."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != spec.input_dim:
        raise ModelLoadError(f"Expected feature shape (N, {spec.input_dim}), got {x.shape}.")

    z1 = x @ spec.w1.astype(np.float32).T + spec.b1.astype(np.float32)
    if spec.architecture == "linear":
        return z1.astype(np.float32)

    if spec.w2 is None or spec.b2 is None:
        raise ModelLoadError("Polynomial MLP head is missing second-layer weights.")

    c2, c1, c0 = spec.poly_coeffs
    h1 = (c2 * (z1 * z1)) + (c1 * z1) + c0
    logits = h1 @ spec.w2.astype(np.float32).T + spec.b2.astype(np.float32)
    return logits.astype(np.float32)


def _load_verified_head_manifest(
    npz_path: Path,
    manifest_path: Path,
) -> tuple[dict[str, Any], str]:
    """Read head JSON manifest and verify the .npz SHA-256 digest."""
    if not manifest_path.is_file() or not npz_path.is_file():
        raise ModelLoadError(
            f"Missing classification head artifacts: {npz_path} or {manifest_path}."
        )
    try:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Failed to parse head manifest {manifest_path}.") from exc

    expected_sha = str(manifest.get("sha256", ""))
    actual_sha = compute_file_sha256(npz_path)
    if not expected_sha or actual_sha != expected_sha:
        raise ModelLoadError(
            f"Head artifact SHA-256 mismatch for {npz_path}: "
            f"expected {expected_sha}, got {actual_sha}."
        )
    return manifest, actual_sha


def _load_head_tensors(
    npz_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load weight arrays from .npz safely and reject non-finite tensors."""
    with np.load(npz_path, allow_pickle=False) as archive:
        w1 = np.asarray(archive["w1"], dtype=np.float32)
        b1 = np.asarray(archive["b1"], dtype=np.float32)
        w2 = np.asarray(archive["w2"], dtype=np.float32) if "w2" in archive else None
        b2 = np.asarray(archive["b2"], dtype=np.float32) if "b2" in archive else None
    for tensor_name, tensor in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        if tensor is not None and not np.all(np.isfinite(tensor)):
            raise ModelLoadError(f"Non-finite values found in head weight tensor {tensor_name}.")
    return w1, b1, w2, b2


def load_head_spec_from_npz(
    npz_path: Path,
    manifest_path: Path,
) -> ClassificationHeadSpec:
    """Load and SHA-256 verify a classification head artifact from .npz + .json."""
    manifest, actual_sha = _load_verified_head_manifest(npz_path, manifest_path)
    w1, b1, w2, b2 = _load_head_tensors(npz_path)
    poly_raw = manifest.get("poly_coeffs", [0.125, 0.5, 0.0])
    spec = ClassificationHeadSpec(
        architecture=manifest.get("architecture", "poly_mlp_2layer"),
        input_dim=int(manifest["input_dim"]),
        output_dim=int(manifest["output_dim"]),
        labels=tuple(str(lbl) for lbl in manifest["labels"]),
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        poly_coeffs=(float(poly_raw[0]), float(poly_raw[1]), float(poly_raw[2])),
        manifest_sha256=actual_sha,
        profile_name=str(manifest.get("profile_name", "potion_8m")),
    )
    _validate_head_shapes(spec)
    return spec


def save_head_spec_to_npz(
    spec: ClassificationHeadSpec,
    npz_path: Path,
    manifest_path: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> str:
    """Persist a ClassificationHeadSpec atomically to .npz (no pickle) and .json manifest."""
    _validate_head_shapes(spec)

    arrays: dict[str, np.ndarray] = {
        "w1": np.asarray(spec.w1, dtype=np.float32),
        "b1": np.asarray(spec.b1, dtype=np.float32),
    }
    if spec.w2 is not None and spec.b2 is not None:
        arrays["w2"] = np.asarray(spec.w2, dtype=np.float32)
        arrays["b2"] = np.asarray(spec.b2, dtype=np.float32)

    buf = io.BytesIO()
    np.savez(buf, **arrays)  # type: ignore[arg-type]
    contained_npz = write_bytes_artifact(npz_path.parent, npz_path.name, buf.getvalue())
    digest = compute_file_sha256(contained_npz)

    payload: dict[str, Any] = {
        "profile_name": spec.profile_name,
        "architecture": spec.architecture,
        "input_dim": spec.input_dim,
        "hidden_dim": int(spec.w1.shape[0]) if spec.architecture == "poly_mlp_2layer" else None,
        "output_dim": spec.output_dim,
        "labels": list(spec.labels),
        "poly_coeffs": list(spec.poly_coeffs),
        "sha256": digest,
    }
    if extra_metadata:
        payload.update(extra_metadata)

    write_json_artifact(manifest_path.parent, manifest_path.name, payload)
    return digest


def _validate_poly_layer_shapes(spec: ClassificationHeadSpec) -> None:
    """Validate second-layer tensor shapes for poly_mlp_2layer heads."""
    if spec.w2 is None or spec.b2 is None:
        raise ModelLoadError("poly_mlp_2layer head requires w2 and b2.")
    hidden_dim = spec.w1.shape[0]
    if spec.w2.shape != (spec.output_dim, hidden_dim):
        raise ModelLoadError(
            f"Invalid w2 shape {spec.w2.shape}; expected ({spec.output_dim}, {hidden_dim})."
        )
    if spec.b2.shape != (spec.output_dim,):
        raise ModelLoadError(f"Invalid b2 shape {spec.b2.shape}; expected ({spec.output_dim},).")


def _validate_head_shapes(spec: ClassificationHeadSpec) -> None:
    """Validate internal matrix/vector dimensions for a ClassificationHeadSpec."""
    if spec.output_dim != len(spec.labels):
        raise ModelLoadError("ClassificationHeadSpec output_dim must match len(labels).")
    if spec.w1.ndim != 2 or spec.w1.shape[1] != spec.input_dim:
        raise ModelLoadError(f"Invalid w1 shape {spec.w1.shape} for input_dim={spec.input_dim}.")
    if spec.b1.shape != (spec.w1.shape[0],):
        raise ModelLoadError(f"Invalid b1 shape {spec.b1.shape}; expected ({spec.w1.shape[0]},).")
    if spec.architecture == "linear":
        if spec.w1.shape[0] != spec.output_dim:
            raise ModelLoadError("Linear head w1 rows must equal output_dim.")
        return
    _validate_poly_layer_shapes(spec)
