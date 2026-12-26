"""EZKL Halo2/KZG zero-knowledge proof backend for compact classification heads."""

from __future__ import annotations

import asyncio
import inspect
import json
import multiprocessing
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ezkl
import numpy as np

from zkml_emotion.domain.exceptions import PrivacyBackendError
from zkml_emotion.domain.models import (
    BackendReadiness,
    ClassificationHeadSpec,
    ClassifierProfile,
    PrivacyExecutionResult,
    PrivacyMode,
)
from zkml_emotion.io_safe import (
    resolve_contained_dir,
    resolve_contained_path,
    write_json_artifact,
)
from zkml_emotion.ml.head import compute_file_sha256, compute_head_fingerprint
from zkml_emotion.ml.onnx_exporter import export_head_to_onnx

_MANIFEST_NAME = "ezkl.prepared.json"
_ONNX_NAME = "head_model.onnx"
_SETTINGS_NAME = "settings.json"
_CIRCUIT_NAME = "circuit.ezkl"
_VK_NAME = "vk.key"
_PK_NAME = "pk.key"
_SRS_NAME = "kzg.srs"
_CALIBRATION_NAME = "calibration.json"


async def _invoke_ezkl(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke an ezkl API that may return either a direct value or awaitable."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _run_ezkl(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Execute an ezkl call inside a dedicated thread-safe asyncio event loop."""
    return asyncio.run(_invoke_ezkl(fn, *args, **kwargs))


class EZKLBackend:
    """Per-sample Halo2/KZG prover and verifier for the compact classification head."""

    mode: PrivacyMode = "zkp"

    def __init__(
        self,
        classifier_profile: ClassifierProfile = "potion_8m",
        max_zkp_posts: int = 8,
        timeout_sec: float = 60.0,
        prove_worker: Callable[..., None] | None = None,
    ) -> None:
        """Initialize EZKL backend with per-job sample cap and proving timeout."""
        self._classifier_profile = classifier_profile
        self._max_zkp_posts = max_zkp_posts
        self._timeout_sec = timeout_sec
        self._prove_worker = prove_worker or _ezkl_prove_worker

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Export head ONNX, calibrate, compile Halo2 circuit, and pin all SHA-256 digests."""
        artifact_dir = Path(artifact_dir).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)

        onnx_path = resolve_contained_path(artifact_dir, _ONNX_NAME)
        settings_path = resolve_contained_path(artifact_dir, _SETTINGS_NAME)
        circuit_path = resolve_contained_path(artifact_dir, _CIRCUIT_NAME)
        vk_path = resolve_contained_path(artifact_dir, _VK_NAME)
        pk_path = resolve_contained_path(artifact_dir, _PK_NAME)
        srs_path = resolve_contained_path(artifact_dir, _SRS_NAME)
        cal_path = resolve_contained_path(artifact_dir, _CALIBRATION_NAME)

        try:
            export_head_to_onnx(head_spec, onnx_path)
            cal_sample = _build_calibration_sample(head_spec.input_dim)
            write_json_artifact(
                artifact_dir,
                _CALIBRATION_NAME,
                {"input_data": cal_sample.tolist()},
            )
            _run_ezkl(ezkl.gen_settings, str(onnx_path), str(settings_path))
            _run_ezkl(
                ezkl.calibrate_settings,
                str(cal_path),
                str(onnx_path),
                str(settings_path),
                "resources",
            )
            _run_ezkl(
                ezkl.compile_circuit,
                str(onnx_path),
                str(circuit_path),
                str(settings_path),
            )
            _run_ezkl(ezkl.get_srs, str(settings_path), srs_path=str(srs_path))
            _run_ezkl(
                ezkl.setup,
                str(circuit_path),
                str(vk_path),
                str(pk_path),
                srs_path=str(srs_path),
            )
        except Exception as exc:
            raise PrivacyBackendError("Failed to prepare EZKL proving artifacts.") from exc

        digests = {
            "onnx_sha256": compute_file_sha256(onnx_path),
            "settings_sha256": compute_file_sha256(settings_path),
            "circuit_sha256": compute_file_sha256(circuit_path),
            "vk_sha256": compute_file_sha256(vk_path),
            "pk_sha256": compute_file_sha256(pk_path),
            "srs_sha256": compute_file_sha256(srs_path),
        }
        manifest = {
            "backend": self.mode,
            "classifier_profile": self._classifier_profile,
            "architecture": head_spec.architecture,
            "input_dim": head_spec.input_dim,
            "output_dim": head_spec.output_dim,
            "head_manifest_sha256": head_spec.manifest_sha256,
            "head_fingerprint": compute_head_fingerprint(head_spec),
            "digests": digests,
        }
        write_json_artifact(artifact_dir, _MANIFEST_NAME, manifest)

        return BackendReadiness(
            backend=self.mode,
            classifier_profile=self._classifier_profile,
            prepared=True,
            artifact_dir=str(artifact_dir),
            artifacts_digest=digests["vk_sha256"],
            details={"digests": digests, "max_zkp_posts": self._max_zkp_posts},
        )

    def _read_verified_manifest(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> dict[str, str] | None:
        """Load manifest JSON and verify active classifier profile and head fingerprint."""
        manifest_path = resolve_contained_path(artifact_dir, _MANIFEST_NAME, create_base=False)
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        expected_meta = {
            "classifier_profile": self._classifier_profile,
            "architecture": head_spec.architecture,
            "input_dim": head_spec.input_dim,
            "output_dim": head_spec.output_dim,
            "head_manifest_sha256": head_spec.manifest_sha256,
            "head_fingerprint": compute_head_fingerprint(head_spec),
        }
        if any(data.get(key) != value for key, value in expected_meta.items()):
            return None

        digests = data.get("digests")
        if not isinstance(digests, dict):
            return None
        return {k: v for k, v in digests.items() if isinstance(k, str) and isinstance(v, str)}

    def _load_verified_digests(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> dict[str, str] | None:
        """Load and verify existence and SHA-256 digests of all pinned EZKL artifacts."""
        artifact_dir = Path(artifact_dir).resolve()
        digests = self._read_verified_manifest(head_spec, artifact_dir)
        if digests is None:
            return None
        return _verify_artifact_digests(artifact_dir, digests)

    def is_prepared(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> bool:
        """Verify existence and SHA-256 digests of all pinned EZKL artifacts."""
        return self._load_verified_digests(head_spec, artifact_dir) is not None

    def verify_proof_file(
        self,
        proof_path: Path,
        settings_path: Path,
        vk_path: Path,
        srs_path: Path,
    ) -> bool:
        """Verify an EZKL proof against pinned settings, VK, and SRS, returning False if invalid."""
        if not (proof_path.is_file() and settings_path.is_file() and vk_path.is_file()):
            return False
        try:
            ok = _run_ezkl(
                ezkl.verify,
                str(proof_path),
                str(settings_path),
                str(vk_path),
                srs_path=str(srs_path),
            )
            return bool(ok)
        except Exception:
            return False

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Prove and verify each sample sequentially inside job_dir and return bound logits."""
        start = time.perf_counter()
        artifact_dir = Path(artifact_dir).resolve()
        pinned_digests = self._load_verified_digests(head_spec, artifact_dir)
        if pinned_digests is None:
            raise PrivacyBackendError(
                "EZKL artifacts are missing, stale, or failed SHA-256 verification. "
                "Run `zkml-emotion prepare-backend` with ZKML_PRIVACY_BACKEND=zkp first."
            )

        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != head_spec.input_dim:
            raise PrivacyBackendError(
                f"Expected shape (N, {head_spec.input_dim}), got {arr.shape}."
            )
        if arr.shape[0] > self._max_zkp_posts:
            raise PrivacyBackendError(
                f"Sample count {arr.shape[0]} exceeds EZKL per-job cap {self._max_zkp_posts}."
            )

        settings_path = resolve_contained_path(artifact_dir, _SETTINGS_NAME, create_base=False)
        circuit_path = resolve_contained_path(artifact_dir, _CIRCUIT_NAME, create_base=False)
        vk_path = resolve_contained_path(artifact_dir, _VK_NAME, create_base=False)
        pk_path = resolve_contained_path(artifact_dir, _PK_NAME, create_base=False)
        srs_path = resolve_contained_path(artifact_dir, _SRS_NAME, create_base=False)

        verified_logits: list[list[float]] = []
        proof_summaries: list[dict[str, Any]] = []

        for idx, row in enumerate(arr):
            remaining = self._timeout_sec - (time.perf_counter() - start)
            if remaining <= 0:
                raise PrivacyBackendError("EZKL proving exceeded per-job timeout budget.")
            sample_logits, summary = self._prove_single_sample(
                row=row,
                sample_idx=idx,
                output_dim=head_spec.output_dim,
                job_dir=job_dir,
                circuit_path=circuit_path,
                settings_path=settings_path,
                vk_path=vk_path,
                pk_path=pk_path,
                srs_path=srs_path,
                timeout_sec=remaining,
            )
            verified_logits.append(sample_logits)
            proof_summaries.append(summary)

        if (time.perf_counter() - start) > self._timeout_sec:
            raise PrivacyBackendError("EZKL proving exceeded per-job timeout budget.")
        all_verified = bool(proof_summaries) and all(item["verified"] for item in proof_summaries)
        if not all_verified:
            raise PrivacyBackendError("One or more EZKL sample proofs failed verification.")

        vk_sha = compute_file_sha256(vk_path)
        if vk_sha != pinned_digests["vk_sha256"]:
            raise PrivacyBackendError("EZKL verification key digest changed during execution.")
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return PrivacyExecutionResult(
            logits=np.asarray(verified_logits, dtype=np.float32),
            mode=self.mode,
            verified=True,
            is_mock=False,
            privacy_boundary="verifiable_head_zkp",
            execution_ms=elapsed_ms,
            artifacts_digest=vk_sha,
            metadata={
                "sample_count": len(proof_summaries),
                "proved_sample_count": len(proof_summaries),
                "vk_sha256": vk_sha,
                "architecture": head_spec.architecture,
                "proof_scope": "classification_head_only",
            },
        )

    def _prove_single_sample(
        self,
        *,
        row: np.ndarray,
        sample_idx: int,
        output_dim: int,
        job_dir: Path,
        circuit_path: Path,
        settings_path: Path,
        vk_path: Path,
        pk_path: Path,
        srs_path: Path,
        timeout_sec: float | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        """Generate witness, Halo2 proof, and verify one feature vector."""
        sample_dir = resolve_contained_dir(job_dir, f"sample_{sample_idx}")
        witness_path = resolve_contained_path(sample_dir, "witness.json")
        proof_path = resolve_contained_path(sample_dir, "proof.json")

        input_path = write_json_artifact(
            sample_dir,
            "input.json",
            {"input_data": [row.astype(float).tolist()]},
        )
        budget = self._timeout_sec if timeout_sec is None else timeout_sec
        _run_prove_subprocess(
            budget,
            (
                str(input_path),
                str(circuit_path),
                str(witness_path),
                str(vk_path),
                str(pk_path),
                str(srs_path),
                str(proof_path),
            ),
            worker_fn=self._prove_worker,
            sample_idx=sample_idx,
        )

        verified = self.verify_proof_file(proof_path, settings_path, vk_path, srs_path)
        logits = _extract_verified_logits(proof_path, output_dim)
        return logits, {"sample_idx": sample_idx, "verified": verified}


def _verify_artifact_digests(artifact_dir: Path, digests: dict[str, str]) -> dict[str, str] | None:
    """Verify existence and SHA-256 digests for all 6 required EZKL files."""
    expected_files = (
        ("onnx_sha256", _ONNX_NAME),
        ("settings_sha256", _SETTINGS_NAME),
        ("circuit_sha256", _CIRCUIT_NAME),
        ("vk_sha256", _VK_NAME),
        ("pk_sha256", _PK_NAME),
        ("srs_sha256", _SRS_NAME),
    )
    verified: dict[str, str] = {}
    for key, filename in expected_files:
        path = resolve_contained_path(artifact_dir, filename, create_base=False)
        expected_digest = digests.get(key)
        if not expected_digest or not path.is_file():
            return None
        if expected_digest != compute_file_sha256(path):
            return None
        verified[key] = expected_digest
    return verified


def _ezkl_prove_worker(
    input_path: str,
    circuit_path: str,
    witness_path: str,
    vk_path: str,
    pk_path: str,
    srs_path: str,
    proof_path: str,
) -> None:
    """Run EZKL witness generation and proving in an isolated child process."""
    _run_ezkl(
        ezkl.gen_witness,
        input_path,
        circuit_path,
        witness_path,
        vk_path=vk_path,
        srs_path=srs_path,
    )
    _run_ezkl(
        ezkl.prove,
        witness_path,
        circuit_path,
        pk_path,
        proof_path=proof_path,
        srs_path=srs_path,
    )


def _run_prove_subprocess(
    timeout_sec: float,
    args: tuple[str, str, str, str, str, str, str],
    *,
    worker_fn: Callable[..., None],
    sample_idx: int,
) -> None:
    """Execute worker_fn in a killable spawn process terminated on timeout."""
    if timeout_sec <= 0:
        raise PrivacyBackendError("EZKL proving exceeded per-job timeout budget.")
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(target=worker_fn, args=args)
    proc.start()
    proc.join(timeout=timeout_sec)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise PrivacyBackendError("EZKL proving exceeded per-job timeout budget.")
    if proc.exitcode != 0:
        raise PrivacyBackendError(f"EZKL proof generation failed on sample {sample_idx}.")


def _build_calibration_sample(input_dim: int) -> np.ndarray:
    """Create a deterministic unit-norm calibration vector matching [1, input_dim]."""
    rng = np.random.default_rng(seed=2026)
    vec = rng.normal(0.0, 1.0, size=(1, input_dim)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return vec


def _extract_verified_logits(proof_path: Path, output_dim: int) -> list[float]:
    """Read rescaled public outputs directly from proof.json."""
    try:
        payload = json.loads(proof_path.read_text(encoding="utf-8"))
        outputs = payload["pretty_public_inputs"]["rescaled_outputs"][0]
    except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise PrivacyBackendError("Proof file missing expected public output logits.") from exc
    if len(outputs) < output_dim:
        raise PrivacyBackendError("Proof public outputs shorter than head output_dim.")
    return [float(val) for val in outputs[:output_dim]]
