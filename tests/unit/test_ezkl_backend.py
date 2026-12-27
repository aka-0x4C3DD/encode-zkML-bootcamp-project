"""Unit tests for plaintext, mock ZK, and EZKL Halo2 privacy backends."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import make_linear_head_spec, make_synthetic_head_spec
from tests.unit.slow_worker_stub import slow_spawn_prove_worker
from zkml_emotion.domain.exceptions import PrivacyBackendError
from zkml_emotion.ml.head import forward_head
from zkml_emotion.privacy.baseline import PlaintextBaselineBackend
from zkml_emotion.privacy.mock_zk import MockZKBackend
from zkml_emotion.privacy.zk_ezkl import EZKLBackend


def test_plaintext_and_mock_zk_report_honest_flags(tmp_path: Path) -> None:
    """Report verified=False for plaintext/mock backends and is_mock=True only for mock ZK."""
    spec = make_synthetic_head_spec(tmp_path)
    x = np.ones((2, 256), dtype=np.float32) * 0.05
    expected = forward_head(spec, x)

    pt = PlaintextBaselineBackend()
    pt_res = pt.execute(x, spec, tmp_path / "pt", tmp_path / "job_pt")
    assert pt_res.verified is False
    assert pt_res.is_mock is False
    assert np.allclose(pt_res.logits, expected, atol=1e-5)

    mk = MockZKBackend()
    mk_res = mk.execute(x, spec, tmp_path / "mk", tmp_path / "job_mk")
    assert mk_res.verified is False
    assert mk_res.is_mock is True
    assert (tmp_path / "job_mk" / "mock_proof.json").is_file()


def _assert_tampered_proof_and_vk_rejected(
    backend: EZKLBackend,
    tmp_path: Path,
    art_dir: Path,
    proof_path: Path,
    sample_inputs: np.ndarray,
) -> None:
    """Verify tampered proof bytes and tampered verification keys are rejected."""
    spec = make_synthetic_head_spec(tmp_path)
    bad_proof = tmp_path / "tampered_proof.json"
    proof_payload = json.loads(proof_path.read_text(encoding="utf-8"))
    proof_payload["proof"][0] = int(proof_payload["proof"][0]) ^ 0x01
    bad_proof.write_text(json.dumps(proof_payload), encoding="utf-8")
    assert (
        backend.verify_proof_file(
            bad_proof,
            art_dir / "settings.json",
            art_dir / "vk.key",
            art_dir / "kzg.srs",
        )
        is False
    )

    (art_dir / "vk.key").write_bytes(b"tampered")
    assert backend.is_prepared(spec, art_dir) is False
    with pytest.raises(PrivacyBackendError):
        backend.execute(sample_inputs, spec, art_dir, tmp_path / "job_2")


def test_ezkl_backend_end_to_end_prove_verify_and_tamper_rejection(tmp_path: Path) -> None:
    """Prove and verify via EZKL end to end while rejecting caps and tampered artifacts."""
    spec = make_synthetic_head_spec(tmp_path)
    backend = EZKLBackend(max_zkp_posts=2, timeout_sec=60.0)
    art_dir = tmp_path / "ezkl_art"
    job_dir = tmp_path / "ezkl_job"

    x = np.full((1, 256), 0.04, dtype=np.float32)
    with pytest.raises(PrivacyBackendError):
        backend.execute(x, spec, art_dir, job_dir)

    readiness = backend.prepare(spec, art_dir)
    assert readiness.prepared is True
    assert backend.is_prepared(spec, art_dir) is True

    with pytest.raises(PrivacyBackendError, match="exceeds EZKL per-job cap"):
        backend.execute(np.zeros((3, 256), dtype=np.float32), spec, art_dir, job_dir)

    res = backend.execute(x, spec, art_dir, job_dir)
    assert res.verified is True
    assert res.is_mock is False
    assert np.allclose(res.logits, forward_head(spec, x), atol=0.05)

    proof_path = job_dir / "sample_0" / "proof.json"
    assert (
        backend.verify_proof_file(
            proof_path,
            art_dir / "settings.json",
            art_dir / "vk.key",
            art_dir / "kzg.srs",
        )
        is True
    )
    _assert_tampered_proof_and_vk_rejected(backend, tmp_path, art_dir, proof_path, x)


def test_ezkl_backend_rejects_mid_execution_vk_swap_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect mid-job verification key swaps, enforce timeouts, and fail on bad workers."""
    spec = make_synthetic_head_spec(tmp_path)
    backend = EZKLBackend(max_zkp_posts=2, timeout_sec=10.0)
    art_dir = tmp_path / "ezkl_art_swap"
    backend.prepare(spec, art_dir)

    x = np.full((1, 256), 0.04, dtype=np.float32)

    def swap_vk_prove(**_kwargs: object) -> tuple[list[float], dict[str, object]]:
        """Mutate vk.key mid-proof to verify digest-pinning catches TOCTOU tampering."""
        (art_dir / "vk.key").write_bytes(b"swapped-vk-mid-job")
        return ([0.1] * 7, {"sample_idx": 0, "verified": True})

    monkeypatch.setattr(backend, "_prove_single_sample", swap_vk_prove)
    with pytest.raises(PrivacyBackendError, match="verification key digest changed"):
        backend.execute(x, spec, art_dir, tmp_path / "job_swap")

    backend.prepare(spec, art_dir)
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", f"{repo_root}{os.pathsep}{repo_root / 'src'}")
    slow_backend = EZKLBackend(
        max_zkp_posts=2,
        timeout_sec=6.0,
        prove_worker=slow_spawn_prove_worker,
    )
    job_slow = tmp_path / "job_slow"
    stale_dir = job_slow / "sample_0"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_proof = stale_dir / "proof.json"
    stale_proof.write_text("stale", encoding="utf-8")
    with pytest.raises(PrivacyBackendError, match="timeout budget"):
        slow_backend.execute(x, spec, art_dir, job_slow)
    assert (stale_dir / "started.flag").is_file()
    assert not stale_proof.exists()
    assert not (stale_dir / "late_sentinel.txt").exists()

    # Non-picklable local worker converts start failure to PrivacyBackendError cleanly
    bad_backend = EZKLBackend(
        max_zkp_posts=2,
        timeout_sec=1.0,
        prove_worker=lambda _p: None,
    )
    with pytest.raises(PrivacyBackendError, match="proof generation failed"):
        bad_backend.execute(x, spec, art_dir, tmp_path / "job_bad_worker")


def test_ezkl_invalidates_when_profile_or_linear_weights_change(tmp_path: Path) -> None:
    """Invalidate prepared EZKL artifacts when classifier profile or weights change."""
    hartmann = make_linear_head_spec("distilroberta_hartmann", seed=11)
    twitter = make_linear_head_spec("twitter_roberta", seed=12)
    art_dir = tmp_path / "ezkl_lin"
    EZKLBackend(classifier_profile="distilroberta_hartmann").prepare(hartmann, art_dir)

    switched = EZKLBackend(classifier_profile="twitter_roberta")
    assert switched.is_prepared(twitter, art_dir) is False
    with pytest.raises(PrivacyBackendError):
        switched.execute(np.zeros((1, 64), dtype=np.float32), twitter, art_dir, tmp_path / "j_sw")

    reused_profile_diff_weights = EZKLBackend(classifier_profile="distilroberta_hartmann")
    assert reused_profile_diff_weights.is_prepared(twitter, art_dir) is False
