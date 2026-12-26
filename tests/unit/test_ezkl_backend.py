from pathlib import Path

import numpy as np
import pytest
from tests.conftest import make_synthetic_head_spec

from zkml_emotion.domain.exceptions import PrivacyBackendError
from zkml_emotion.ml.head import forward_head
from zkml_emotion.privacy.baseline import PlaintextBaselineBackend
from zkml_emotion.privacy.mock_zk import MockZKBackend
from zkml_emotion.privacy.zk_ezkl import EZKLBackend


def test_plaintext_and_mock_zk_report_honest_flags(tmp_path: Path) -> None:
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


def test_ezkl_backend_end_to_end_prove_verify_and_tamper_rejection(tmp_path: Path) -> None:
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

    import json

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
        backend.execute(x, spec, art_dir, tmp_path / "job_2")


def test_ezkl_backend_rejects_mid_execution_vk_swap_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    spec = make_synthetic_head_spec(tmp_path)
    backend = EZKLBackend(max_zkp_posts=2, timeout_sec=10.0)
    art_dir = tmp_path / "ezkl_art_swap"
    backend.prepare(spec, art_dir)

    x = np.full((1, 256), 0.04, dtype=np.float32)

    def swap_vk_prove(**kwargs):
        (art_dir / "vk.key").write_bytes(b"swapped-vk-mid-job")
        return ([0.1] * 7, {"sample_idx": 0, "verified": True})

    monkeypatch.setattr(backend, "_prove_single_sample", swap_vk_prove)
    with pytest.raises(PrivacyBackendError, match="verification key digest changed"):
        backend.execute(x, spec, art_dir, tmp_path / "job_swap")

    backend.prepare(spec, art_dir)
    slow_backend = EZKLBackend(max_zkp_posts=2, timeout_sec=0.05)

    def slow_prove(**kwargs):
        time.sleep(0.25)
        return ([0.1] * 7, {"sample_idx": 0, "verified": True})

    monkeypatch.setattr(slow_backend, "_prove_single_sample", slow_prove)
    with pytest.raises(PrivacyBackendError, match="timeout budget"):
        slow_backend.execute(x, spec, art_dir, tmp_path / "job_slow")
