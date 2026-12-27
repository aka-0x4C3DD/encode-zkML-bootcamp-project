"""Unit tests for configuration security, safe I/O containment, and runtime ABI checks."""

import json
import os
import stat
import sys
import tomllib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from packaging.version import Version

from tests.conftest import make_synthetic_head_spec
from zkml_emotion import config as config_mod
from zkml_emotion.config import (
    Settings,
    _parse_numpy_version,
    _resolve_default_base_dir,
    verify_runtime_compatibility,
)
from zkml_emotion.domain.exceptions import ConfigurationError
from zkml_emotion.domain.models import ClassificationHeadSpec
from zkml_emotion.io_safe import (
    resolve_contained_dir,
    resolve_contained_path,
    write_bytes_artifact,
    write_text_artifact,
)
from zkml_emotion.ml.head import forward_head
from zkml_emotion.ml.onnx_exporter import export_head_to_onnx
from zkml_emotion.privacy.fhe_tenseal import FHEClientKeyring, FHEPublicEvaluator


def test_production_requires_strong_secret_key(tmp_path: Path) -> None:
    """Reject weak or short secret keys in production settings."""
    cfg = Settings(env="production", base_dir=tmp_path, secret_key="short")
    with pytest.raises(ConfigurationError):
        cfg.validate_security()


def test_production_forbids_flask_debug(tmp_path: Path) -> None:
    """Forbid enabling Flask debug mode in production settings."""
    cfg = Settings(
        env="production",
        base_dir=tmp_path,
        secret_key="a" * 40,
        flask_debug=True,
    )
    with pytest.raises(ConfigurationError):
        cfg.validate_security()


def test_runtime_paths_resolve_under_configured_runtime_dir(tmp_path: Path) -> None:
    """Resolve artifact directories under the configured runtime directory."""
    cfg = Settings(env="testing", base_dir=tmp_path, runtime_dir=tmp_path / "rt")
    assert cfg.resolve_models_dir() == (tmp_path / "rt" / "models").resolve()
    assert cfg.resolve_fhe_dir() == (tmp_path / "rt" / "fhe").resolve()
    assert cfg.resolve_ezkl_dir() == (tmp_path / "rt" / "ezkl").resolve()
    assert cfg.resolve_results_dir() == (tmp_path / "rt" / "results").resolve()
    assert len(cfg.validate_security()) == 64


def test_io_safe_containment_and_private_mode_enforcement(tmp_path: Path) -> None:
    """Enforce path containment and private file mode bits on artifacts."""
    for bad_name in ("", ".", "..", "../escape.bin", "sub/file.bin", "sub\\file.bin"):
        with pytest.raises(ValueError):
            resolve_contained_path(tmp_path, bad_name)

    sub = resolve_contained_dir(tmp_path, "sample_0")
    assert sub == (tmp_path / "sample_0").resolve() and sub.is_dir()

    txt_path = write_text_artifact(tmp_path, "note.txt", "ok")
    assert txt_path.read_text(encoding="utf-8") == "ok"

    secret_path = tmp_path / "secret.bin"
    secret_path.write_bytes(b"stale")
    secret_path.chmod(0o644)
    written = write_bytes_artifact(tmp_path, "secret.bin", b"new-secret", mode=0o600)
    assert written.read_bytes() == b"new-secret"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600


def test_io_safe_private_mode_fallback_without_fchmod(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback safely when os.fchmod is unavailable during artifact writes."""
    monkeypatch.delattr(os, "fchmod", raising=False)
    target = write_bytes_artifact(tmp_path, "win_secret.bin", b"win-data", mode=0o600)
    assert target.read_bytes() == b"win-data"
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


def _assert_manifest_numpy_floor(repo_root: Path) -> None:
    """Assert pyproject.toml and uv.lock declare Python >=3.12,<3.15 and NumPy >=2.5.5."""
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["requires-python"] == ">=3.12,<3.15"
    assert any(dep.startswith("numpy>=2.5.5") for dep in project["dependencies"])
    extras = project["optional-dependencies"]
    assert {"fhe", "zkp", "transformers", "all"} <= set(extras)
    assert "zkml-emotion[fhe,zkp,transformers]" in extras["all"]

    lock_data = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    numpy_pkgs = [p for p in lock_data.get("package", []) if p.get("name") == "numpy"]
    assert numpy_pkgs and all(
        Version(str(pkg["version"])) >= Version("2.5.5") for pkg in numpy_pkgs
    )


def _assert_head_onnx_and_fhe_parity(
    tmp_path: Path,
    spec: ClassificationHeadSpec,
    features: np.ndarray,
    logits: np.ndarray,
) -> None:
    """Verify ONNX Runtime inference and TenSEAL CKKS FHE evaluation match plaintext logits."""
    exported = export_head_to_onnx(spec, tmp_path / "abi_head.onnx")
    assert exported.max_abs_diff < 1e-5
    session = ort.InferenceSession(str(exported.onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run([exported.output_name], {exported.input_name: features[:1]})[0]
    assert np.allclose(ort_out, logits[:1], atol=1e-5)

    keyring = FHEClientKeyring.generate(spec.architecture)
    enc_features = keyring.encrypt_features(np.ascontiguousarray(features[:1], dtype=np.float64))
    enc_logits = FHEPublicEvaluator().evaluate_encrypted(
        keyring.public_context_bytes(),
        enc_features,
        spec,
    )
    dec_logits = keyring.decrypt_predictions(enc_logits, spec.output_dim)
    assert np.allclose(dec_logits, logits[:1], atol=1e-3)


def test_python_and_numpy_abi_compatibility_across_backends(tmp_path: Path) -> None:
    """Verify Python, NumPy, ONNX, TenSEAL, and EZKL ABI compatibility."""
    py_ver, np_ver = verify_runtime_compatibility()
    assert py_ver >= (3, 12, 0)
    assert np_ver >= (2, 5, 5)
    _assert_manifest_numpy_floor(Path(__file__).resolve().parents[2])

    spec = make_synthetic_head_spec(tmp_path)
    rng = np.random.default_rng(seed=7)
    features = np.ascontiguousarray(
        rng.normal(0.0, 0.25, size=(2, spec.input_dim)),
        dtype=np.float32,
    )
    logits = forward_head(spec, features)
    assert logits.shape == (2, spec.output_dim)
    assert logits.dtype == np.float32
    assert np.all(np.isfinite(logits))

    _assert_head_onnx_and_fhe_parity(tmp_path, spec, features, logits)

    ezkl_payload = {"input_data": [[float(v) for v in features[0]]]}
    round_trip = json.loads(json.dumps(ezkl_payload))
    assert isinstance(round_trip["input_data"][0][0], float)
    assert len(round_trip["input_data"][0]) == spec.input_dim


def test_verify_runtime_compatibility_rejects_unsupported_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported Python and NumPy runtime versions."""
    assert _parse_numpy_version("2.5.5") == (2, 5, 5)
    assert _parse_numpy_version("2.6.0") == (2, 6, 0)
    assert _parse_numpy_version("2.5.5+cpu") == (2, 5, 5)
    assert _parse_numpy_version("2.6.0rc1") == (2, 6, 0)

    monkeypatch.setattr(sys, "version_info", (3, 11, 9, "final", 0))
    with pytest.raises(RuntimeError, match="Unsupported Python runtime"):
        verify_runtime_compatibility()

    monkeypatch.undo()
    for bad_ver in ("2.4.6+cpu", "2.5.5rc1", "2.5.5.dev0", "not-a-version"):
        monkeypatch.setattr(np, "__version__", bad_ver)
        with pytest.raises(RuntimeError, match="NumPy version"):
            verify_runtime_compatibility()


def test_python_314_ssot_consistency() -> None:
    """Verify Python 3.14 SSOT parity across config and lockfiles."""
    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / ".python-version").read_text(encoding="utf-8").strip() == "3.14"

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["requires-python"] == ">=3.12,<3.15"
    assert pyproject["tool"]["ruff"]["target-version"] == "py314"
    assert pyproject["tool"]["mypy"]["python_version"] == "3.14"

    lock_data = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    assert lock_data["requires-python"] == ">=3.12, <3.15"


def test_default_base_dir_checkout_vs_wheel_cwd_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve repo root in checkouts, cwd in installed wheels, and honor overrides."""
    monkeypatch.delenv("ZKML_BASE_DIR", raising=False)
    monkeypatch.delenv("ZKML_RUNTIME_DIR", raising=False)

    assert _resolve_default_base_dir() == config_mod._PACKAGE_REPO_ROOT
    assert Settings().base_dir == config_mod._PACKAGE_REPO_ROOT

    fake_site_pkg = tmp_path / "site_packages"
    fake_site_pkg.mkdir()
    work_dir = tmp_path / "app_cwd"
    work_dir.mkdir()
    monkeypatch.setattr(config_mod, "_PACKAGE_REPO_ROOT", fake_site_pkg)
    monkeypatch.chdir(work_dir)

    assert _resolve_default_base_dir() == work_dir.resolve()
    wheel_settings = Settings()
    assert wheel_settings.base_dir == work_dir.resolve()
    assert wheel_settings.resolve_runtime_dir() == (work_dir / "runtime_artifacts").resolve()

    explicit_base = tmp_path / "explicit_base"
    assert Settings(base_dir=explicit_base).base_dir == explicit_base

    env_base = tmp_path / "env_base"
    monkeypatch.setenv("ZKML_BASE_DIR", str(env_base))
    assert Settings().base_dir == env_base

    env_rt = tmp_path / "env_runtime"
    monkeypatch.setenv("ZKML_RUNTIME_DIR", str(env_rt))
    assert Settings().resolve_runtime_dir() == env_rt.resolve()
