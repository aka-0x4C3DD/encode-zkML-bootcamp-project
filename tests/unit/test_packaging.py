"""Unit tests for layered packaging, SBOM/checksum reproducibility, and install.sh."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404 - unit test helper invokes uv/bash with shell=False
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import generate_sbom, verify_packaging

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"


def _run_bash(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a script command safely with shell=False."""
    return subprocess.run(  # noqa: S603  # nosec B603 - test-controlled args, shell=False
        cmd,
        cwd=cwd or REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_wheel_and_sdist_build_assets_and_exclusions(tmp_path: Path) -> None:
    """Build wheel and sdist into tmp_path and verify assets, notices, and exclusions."""
    uv_bin = shutil.which("uv")
    assert uv_bin is not None
    dist_dir = tmp_path / "dist"
    proc = _run_bash([uv_bin, "build", "--no-sources", "--out-dir", str(dist_dir)])
    assert proc.returncode == 0, proc.stderr

    wheel_path = next(dist_dir.glob("*.whl"))
    sdist_path = next(dist_dir.glob("*.tar.gz"))
    verify_packaging.inspect_wheel_archive(wheel_path)
    verify_packaging.inspect_sdist_archive(sdist_path)

    with zipfile.ZipFile(wheel_path) as zf:
        assert any(n.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md") for n in zf.namelist())
    with tarfile.open(sdist_path, "r:gz") as tf:
        assert not any("/tests/" in n or "/.agents/" in n for n in tf.getnames())


def test_verify_packaging_forbidden_entry_rules() -> None:
    """Verify forbidden entry matcher rejects leaks while allowing .env.example and src."""
    assert verify_packaging._has_forbidden_entry(".env")
    assert verify_packaging._has_forbidden_entry("zkml_emotion-1.0.0/.env.production")
    assert verify_packaging._has_forbidden_entry("zkml_emotion-1.0.0/tests/unit/test_x.py")
    assert verify_packaging._has_forbidden_entry(".agents/templates/README.md")
    assert not verify_packaging._has_forbidden_entry("zkml_emotion-1.0.0/.env.example")
    assert not verify_packaging._has_forbidden_entry("src/zkml_emotion/config.py")


def test_generate_sbom_deterministic_and_tamper_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CycloneDX/SPDX SBOM determinism, runtime-only scope, and SHA256 verification."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "zkml_emotion-1.0.0-py3-none-any.whl").write_bytes(b"wheel-bytes")
    (dist_dir / "zkml_emotion-1.0.0.tar.gz").write_bytes(b"sdist-bytes")

    out1 = tmp_path / "sbom1"
    out2 = tmp_path / "sbom2"
    generate_sbom.generate_all(REPO_ROOT, out1, dist_dir)
    generate_sbom.generate_all(REPO_ROOT, out2, dist_dir)

    for fname in (
        "zkml-emotion-core.cdx.json",
        "zkml-emotion-core.spdx.json",
        "zkml-emotion-runtime.cdx.json",
        "zkml-emotion-runtime.spdx.json",
        "SHA256SUMS",
    ):
        assert (out1 / fname).read_text(encoding="utf-8") == (out2 / fname).read_text(
            encoding="utf-8"
        )

    core_spdx = json.loads((out1 / "zkml-emotion-core.spdx.json").read_text(encoding="utf-8"))
    runtime_spdx = json.loads((out1 / "zkml-emotion-runtime.spdx.json").read_text(encoding="utf-8"))
    core_names = {pkg["name"] for pkg in core_spdx["packages"]}
    runtime_names = {pkg["name"] for pkg in runtime_spdx["packages"]}
    assert "tenseal" not in core_names
    assert {"tenseal", "ezkl"} <= runtime_names
    assert "pytest" not in runtime_names and "torch" not in runtime_names

    assert generate_sbom.main(["--out-dir", str(out1), "--verify-only"]) == 0
    (out1 / "zkml-emotion-core.cdx.json").write_text("{}", encoding="utf-8")
    assert generate_sbom.main(["--out-dir", str(out1), "--verify-only"]) == 1


def test_install_sh_help_dry_run_and_init_env(tmp_path: Path) -> None:
    """Verify install.sh --help, --dry-run, invalid flags, and non-destructive --init-env."""
    help_proc = _run_bash(["bash", str(INSTALL_SH), "--help"])
    assert help_proc.returncode == 0
    assert "--mode" in help_proc.stdout

    dry_proc = _run_bash(["bash", str(INSTALL_SH), "--mode", "runtime", "--dry-run"])
    assert dry_proc.returncode == 0
    assert "uv sync --frozen --no-build --no-dev" in dry_proc.stdout

    for bad_extras in ("bogus", "fhe,", ",fhe", "fhe,,zkp"):
        bad_proc = _run_bash(["bash", str(INSTALL_SH), "--extras", bad_extras])
        assert bad_proc.returncode != 0

    iso_repo = tmp_path / "repo"
    (iso_repo / "scripts").mkdir(parents=True)
    shutil.copy2(INSTALL_SH, iso_repo / "scripts" / "install.sh")
    (iso_repo / ".env.example").write_text("ZKML_ENV=development\n", encoding="utf-8")

    init_proc = _run_bash(
        ["bash", str(iso_repo / "scripts" / "install.sh"), "--init-env", "--dry-run"],
        cwd=iso_repo,
    )
    assert init_proc.returncode == 0
    assert not (iso_repo / ".env").exists()

    (iso_repo / ".env").write_text("CUSTOM=keep\n", encoding="utf-8")
    reinit_proc = _run_bash(
        [
            "bash",
            str(iso_repo / "scripts" / "install.sh"),
            "--mode",
            "runtime",
            "--init-env",
            "--dry-run",
        ],
        cwd=iso_repo,
    )
    assert reinit_proc.returncode == 0
    assert (iso_repo / ".env").read_text(encoding="utf-8") == "CUSTOM=keep\n"


def test_install_sh_uninstall_safety_guards(tmp_path: Path) -> None:
    """Refuse protected or unmanaged paths and safely remove only marked venvs."""
    home_dir = os.environ.get("HOME", str(tmp_path))
    for bad_prefix in ("", "/", ".", "..", home_dir, str(REPO_ROOT)):
        proc = _run_bash(["bash", str(INSTALL_SH), "--uninstall", "--prefix", bad_prefix])
        assert proc.returncode != 0

    unmanaged = tmp_path / "unmanaged_venv"
    unmanaged.mkdir()
    (unmanaged / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    unmanaged_proc = _run_bash(["bash", str(INSTALL_SH), "--uninstall", "--prefix", str(unmanaged)])
    assert unmanaged_proc.returncode != 0
    assert unmanaged.is_dir()

    managed = tmp_path / "managed_venv"
    managed.mkdir()
    (managed / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (managed / ".zkml-emotion-managed").write_text("zkml-emotion-managed\n", encoding="utf-8")
    sibling = tmp_path / "keep_sibling.txt"
    sibling.write_text("safe", encoding="utf-8")

    ok_proc = _run_bash(["bash", str(INSTALL_SH), "--uninstall", "--prefix", str(managed)])
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert not managed.exists()
    assert sibling.read_text(encoding="utf-8") == "safe"
