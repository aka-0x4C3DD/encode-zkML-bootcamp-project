"""Unit tests for layered packaging, SBOM/checksum reproducibility, and install.sh."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404 - invokes static uv/bash test commands with shell=False
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import generate_sbom, verify_packaging

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"


def _stage_install_fixture(tmp_path: Path) -> None:
    """Stage install.sh and .env.example inside an isolated temporary repo."""
    (tmp_path / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(INSTALL_SH, tmp_path / "scripts" / "install.sh")
    (tmp_path / ".env.example").write_text("ZKML_ENV=development\n", encoding="utf-8")


def test_wheel_and_sdist_build_assets_and_exclusions(tmp_path: Path) -> None:
    """Build wheel and sdist into tmp_path and verify assets, notices, and exclusions."""
    assert shutil.which("uv") is not None
    src_build = tmp_path / "src_build"
    src_build.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(REPO_ROOT / name, src_build / name)
    shutil.copytree(
        REPO_ROOT / "src",
        src_build / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    proc = subprocess.run(  # nosec B603, B607
        ["uv", "build", "--no-sources", "--out-dir", "../dist"],  # noqa: S607
        cwd=src_build,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    dist_dir = tmp_path / "dist"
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


def test_generate_sbom_deterministic_and_path_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CycloneDX/SPDX SBOM determinism, runtime scope, path guard, and SHA256."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "zkml_emotion-1.0.0-py3-none-any.whl").write_bytes(b"wheel-bytes")
    (dist_dir / "zkml_emotion-1.0.0.tar.gz").write_bytes(b"sdist-bytes")

    with pytest.raises(ValueError, match="Unsafe directory"):
        generate_sbom._resolve_safe_dir(Path("/etc/zkml-unsafe"), REPO_ROOT)
    assert generate_sbom.main(["--out-dir", "/etc/zkml-unsafe", "--verify-only"]) == 2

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


def test_install_sh_help_dry_run_update_and_init_env(tmp_path: Path) -> None:
    """Verify install.sh --help, --dry-run, --update, and non-destructive --init-env."""
    help_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--help"],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--mode" in help_proc.stdout

    dry_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "runtime", "--update", "--dry-run"],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0
    assert "uv sync --frozen --reinstall --no-dev" in dry_proc.stdout

    _stage_install_fixture(tmp_path)
    init_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--init-env", "--dry-run"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert init_proc.returncode == 0
    assert not (tmp_path / ".env").exists()

    (tmp_path / ".env").write_text("CUSTOM=keep\n", encoding="utf-8")
    reinit_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "runtime", "--init-env", "--dry-run"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reinit_proc.returncode == 0
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "CUSTOM=keep\n"


def test_install_sh_normalizes_relative_prefix(tmp_path: Path) -> None:
    """Resolve relative --prefix against caller cwd before cd into repo root."""
    _stage_install_fixture(tmp_path)
    rel_dry = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "runtime",
            "--prefix",
            "./rel_env",
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rel_dry.returncode == 0
    assert f"UV_PROJECT_ENVIRONMENT={(tmp_path / 'rel_env').resolve()}" in rel_dry.stdout


def test_install_sh_rejects_invalid_and_empty_extras() -> None:
    """Reject unknown extras and leading, trailing, or consecutive commas in --extras."""
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--extras", "bogus"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--extras", "fhe,"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--extras", ",fhe"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--extras", "fhe,,zkp"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )


def test_install_sh_refuses_basic_protected_paths(tmp_path: Path) -> None:
    """Refuse empty, root, current, and parent paths for --uninstall --prefix."""
    _stage_install_fixture(tmp_path)
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", ""],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", "/"],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", "."],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", ".."],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )


def test_install_sh_refuses_symlinked_protected_paths(tmp_path: Path) -> None:
    """Refuse symlinked HOME and repository root targets for --uninstall --prefix."""
    _stage_install_fixture(tmp_path)
    home_path = Path(os.environ.get("HOME", str(tmp_path))).resolve()
    (tmp_path / "home_link").symlink_to(home_path)
    (tmp_path / "repo_link").symlink_to(REPO_ROOT)

    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./home_link"],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(  # nosec B603, B607
            ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./repo_link"],  # noqa: S607
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )


def test_install_sh_uninstall_and_purge_artifacts_safety(tmp_path: Path) -> None:
    """Remove only marked venvs and managed artifact subdirectories."""
    _stage_install_fixture(tmp_path)
    unmanaged = tmp_path / "unmanaged_venv"
    unmanaged.mkdir()
    (unmanaged / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    unmanaged_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./unmanaged_venv"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unmanaged_proc.returncode != 0
    assert unmanaged.is_dir()

    managed = tmp_path / "managed_venv"
    managed.mkdir()
    (managed / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (managed / ".zkml-emotion-managed").write_text("zkml-emotion-managed\n", encoding="utf-8")
    artifacts_dir = tmp_path / "runtime_artifacts"
    (artifacts_dir / "models").mkdir(parents=True)
    (artifacts_dir / "fhe").mkdir(parents=True)
    (artifacts_dir / "custom_keep.txt").write_text("preserve", encoding="utf-8")
    sibling = tmp_path / "keep_sibling.txt"
    sibling.write_text("safe", encoding="utf-8")

    ok_proc = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--uninstall",
            "--purge-artifacts",
            "--prefix",
            "./managed_venv",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert not managed.exists()
    assert not (artifacts_dir / "models").exists()
    assert not (artifacts_dir / "fhe").exists()
    assert (artifacts_dir / "custom_keep.txt").read_text(encoding="utf-8") == "preserve"
    assert sibling.read_text(encoding="utf-8") == "safe"


def test_verify_packaging_offline_smoke_without_hf_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute verify_packaging --offline with empty HF_HOME to cover offline smoke path."""
    empty_hf = tmp_path / "empty_hf"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    verify_packaging.verify_packaging(REPO_ROOT, offline=True)


def test_verify_packaging_python_version_parsing_and_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalize patch .python-version to major.minor and reject unsupported cycles."""
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        seen_cmds.append(cmd)
        return SimpleNamespace(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(verify_packaging.subprocess, "run", _fake_run)
    verify_packaging._create_isolated_venv("3.13.1\n", tmp_path, {})
    verify_packaging._create_isolated_venv("3.12.9", tmp_path, {})
    assert seen_cmds == [
        ["uv", "venv", "--python", "3.13", "venv"],
        ["uv", "venv", "--python", "3.12", "venv"],
    ]
    with pytest.raises(ValueError, match="Unsupported .python-version"):
        verify_packaging._create_isolated_venv("3.11", tmp_path, {})

    def _raise_value_error(_root: Path, *, offline: bool) -> None:
        del offline
        raise ValueError("Unsupported .python-version '3.11'; expected 3.12, 3.13, or 3.14.")

    monkeypatch.setattr(verify_packaging, "verify_packaging", _raise_value_error)
    assert verify_packaging.main(["--offline"]) == 2


def test_install_sh_refuses_unmanaged_existing_venv(tmp_path: Path) -> None:
    """Refuse overwriting a pre-existing virtualenv missing .zkml-emotion-managed."""
    _stage_install_fixture(tmp_path)
    unmanaged = tmp_path / "unmanaged_venv"
    unmanaged.mkdir()
    (unmanaged / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    wheel_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "wheel", "--prefix", "./unmanaged_venv"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert wheel_proc.returncode != 0
    assert "Refusing to overwrite unmanaged existing" in wheel_proc.stderr
    assert not (unmanaged / ".zkml-emotion-managed").exists()

    runtime_proc = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "runtime",
            "--prefix",
            "./unmanaged_venv",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert runtime_proc.returncode != 0
    assert "Refusing to overwrite unmanaged existing" in runtime_proc.stderr
    assert not (unmanaged / ".zkml-emotion-managed").exists()


def test_install_sh_refuses_nonempty_unmanaged_directory(tmp_path: Path) -> None:
    """Refuse overwriting a non-empty directory lacking pyvenv.cfg and managed marker."""
    _stage_install_fixture(tmp_path)
    nonempty = tmp_path / "nonempty_dir"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("important", encoding="utf-8")

    proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "wheel", "--prefix", "./nonempty_dir"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert "Refusing to overwrite unmanaged existing" in proc.stderr
    assert not (nonempty / ".zkml-emotion-managed").exists()
    assert (nonempty / "keep.txt").read_text(encoding="utf-8") == "important"

    (tmp_path / "dangling_link").symlink_to(tmp_path / "missing_target")
    dangling_proc = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "wheel", "--prefix", "./dangling_link"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dangling_proc.returncode != 0
    assert "Refusing to overwrite unmanaged existing" in dangling_proc.stderr
    assert not (tmp_path / "missing_target").exists()


def _install_fake_uv(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Create a controllable mock uv binary and environment for install.sh failure tests."""
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(exist_ok=True)
    state_dir = tmp_path / "fake_uv_state"
    state_dir.mkdir(exist_ok=True)
    uv_script = fake_bin / "uv"
    uv_script.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'sub="${1:-}"',
                "shift || true",
                'case "$sub" in',
                "  sync)",
                '    if [[ -f "${FAKE_UV_STATE}/partial_dir_only" ]]; then',
                '      mkdir -p "${UV_PROJECT_ENVIRONMENT}"',
                '      touch "${UV_PROJECT_ENVIRONMENT}/partial.tmp"',
                "      exit 1",
                "    fi",
                '    mkdir -p "${UV_PROJECT_ENVIRONMENT}/bin"',
                '    printf "home = /usr/bin\\n" > "${UV_PROJECT_ENVIRONMENT}/pyvenv.cfg"',
                '    if [[ -f "${FAKE_UV_STATE}/fail_sync" ]]; then',
                "      exit 1",
                "    fi",
                "    ;;",
                "  venv)",
                '    target="${@: -1}"',
                '    mkdir -p "${target}/bin"',
                '    printf "home = /usr/bin\\n" > "${target}/pyvenv.cfg"',
                '    touch "${target}/bin/python"',
                "    ;;",
                "  pip)",
                '    if [[ -f "${FAKE_UV_STATE}/fail_pip" ]]; then',
                "      exit 1",
                "    fi",
                "    ;;",
                "  *)",
                "    exit 2",
                "    ;;",
                "esac",
                "",
            ]
        ),
        encoding="utf-8",
    )
    uv_script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "FAKE_UV_STATE": str(state_dir),
    }
    return state_dir, env


def test_install_sh_preserves_ownership_after_failed_project_sync(tmp_path: Path) -> None:
    """Keep ownership or clean partial dirs when uv sync fails mid-install."""
    _stage_install_fixture(tmp_path)
    state_dir, env = _install_fake_uv(tmp_path)

    (state_dir / "fail_sync").write_text("1", encoding="utf-8")
    failed = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "runtime", "--prefix", "./rt_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    rt_env = tmp_path / "rt_env"
    assert (rt_env / "pyvenv.cfg").is_file()
    assert (rt_env / ".zkml-emotion-managed").is_file()

    (state_dir / "fail_sync").unlink()
    updated = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "runtime",
            "--update",
            "--prefix",
            "./rt_env",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert updated.returncode == 0, updated.stderr

    uninstalled = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./rt_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert uninstalled.returncode == 0, uninstalled.stderr
    assert not rt_env.exists()

    (state_dir / "partial_dir_only").write_text("1", encoding="utf-8")
    partial_fail = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "dev", "--prefix", "./broken_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert partial_fail.returncode != 0
    assert not (tmp_path / "broken_env").exists()

    (state_dir / "partial_dir_only").unlink()
    retry_ok = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "dev", "--prefix", "./broken_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert retry_ok.returncode == 0, retry_ok.stderr
    assert (tmp_path / "broken_env" / ".zkml-emotion-managed").is_file()

    unmanaged = tmp_path / "preexisting_unmanaged"
    unmanaged.mkdir()
    (unmanaged / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    refused = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "runtime",
            "--prefix",
            "./preexisting_unmanaged",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "Refusing to overwrite unmanaged existing" in refused.stderr
    assert not (unmanaged / ".zkml-emotion-managed").exists()


def test_install_sh_preserves_ownership_after_failed_wheel_install(tmp_path: Path) -> None:
    """Write managed marker before wheel pip install so --update and --uninstall recover."""
    _stage_install_fixture(tmp_path)
    state_dir, env = _install_fake_uv(tmp_path)
    wheel_path = tmp_path / "zkml_emotion-1.0.0-py3-none-any.whl"
    wheel_path.write_bytes(b"wheel")

    (state_dir / "fail_pip").write_text("1", encoding="utf-8")
    failed = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "wheel",
            "--wheel",
            "./zkml_emotion-1.0.0-py3-none-any.whl",
            "--prefix",
            "./whl_env",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    whl_env = tmp_path / "whl_env"
    assert (whl_env / "pyvenv.cfg").is_file()
    assert (whl_env / ".zkml-emotion-managed").is_file()

    (state_dir / "fail_pip").unlink()
    updated = subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "wheel",
            "--wheel",
            "./zkml_emotion-1.0.0-py3-none-any.whl",
            "--update",
            "--prefix",
            "./whl_env",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert updated.returncode == 0, updated.stderr

    uninstalled = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./whl_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert uninstalled.returncode == 0, uninstalled.stderr
    assert not whl_env.exists()
