"""Regression tests for install.sh ownership preservation and failure recovery."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404 - invokes static bash test commands with shell=False
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"

_FAKE_UV_SCRIPT = "\n".join(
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
)


def _setup_fake_install_env(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Stage install.sh, .env.example, and a mock uv binary inside tmp_path."""
    (tmp_path / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(INSTALL_SH, tmp_path / "scripts" / "install.sh")
    (tmp_path / ".env.example").write_text("ZKML_ENV=development\n", encoding="utf-8")

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(exist_ok=True)
    state_dir = tmp_path / "fake_uv_state"
    state_dir.mkdir(exist_ok=True)

    uv_script = fake_bin / "uv"
    uv_script.write_text(_FAKE_UV_SCRIPT, encoding="utf-8")
    uv_script.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "FAKE_UV_STATE": str(state_dir),
    }
    return state_dir, env


def test_failed_project_sync_preserves_ownership_for_update(tmp_path: Path) -> None:
    """Stamp marker when uv sync fails after pyvenv.cfg so --update recovers."""
    state_dir, env = _setup_fake_install_env(tmp_path)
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


def test_failed_project_sync_allows_uninstall(tmp_path: Path) -> None:
    """Allow --uninstall to clean up a runtime venv whose uv sync failed."""
    state_dir, env = _setup_fake_install_env(tmp_path)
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

    uninstalled = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./rt_env"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert uninstalled.returncode == 0, uninstalled.stderr
    assert not (tmp_path / "rt_env").exists()


def test_failed_sync_without_pyvenv_removes_partial_dir(tmp_path: Path) -> None:
    """Remove partial non-venv dirs on failure so a clean retry succeeds."""
    state_dir, env = _setup_fake_install_env(tmp_path)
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


def test_failed_sync_still_refuses_preexisting_unmanaged_venv(tmp_path: Path) -> None:
    """Pre-existing unmanaged virtualenvs must still be rejected and left unstamped."""
    _, env = _setup_fake_install_env(tmp_path)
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


def _run_wheel_install(
    tmp_path: Path, env: dict[str, str], *, update: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run wheel-mode install.sh against ./a.whl and ./w inside tmp_path."""
    if update:
        return subprocess.run(  # nosec B603, B607
            [  # noqa: S607
                "bash",
                "scripts/install.sh",
                "--mode",
                "wheel",
                "--wheel",
                "./a.whl",
                "--update",
                "--prefix",
                "./w",
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    return subprocess.run(  # nosec B603, B607
        [  # noqa: S607
            "bash",
            "scripts/install.sh",
            "--mode",
            "wheel",
            "--wheel",
            "./a.whl",
            "--prefix",
            "./w",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_failed_wheel_install_marks_managed_and_updates(tmp_path: Path) -> None:
    """Write managed marker before wheel pip install so --update recovers."""
    state_dir, env = _setup_fake_install_env(tmp_path)
    (tmp_path / "a.whl").write_bytes(b"wheel")
    (state_dir / "fail_pip").write_text("1", encoding="utf-8")

    failed = _run_wheel_install(tmp_path, env)
    assert failed.returncode != 0
    assert (tmp_path / "w" / "pyvenv.cfg").is_file()
    assert (tmp_path / "w" / ".zkml-emotion-managed").is_file()

    (state_dir / "fail_pip").unlink()
    updated = _run_wheel_install(tmp_path, env, update=True)
    assert updated.returncode == 0, updated.stderr


def test_failed_wheel_install_allows_uninstall(tmp_path: Path) -> None:
    """Allow --uninstall to clean up a wheel venv whose pip install failed."""
    state_dir, env = _setup_fake_install_env(tmp_path)
    (tmp_path / "a.whl").write_bytes(b"wheel")
    (state_dir / "fail_pip").write_text("1", encoding="utf-8")

    assert _run_wheel_install(tmp_path, env).returncode != 0
    uninstalled = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--uninstall", "--prefix", "./w"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert uninstalled.returncode == 0, uninstalled.stderr
    assert not (tmp_path / "w").exists()


def test_failed_install_in_empty_dir_cleans_partial_contents(tmp_path: Path) -> None:
    """Clean partial contents inside an initially empty directory without deleting the dir."""
    state_dir, env = _setup_fake_install_env(tmp_path)
    empty_prefix = tmp_path / "empty_prefix"
    empty_prefix.mkdir()
    (state_dir / "partial_dir_only").write_text("1", encoding="utf-8")

    failed = subprocess.run(  # nosec B603, B607
        ["bash", "scripts/install.sh", "--mode", "runtime", "--prefix", "./empty_prefix"],  # noqa: S607
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    assert empty_prefix.is_dir()
    assert list(empty_prefix.iterdir()) == []
