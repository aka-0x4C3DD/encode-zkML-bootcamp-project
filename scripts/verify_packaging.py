#!/usr/bin/env python3
"""Clean-environment packaging verification for zkml-emotion wheel and sdist."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess  # nosec B404 - invokes static uv and venv executables with shell=False
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REQUIRED_WHEEL_ASSETS = (
    "zkml_emotion/ml/assets/potion_emotion_head_v1.npz",
    "zkml_emotion/ml/assets/potion_emotion_head_v1.json",
    "zkml_emotion/web/templates/index.html",
    "zkml_emotion/web/static/js/app.js",
    "zkml_emotion/web/static/css/styles.css",
)

REQUIRED_WHEEL_LICENSES = (
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
)

FORBIDDEN_ARCHIVE_PREFIXES = (
    "tests/",
    ".agents/",
    ".gitar/",
    ".github/",
    ".qlty/",
    "screenshots/",
    "runtime_artifacts/",
    "graphify-out/",
    "sbom/",
    "dist/",
)

_STAGE_BUILD_FILES = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
)


def _check_proc(proc: subprocess.CompletedProcess[str]) -> subprocess.CompletedProcess[str]:
    """Raise a diagnostic RuntimeError if a completed subprocess failed."""
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {proc.args}\n{proc.stderr}")
    return proc


def _has_forbidden_entry(entry_name: str) -> bool:
    """Return True if an archive path leaks forbidden repository or env files."""
    normalized = entry_name.removeprefix("./").lstrip("/")
    if "/" in normalized and normalized.split("/", 1)[0].startswith("zkml_emotion-"):
        normalized = normalized.split("/", 1)[1]
    if normalized == ".env" or (normalized.startswith(".env.") and normalized != ".env.example"):
        return True
    return any(
        normalized == prefix.rstrip("/") or normalized.startswith(prefix)
        for prefix in FORBIDDEN_ARCHIVE_PREFIXES
    )


def _assert_wheel_licenses(names: set[str]) -> None:
    """Verify required license files exist inside wheel dist-info."""
    for lic in REQUIRED_WHEEL_LICENSES:
        if not any(name.endswith(f".dist-info/licenses/{lic}") for name in names):
            raise AssertionError(f"Missing required wheel license file: {lic}")


def inspect_wheel_archive(wheel_path: Path) -> None:
    """Verify required runtime assets and license files are present in wheel."""
    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
    missing = [asset for asset in REQUIRED_WHEEL_ASSETS if asset not in names]
    if missing:
        raise AssertionError(f"Missing required wheel assets: {missing}")
    _assert_wheel_licenses(names)
    leaked = [name for name in sorted(names) if _has_forbidden_entry(name)]
    if leaked:
        raise AssertionError(f"Forbidden paths found in wheel: {leaked}")


def inspect_sdist_archive(sdist_path: Path) -> None:
    """Verify sdist includes package metadata and excludes forbidden paths."""
    with tarfile.open(sdist_path, "r:gz") as tf:
        names = tf.getnames()
    leaked = [name for name in sorted(names) if _has_forbidden_entry(name)]
    if leaked:
        raise AssertionError(f"Forbidden paths found in sdist: {leaked}")
    if not any(name.endswith("/THIRD_PARTY_NOTICES.md") for name in names):
        raise AssertionError("Missing THIRD_PARTY_NOTICES.md in sdist.")


def _resolve_hf_home() -> Path | None:
    """Return cached Hugging Face home directory if present locally."""
    env_hf = os.environ.get("HF_HOME", "").strip()
    candidate = Path(env_hf) if env_hf else (Path.home() / ".cache" / "huggingface")
    return candidate if candidate.is_dir() else None


def _has_cached_potion_model(hf_home: Path | None) -> bool:
    """Return True if minishlab/potion-base-8M exists in local Hugging Face cache."""
    if hf_home is None:
        return False
    return (hf_home / "hub" / "models--minishlab--potion-base-8M").is_dir()


def _build_clean_env(
    hf_home: Path | None,
    tmp_root: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct minimal isolated environment for subprocess execution outside repo."""
    isolated_home = tmp_root / "home"
    isolated_tmp = tmp_root / "tmp"
    isolated_home.mkdir(parents=True, exist_ok=True)
    isolated_tmp.mkdir(parents=True, exist_ok=True)
    uv_cache = os.environ.get("UV_CACHE_DIR", "").strip() or str(Path.home() / ".cache" / "uv")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(isolated_home),
        "TMPDIR": str(isolated_tmp),
        "UV_CACHE_DIR": uv_cache,
        "UV_LINK_MODE": "copy",
    }
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    if extra_env:
        env.update(extra_env)
    return env


def _stage_minimal_build_context(repo_root: Path, src_build: Path) -> None:
    """Copy only packaging build inputs into an isolated temporary build directory."""
    src_build.mkdir(parents=True, exist_ok=True)
    for rel_name in _STAGE_BUILD_FILES:
        shutil.copy2(repo_root / rel_name, src_build / rel_name)
    shutil.copytree(
        repo_root / "src",
        src_build / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def _create_isolated_venv(py_ver: str, tmp_root: Path, env: dict[str, str]) -> None:
    """Create clean virtual environment for the configured Python cycle."""
    major_minor = ".".join(py_ver.strip().split(".")[:2])
    if major_minor == "3.14":
        proc = subprocess.run(  # nosec B603, B607
            ["uv", "venv", "--python", "3.14", "venv"],  # noqa: S607
            cwd=tmp_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    elif major_minor == "3.13":
        proc = subprocess.run(  # nosec B603, B607
            ["uv", "venv", "--python", "3.13", "venv"],  # noqa: S607
            cwd=tmp_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    elif major_minor == "3.12":
        proc = subprocess.run(  # nosec B603, B607
            ["uv", "venv", "--python", "3.12", "venv"],  # noqa: S607
            cwd=tmp_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        raise ValueError(f"Unsupported .python-version {py_ver!r}; expected 3.12, 3.13, or 3.14.")
    _check_proc(proc)


def _install_wheel(tmp_root: Path, env: dict[str, str], offline: bool) -> None:
    """Install built wheel from dist/ into venv using static uv pip arguments."""
    if offline:
        proc = subprocess.run(  # nosec B603, B607
            [  # noqa: S607
                "uv",
                "pip",
                "install",
                "--python",
                "venv/bin/python",
                "--offline",
                "--find-links",
                "dist",
                "zkml-emotion",
            ],
            cwd=tmp_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        proc = subprocess.run(  # nosec B603, B607
            [  # noqa: S607
                "uv",
                "pip",
                "install",
                "--python",
                "venv/bin/python",
                "--find-links",
                "dist",
                "zkml-emotion",
            ],
            cwd=tmp_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    _check_proc(proc)


def _verify_base_dir_and_cli(workdir: Path, env: dict[str, str]) -> None:
    """Verify CLI entrypoint and non-checkout Settings().base_dir resolution."""
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            ["../venv/bin/zkml-emotion", "--help"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            [
                "../venv/bin/python",
                "-c",
                "from pathlib import Path; from zkml_emotion.config import Settings; "
                "s = Settings(); assert s.base_dir.resolve() == Path.cwd().resolve(), s.base_dir",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def _verify_real_backend_and_health(workdir: Path, env: dict[str, str]) -> None:
    """Run real export-model, plaintext prepare-backend --check, and Flask /health."""
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            ["../venv/bin/zkml-emotion", "export-model"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            ["../venv/bin/zkml-emotion", "prepare-backend", "--backend", "plaintext"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            ["../venv/bin/zkml-emotion", "prepare-backend", "--backend", "plaintext", "--check"],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            [
                "../venv/bin/python",
                "-c",
                "from zkml_emotion.web import create_app; app = create_app(); "
                "resp = app.test_client().get('/health'); "
                "assert resp.status_code == 200, (resp.status_code, resp.get_json())",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def _verify_offline_health_smoke(workdir: Path, env: dict[str, str]) -> None:
    """Verify Flask /health returns 200 using an offline plaintext stub when HF is absent."""
    _check_proc(
        subprocess.run(  # noqa: S603, S607  # nosec B603, B607
            [
                "../venv/bin/python",
                "-c",
                "from zkml_emotion.config import Settings; "
                "from zkml_emotion.ml.head import load_head_spec_from_npz; "
                "from zkml_emotion.ml.classifier import DEFAULT_HEAD_NPZ, DEFAULT_HEAD_MANIFEST; "
                "from zkml_emotion.services.pipeline import AnalysisService; "
                "from zkml_emotion.web import create_app; "
                "spec = load_head_spec_from_npz(DEFAULT_HEAD_NPZ, DEFAULT_HEAD_MANIFEST)\n"
                "class StubClassifier:\n"
                "    profile_name = 'potion_8m'\n"
                "    def head_spec(self): return spec\n"
                "s = Settings(\n"
                "    env='testing', privacy_backend='plaintext', rate_limit_enabled=False\n"
                "); "
                "svc = AnalysisService(settings=s, classifier=StubClassifier()); "
                "svc.prepare_backend('plaintext'); "
                "app = create_app(settings=s, service=svc); "
                "resp = app.test_client().get('/health'); "
                "assert resp.status_code == 200, resp.get_json()",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )


def _verify_reinstall_upgrade(workdir: Path, env: dict[str, str], offline: bool) -> None:
    """Verify wheel reinstall upgrade inside the isolated venv."""
    if offline:
        reinstall = subprocess.run(  # nosec B603, B607
            [  # noqa: S607
                "uv",
                "pip",
                "install",
                "--python",
                "../venv/bin/python",
                "--reinstall-package",
                "zkml-emotion",
                "--offline",
                "--find-links",
                "../dist",
                "zkml-emotion",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        reinstall = subprocess.run(  # nosec B603, B607
            [  # noqa: S607
                "uv",
                "pip",
                "install",
                "--python",
                "../venv/bin/python",
                "--reinstall-package",
                "zkml-emotion",
                "--find-links",
                "../dist",
                "zkml-emotion",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    _check_proc(reinstall)


def _verify_clean_uninstall(workdir: Path, env: dict[str, str]) -> None:
    """Verify clean uninstall removes zkml_emotion while preserving user files."""
    sentinel = workdir / "user_preserved.txt"
    sentinel.write_text("keep-me\n", encoding="utf-8")

    _check_proc(
        subprocess.run(  # nosec B603, B607
            ["uv", "pip", "uninstall", "--python", "../venv/bin/python", "zkml-emotion"],  # noqa: S607
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    probe = _check_proc(
        subprocess.run(  # nosec B603
            [
                "../venv/bin/python",
                "-c",
                "import importlib.util; print(importlib.util.find_spec('zkml_emotion'))",
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    )
    if probe.stdout.strip() != "None":
        raise AssertionError(f"Package still importable after uninstall: {probe.stdout}")
    if sentinel.read_text(encoding="utf-8") != "keep-me\n":
        raise AssertionError("User file was altered during uninstall.")


def verify_packaging(repo_root: Path, offline: bool) -> None:
    """Build wheel/sdist into temp dir and run clean-environment install/smoke/uninstall."""
    if not shutil.which("uv"):
        raise RuntimeError("'uv' executable not found on PATH.")
    hf_home = _resolve_hf_home()
    with tempfile.TemporaryDirectory(prefix="zkml_pkg_verify_") as tmp_str:
        tmp_root = Path(tmp_str)
        src_build = tmp_root / "src_build"
        dist_dir = tmp_root / "dist"
        workdir = tmp_root / "workdir"
        workdir.mkdir(parents=True, exist_ok=True)
        _stage_minimal_build_context(repo_root, src_build)

        clean_env = _build_clean_env(hf_home, tmp_root, {"ZKML_PRIVACY_BACKEND": "plaintext"})
        _check_proc(
            subprocess.run(  # nosec B603, B607
                ["uv", "build", "--no-sources", "--out-dir", "../dist"],  # noqa: S607
                cwd=src_build,
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
        )
        wheel_path = next(dist_dir.glob("*.whl"))
        sdist_path = next(dist_dir.glob("*.tar.gz"))
        inspect_wheel_archive(wheel_path)
        inspect_sdist_archive(sdist_path)

        py_ver_file = repo_root / ".python-version"
        py_ver = (
            py_ver_file.read_text(encoding="utf-8").strip() if py_ver_file.is_file() else "3.14"
        )
        _create_isolated_venv(py_ver, tmp_root, clean_env)
        _install_wheel(tmp_root, clean_env, offline)
        _verify_base_dir_and_cli(workdir, clean_env)

        if not offline or _has_cached_potion_model(hf_home):
            _verify_real_backend_and_health(workdir, clean_env)
            iso_env = _build_clean_env(
                hf_home,
                tmp_root,
                {
                    "ZKML_PRIVACY_BACKEND": "plaintext",
                    "ZKML_RUNTIME_DIR": str(tmp_root / "isolated_rt"),
                },
            )
            _verify_real_backend_and_health(workdir, iso_env)
        else:
            _verify_offline_health_smoke(workdir, clean_env)

        _verify_reinstall_upgrade(workdir, clean_env, offline)
        _verify_clean_uninstall(workdir, clean_env)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for clean-environment packaging verification."""
    parser = argparse.ArgumentParser(description="Verify wheel/sdist packaging in a clean venv.")
    parser.add_argument("--offline", action="store_true", help="Avoid network calls when possible.")
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        verify_packaging(repo_root, offline=args.offline)
    except ValueError as exc:
        print(f"[verify_packaging] ERROR: {exc}", file=sys.stderr)
        return 2
    print("[verify_packaging] All wheel, sdist, clean-venv, smoke, and uninstall checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
