#!/usr/bin/env python3
"""Clean-environment packaging verification for zkml-emotion wheel and sdist."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess  # nosec B404 - invokes validated uv/venv executables with shell=False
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


def _find_uv() -> str:
    """Return path to the uv binary or raise RuntimeError."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("'uv' executable not found on PATH.")
    return uv_bin


def _run_checked(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command without shell=True and check exit code."""
    try:
        return subprocess.run(  # noqa: S603  # nosec B603 - validated binary, shell=False
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        msg = f"Command failed ({exc.returncode}): {' '.join(cmd)}\n{exc.stderr}"
        raise RuntimeError(msg) from exc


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
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(isolated_home),
        "TMPDIR": str(isolated_tmp),
        "UV_LINK_MODE": "copy",
    }
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    if extra_env:
        env.update(extra_env)
    return env


def _verify_base_dir_and_cli(
    venv_bin: Path,
    workdir: Path,
    env: dict[str, str],
) -> None:
    """Verify CLI entrypoint and non-checkout Settings().base_dir resolution."""
    _run_checked([str(venv_bin / "zkml-emotion"), "--help"], cwd=workdir, env=env)
    check_code = (
        "from pathlib import Path; "
        "from zkml_emotion.config import Settings; "
        "s = Settings(); "
        "assert s.base_dir.resolve() == Path.cwd().resolve(), s.base_dir"
    )
    _run_checked([str(venv_bin / "python"), "-c", check_code], cwd=workdir, env=env)


def _verify_real_backend_and_health(
    venv_bin: Path,
    workdir: Path,
    env: dict[str, str],
) -> None:
    """Run real export-model, plaintext prepare-backend --check, and Flask /health."""
    cli_bin = str(venv_bin / "zkml-emotion")
    _run_checked([cli_bin, "export-model"], cwd=workdir, env=env)
    _run_checked([cli_bin, "prepare-backend", "--backend", "plaintext"], cwd=workdir, env=env)
    _run_checked(
        [cli_bin, "prepare-backend", "--backend", "plaintext", "--check"],
        cwd=workdir,
        env=env,
    )
    health_code = (
        "from zkml_emotion.web import create_app; "
        "app = create_app(); "
        "resp = app.test_client().get('/health'); "
        "assert resp.status_code == 200, (resp.status_code, resp.get_json())"
    )
    _run_checked([str(venv_bin / "python"), "-c", health_code], cwd=workdir, env=env)


def _verify_offline_health_smoke(
    venv_bin: Path,
    workdir: Path,
    env: dict[str, str],
) -> None:
    """Verify Flask /health returns 200 using an offline plaintext stub when HF is absent."""
    smoke_code = (
        "from pathlib import Path; "
        "from zkml_emotion.config import Settings; "
        "from zkml_emotion.domain.models import ClassificationHeadSpec, EMOTION_LABELS; "
        "from zkml_emotion.ml.head import load_head_spec_from_npz; "
        "from zkml_emotion.ml.classifier import DEFAULT_HEAD_NPZ, DEFAULT_HEAD_MANIFEST; "
        "from zkml_emotion.services.pipeline import AnalysisService; "
        "from zkml_emotion.web import create_app; "
        "spec = load_head_spec_from_npz(DEFAULT_HEAD_NPZ, DEFAULT_HEAD_MANIFEST); "
        "class StubClassifier:\n"
        "    profile_name = 'potion_8m'\n"
        "    def head_spec(self): return spec\n"
        "s = Settings(env='testing', privacy_backend='plaintext', rate_limit_enabled=False); "
        "svc = AnalysisService(settings=s, classifier=StubClassifier()); "
        "svc.prepare_backend('plaintext'); "
        "app = create_app(settings=s, service=svc); "
        "resp = app.test_client().get('/health'); "
        "assert resp.status_code == 200, resp.get_json()"
    )
    _run_checked([str(venv_bin / "python"), "-c", smoke_code], cwd=workdir, env=env)


def _verify_upgrade_and_uninstall(
    uv_bin: str,
    venv_python: Path,
    wheel_path: Path,
    workdir: Path,
    offline: bool,
) -> None:
    """Verify wheel reinstall upgrade and clean uninstall preserving user files."""
    sentinel = workdir / "user_preserved.txt"
    sentinel.write_text("keep-me\n", encoding="utf-8")

    reinstall_cmd = [uv_bin, "pip", "install", "--python", str(venv_python), "--reinstall"]
    if offline:
        reinstall_cmd.append("--offline")
    reinstall_cmd.append(str(wheel_path))
    _run_checked(reinstall_cmd, cwd=workdir)

    _run_checked(
        [uv_bin, "pip", "uninstall", "--python", str(venv_python), "zkml-emotion"],
        cwd=workdir,
    )
    probe = _run_checked(
        [
            str(venv_python),
            "-c",
            "import importlib.util; print(importlib.util.find_spec('zkml_emotion'))",
        ],
        cwd=workdir,
    )
    if probe.stdout.strip() != "None":
        raise AssertionError(f"Package still importable after uninstall: {probe.stdout}")
    if sentinel.read_text(encoding="utf-8") != "keep-me\n":
        raise AssertionError("User file was altered during uninstall.")


def verify_packaging(repo_root: Path, offline: bool) -> None:
    """Build wheel/sdist into temp dir and run clean-environment install/smoke/uninstall."""
    uv_bin = _find_uv()
    hf_home = _resolve_hf_home()
    with tempfile.TemporaryDirectory(prefix="zkml_pkg_verify_") as tmp_str:
        tmp_root = Path(tmp_str)
        dist_dir = tmp_root / "dist"
        venv_dir = tmp_root / "venv"
        workdir = tmp_root / "workdir"
        workdir.mkdir(parents=True, exist_ok=True)

        _run_checked([uv_bin, "build", "--no-sources", "--out-dir", str(dist_dir)], cwd=repo_root)
        wheel_path = next(dist_dir.glob("*.whl"))
        sdist_path = next(dist_dir.glob("*.tar.gz"))
        inspect_wheel_archive(wheel_path)
        inspect_sdist_archive(sdist_path)

        py_ver = (repo_root / ".python-version").read_text(encoding="utf-8").strip() or "3.14"
        _run_checked([uv_bin, "venv", "--python", py_ver, str(venv_dir)], cwd=tmp_root)
        venv_bin = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        venv_python = venv_bin / "python"

        install_cmd = [uv_bin, "pip", "install", "--python", str(venv_python)]
        if offline:
            install_cmd.append("--offline")
        install_cmd.append(str(wheel_path))
        _run_checked(install_cmd, cwd=tmp_root)

        base_env = _build_clean_env(hf_home, tmp_root, {"ZKML_PRIVACY_BACKEND": "plaintext"})
        _verify_base_dir_and_cli(venv_bin, workdir, base_env)

        if not offline or _has_cached_potion_model(hf_home):
            _verify_real_backend_and_health(venv_bin, workdir, base_env)
            iso_env = _build_clean_env(
                hf_home,
                tmp_root,
                {
                    "ZKML_PRIVACY_BACKEND": "plaintext",
                    "ZKML_RUNTIME_DIR": str(tmp_root / "isolated_rt"),
                },
            )
            _verify_real_backend_and_health(venv_bin, workdir, iso_env)
        else:
            _verify_offline_health_smoke(venv_bin, workdir, base_env)

        _verify_upgrade_and_uninstall(uv_bin, venv_python, wheel_path, workdir, offline)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for clean-environment packaging verification."""
    parser = argparse.ArgumentParser(description="Verify wheel/sdist packaging in a clean venv.")
    parser.add_argument("--offline", action="store_true", help="Avoid network calls when possible.")
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    verify_packaging(repo_root, offline=args.offline)
    print("[verify_packaging] All wheel, sdist, clean-venv, smoke, and uninstall checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
