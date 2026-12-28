#!/usr/bin/env python3
"""Stage and deploy zkml-emotion to a Hugging Face Docker Space."""

from __future__ import annotations

import argparse
import http.client
import importlib
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ALLOWLISTED_ROOT_FILES = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "requirements.txt",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
)
ENTRYPOINT_REL_PATH = Path("scripts") / "docker-entrypoint.sh"
SPACE_CARD_REL_PATH = Path("deploy") / "huggingface" / "README.md"
ALLOWED_STAGED_TOP_LEVEL = {
    *ALLOWLISTED_ROOT_FILES,
    "README.md",
    "src",
    "scripts",
}
FORBIDDEN_PATH_PARTS = {
    ".env",
    ".git",
    ".github",
    ".gitar",
    ".qlty",
    ".agents",
    ".venv",
    "venv",
    "tests",
    "runtime_artifacts",
    "screenshots",
    "dist",
    "build",
    "sbom",
    "graphify-out",
    "_site",
    "__pycache__",
}
SPACE_VARIABLES: dict[str, str] = {
    "ZKML_ENV": "production",
    "ZKML_PRIVACY_BACKEND": "fhe",
    "ZKML_PREWARM_BACKENDS": "fhe,zkp",
    "ZKML_TRUST_PROXY_HEADERS": "true",
    "ZKML_ALLOW_EMBED_ORIGIN": "https://huggingface.co",
}
ERROR_STAGES = frozenset({"RUNTIME_ERROR", "BUILD_ERROR", "CONFIG_ERROR", "NO_APP_FILE"})
_SPACE_ID_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
_RELEASE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]{6,64}$")


def resolve_safe_dir(raw_path: Path, repo_root: Path) -> Path:
    """Resolve directory path and enforce containment within repo_root or system tempdir."""
    base = repo_root.resolve()
    tmp_base = Path(tempfile.gettempdir()).resolve()
    candidate = raw_path if raw_path.is_absolute() else (base / raw_path)
    resolved = candidate.resolve()
    if resolved in {base, tmp_base}:
        raise ValueError(f"Refusing to stage directly into root directory: {resolved}")
    if not any(resolved == root or resolved.is_relative_to(root) for root in (base, tmp_base)):
        raise ValueError(f"Unsafe directory outside repo or temp root: {resolved}")
    return resolved


def _clear_directory_contents(directory: Path) -> None:
    """Ensure directory exists and clear any prior staged entries."""
    directory.mkdir(parents=True, exist_ok=True)
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _is_forbidden_entry(rel_path: Path) -> bool:
    """Return True if a staged relative path matches any forbidden file or prefix."""
    for part in rel_path.parts:
        if part in FORBIDDEN_PATH_PARTS or part.startswith(".env"):
            return True
        if part.endswith((".pyc", ".pyo")):
            return True
    return False


def _assert_staged_bundle_clean(stage_dir: Path) -> None:
    """Verify staged directory contains only allowlisted inputs and zero forbidden files."""
    for child in stage_dir.iterdir():
        if child.name not in ALLOWED_STAGED_TOP_LEVEL:
            raise AssertionError(f"Unexpected top-level entry in staged bundle: {child.name}")
    scripts_dir = stage_dir / "scripts"
    if not (scripts_dir / "docker-entrypoint.sh").is_file():
        raise AssertionError("Missing scripts/docker-entrypoint.sh in staged bundle.")
    for script_child in scripts_dir.iterdir():
        if script_child.name != "docker-entrypoint.sh":
            raise AssertionError(f"Unexpected file in staged scripts/: {script_child.name}")
    for entry in stage_dir.rglob("*"):
        rel_path = entry.relative_to(stage_dir)
        if _is_forbidden_entry(rel_path):
            raise AssertionError(f"Forbidden file or directory staged: {rel_path}")


def _inject_dockerfile_release(dockerfile_path: Path, release_sha: str) -> None:
    """Pin ZKML_RELEASE_SHA build arg inside the staged Space Dockerfile."""
    cleaned = release_sha.strip()
    if not _RELEASE_TOKEN_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid release SHA token for staged Dockerfile: {release_sha!r}")
    content = dockerfile_path.read_text(encoding="utf-8")
    needle = 'ARG ZKML_RELEASE_SHA=""'
    if needle not in content:
        raise ValueError("Staged Dockerfile missing ARG ZKML_RELEASE_SHA placeholder.")
    dockerfile_path.write_text(
        content.replace(needle, f'ARG ZKML_RELEASE_SHA="{cleaned}"', 1),
        encoding="utf-8",
    )


def stage_space_bundle(repo_root: Path, out_dir: Path, *, release_sha: str = "") -> Path:
    """Copy minimal allowlisted Hugging Face Docker Space build context into out_dir."""
    safe_out_dir = resolve_safe_dir(out_dir, repo_root)
    _clear_directory_contents(safe_out_dir)

    for rel_name in ALLOWLISTED_ROOT_FILES:
        src_file = repo_root / rel_name
        if not src_file.is_file():
            raise FileNotFoundError(f"Required build file missing: {src_file}")
        shutil.copy2(src_file, safe_out_dir / rel_name)

    card_src = repo_root / SPACE_CARD_REL_PATH
    if not card_src.is_file():
        raise FileNotFoundError(f"Required Space README missing: {card_src}")
    shutil.copy2(card_src, safe_out_dir / "README.md")

    entrypoint_src = repo_root / ENTRYPOINT_REL_PATH
    if not entrypoint_src.is_file():
        raise FileNotFoundError(f"Required container entrypoint missing: {entrypoint_src}")
    entrypoint_dst = safe_out_dir / ENTRYPOINT_REL_PATH
    entrypoint_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(entrypoint_src, entrypoint_dst)
    entrypoint_dst.chmod(entrypoint_dst.stat().st_mode | 0o111)

    shutil.copytree(
        repo_root / "src",
        safe_out_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    if release_sha.strip():
        _inject_dockerfile_release(safe_out_dir / "Dockerfile", release_sha)
    _assert_staged_bundle_clean(safe_out_dir)
    return safe_out_dir


def _split_space_id(space_id: str) -> tuple[str, str]:
    """Validate and split a Hugging Face Space identifier into (owner, space)."""
    cleaned = space_id.strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or not all(parts) or not all(_SPACE_ID_PART_RE.match(p) for p in parts):
        raise ValueError(f"Invalid Hugging Face Space ID {space_id!r}; expected 'owner/space'.")
    return parts[0], parts[1]


def _normalize_slug(segment: str, label: str) -> str:
    """Normalize owner or space name for canonical .hf.space subdomain."""
    slug = segment.lower().replace("_", "-").replace(".", "-")
    if not _SLUG_RE.match(slug):
        raise ValueError(f"Invalid {label} slug {segment!r} for .hf.space hostname.")
    return slug


def _validate_https_space_candidate(candidate: str) -> str:
    """Validate candidate Space URL uses HTTPS without credentials or whitespace."""
    parsed = urlparse(candidate)
    valid = (
        parsed.scheme == "https"
        and bool(parsed.netloc)
        and "@" not in parsed.netloc
        and not any(ch.isspace() for ch in candidate)
    )
    if not valid:
        raise ValueError(f"Resolved Space URL must be a valid HTTPS URL: {candidate!r}")
    return f"https://{parsed.netloc}"


def normalize_space_url(space_id: str, host: str | None = None) -> str:
    """Build and validate a canonical HTTPS Space URL from host metadata or space_id."""
    owner, space = _split_space_id(space_id)
    cleaned_host = (host or "").strip()
    if cleaned_host:
        candidate = cleaned_host if "://" in cleaned_host else f"https://{cleaned_host}"
    else:
        owner_slug = _normalize_slug(owner, "owner")
        space_slug = _normalize_slug(space, "space")
        candidate = f"https://{owner_slug}-{space_slug}.hf.space"
    return _validate_https_space_candidate(candidate)


def _read_deploy_secrets() -> tuple[str, str]:
    """Read and validate HF_TOKEN and ZKML_SECRET_KEY without exposing secret values."""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable is required for Space deployment.")
    zkml_secret_key = os.environ.get("ZKML_SECRET_KEY", "").strip()
    if len(zkml_secret_key) < 32:
        raise ValueError("ZKML_SECRET_KEY environment variable must be at least 32 characters.")
    return hf_token, zkml_secret_key


def _configure_space(api: Any, space_id: str, zkml_secret_key: str) -> None:
    """Ensure Docker Space exists and configure production secret and variables."""
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(repo_id=space_id, key="ZKML_SECRET_KEY", value=zkml_secret_key)
    for key, value in SPACE_VARIABLES.items():
        api.add_space_variable(repo_id=space_id, key=key, value=value)


def _head_converged(info: Any, expected_clean: str) -> bool:
    """Return True if expected_clean is empty or info.sha is omitted/converged."""
    if not expected_clean:
        return True
    repo_sha = str(getattr(info, "sha", "") or "").strip().lower()
    return (not repo_sha) or (repo_sha == expected_clean)


def _poll_space_info(
    api: Any,
    space_id: str,
    expected_clean: str,
    deadline_sec: float,
    poll_interval_sec: float,
) -> Any:
    """Retry space_info until HEAD converges or expected_clean is empty/omitted."""
    deadline = time.monotonic() + deadline_sec
    last_sha = ""
    while True:
        try:
            info = api.space_info(space_id)
            if _head_converged(info, expected_clean):
                return info
            last_sha = str(getattr(info, "sha", "") or "").strip().lower()
        except (http.client.HTTPException, TimeoutError, OSError):
            if time.monotonic() >= deadline:
                raise
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Space repository HEAD {last_sha!r} != uploaded commit {expected_clean!r}."
            )
        time.sleep(poll_interval_sec)


def _extract_space_host(info: Any) -> str | None:
    """Extract canonical host or domain string from Space info metadata."""
    host = getattr(info, "host", None)
    if host:
        return str(host)
    runtime = getattr(info, "runtime", None)
    domain = getattr(runtime, "domain", None) if runtime is not None else None
    return str(domain) if domain else None


def _resolve_live_space_url(
    api: Any,
    space_id: str,
    *,
    expected_revision: str = "",
    deadline_sec: float = 30.0,
    poll_interval_sec: float = 2.0,
) -> str:
    """Poll Space info until HEAD converges (or sha is omitted) and return HTTPS URL."""
    info = _poll_space_info(
        api,
        space_id,
        expected_revision.strip().lower(),
        deadline_sec,
        poll_interval_sec,
    )
    return normalize_space_url(space_id, host=_extract_space_host(info))


def _https_get(url: str, *, timeout: float = 10.0) -> tuple[int, bytes]:
    """Perform validated HTTPS GET request."""
    parsed = urlparse(url)
    host = parsed.hostname
    if parsed.scheme != "https" or not parsed.netloc or not host:
        raise ValueError(f"Refusing non-HTTPS URL request: {url!r}")
    port = parsed.port or 443
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"User-Agent": "zkml-emotion-deploy/1.0"})
        response = conn.getresponse()
        return int(response.status), bytes(response.read())
    finally:
        conn.close()


def _probe_health_once(health_url: str, *, expected_release: str) -> bool:
    """Return True if /health responds HTTP 200 ready and matches expected_release."""
    expected_prefix = expected_release.strip().lower()[:12]
    if not expected_prefix:
        return False
    try:
        status, body = _https_get(health_url, timeout=10.0)
    except (http.client.HTTPException, TimeoutError, OSError):
        return False
    if status != 200:
        return False
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or payload.get("status") != "ready":
        return False
    actual_rel = str(payload.get("release", "") or "").strip().lower()
    return actual_rel == expected_prefix


def _is_space_running(api: Any, space_id: str) -> bool:
    """Return True when Space runtime reaches RUNNING, raising immediately on error stages."""
    runtime = api.get_space_runtime(space_id)
    stage = str(getattr(runtime, "stage", "UNKNOWN"))
    if stage in ERROR_STAGES:
        raise RuntimeError(f"Space {space_id} entered failure stage {stage}.")
    return stage == "RUNNING"


def _wait_for_health_ready(
    space_url: str,
    *,
    expected_release: str,
    api: Any,
    space_id: str,
    deadline_sec: float = 600.0,
    poll_interval_sec: float = 5.0,
) -> None:
    """Poll Space runtime stage and /health release tag until new revision is ready."""
    if not expected_release.strip():
        raise ValueError("expected_release is required to verify live Space readiness.")
    health_url = f"{space_url}/health"
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            running = _is_space_running(api, space_id)
        except (http.client.HTTPException, TimeoutError, OSError):
            running = False
        if running and _probe_health_once(
            health_url, expected_release=expected_release
        ):
            return
        time.sleep(poll_interval_sec)
    raise TimeoutError(f"Timed out waiting for {health_url} to return HTTP 200 ready.")


def _verify_root_ok(space_url: str) -> None:
    """Verify Space root UI endpoint returns HTTP 200."""
    status, _ = _https_get(f"{space_url}/", timeout=15.0)
    if status != 200:
        raise RuntimeError(f"Expected HTTP 200 from {space_url}/, got {status}.")


def _write_github_output(output_path: Path, space_url: str) -> None:
    """Append space_url output variable for GitHub Actions."""
    resolved = output_path.resolve()
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"github-output path points to a directory: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as handle:
        handle.write(f"space_url={space_url}\n")


def _create_hf_api(token: str) -> Any:
    """Instantiate Hub API client dynamically without importing at module load."""
    hub_module = importlib.import_module("huggingface_hub")
    return hub_module.HfApi(token=token)


def _upload_staged_space(
    api: Any,
    repo_root: Path,
    space_id: str,
    deploy_release: str,
) -> str:
    """Stage clean Space bundle, upload to Hub, and require non-empty commit OID."""
    with tempfile.TemporaryDirectory(prefix="zkml_hf_stage_") as tmp_str:
        stage_dir = stage_space_bundle(
            repo_root, Path(tmp_str) / "bundle", release_sha=deploy_release
        )
        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy zkml-emotion Docker Space",
            delete_patterns=["*"],
        )
    uploaded_revision = str(getattr(commit_info, "oid", "") or "").strip()
    if not uploaded_revision:
        raise RuntimeError("upload_folder did not return a commit revision id.")
    return uploaded_revision


def deploy_space(
    repo_root: Path,
    space_id: str,
    *,
    github_output: Path | None = None,
    runtime_deadline_sec: float = 600.0,
    health_deadline_sec: float = 120.0,
    poll_interval_sec: float = 5.0,
    api_factory: Callable[..., Any] | None = None,
) -> str:
    """Stage bundle, configure secrets/vars, upload to HF Space, and verify readiness."""
    _split_space_id(space_id)
    hf_token, zkml_secret_key = _read_deploy_secrets()
    api = (api_factory or _create_hf_api)(token=hf_token)
    _configure_space(api, space_id, zkml_secret_key)

    git_sha = os.environ.get("GITHUB_SHA", "").strip().lower()
    deploy_release = (
        f"{git_sha[:7]}-{secrets.token_hex(2)}"
        if len(git_sha) >= 7
        else secrets.token_hex(6)
    )
    uploaded_revision = _upload_staged_space(api, repo_root, space_id, deploy_release)

    space_url = _resolve_live_space_url(
        api,
        space_id,
        expected_revision=uploaded_revision,
        deadline_sec=min(runtime_deadline_sec, 30.0),
        poll_interval_sec=poll_interval_sec,
    )
    _wait_for_health_ready(
        space_url,
        expected_release=deploy_release,
        api=api,
        space_id=space_id,
        deadline_sec=max(runtime_deadline_sec, health_deadline_sec),
        poll_interval_sec=poll_interval_sec,
    )
    _verify_root_ok(space_url)

    if github_output is not None:
        _write_github_output(github_output, space_url)
    return space_url


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI subcommands for Hugging Face Docker Space staging and deployment."""
    parser = argparse.ArgumentParser(description="Stage and deploy zkml-emotion HF Space.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    stage_parser = subparsers.add_parser("stage", help="Stage clean Space build context.")
    stage_parser.add_argument("--out-dir", type=Path, required=True)

    deploy_parser = subparsers.add_parser("deploy", help="Deploy Space and wait for /health.")
    deploy_parser.add_argument("--space-id", required=True)
    deploy_parser.add_argument("--github-output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Hugging Face Space staging and deployment."""
    args = _parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        if args.command == "stage":
            staged = stage_space_bundle(repo_root, args.out_dir)
            print(f"[hf_space] Staged Space bundle at {staged}")
            return 0
        space_url = deploy_space(
            repo_root,
            args.space_id,
            github_output=args.github_output,
        )
    except (AssertionError, FileNotFoundError, TimeoutError, RuntimeError, ValueError) as exc:
        print(f"[hf_space] ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[hf_space] Space ready at {space_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
