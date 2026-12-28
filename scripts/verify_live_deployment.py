#!/usr/bin/env python3
"""Verify a live HTTPS deployment (/health + /) and record environment outputs cleanly."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse


def validate_https_endpoint(raw_url: str, label: str = "app-url") -> str:
    """Validate an HTTPS URL with a hostname and no embedded credentials or whitespace."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or "@" in parsed.netloc
        or any(ch.isspace() for ch in cleaned)
    ):
        shown = "<redacted>" if label == "hook-url" else repr(raw_url)
        raise ValueError(f"{label} must be an HTTPS URL without credentials: {shown}")
    return cleaned


def _https_request(
    method: str,
    url: str,
    *,
    timeout_sec: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    """Perform a validated HTTPS request without leaking hook secrets."""
    parsed = urlparse(url)
    host_port = parsed.netloc
    host, _, raw_port = host_port.partition(":")
    port = int(raw_port) if raw_port else 443
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn = http.client.HTTPSConnection(host, port=port, timeout=timeout_sec)
    try:
        conn.request(method, path, headers={"Accept": "application/json,text/html"})
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _trigger_deploy_hook(hook_url: str) -> None:
    """Trigger an HTTPS deploy webhook without logging the webhook URL."""
    validated = validate_https_endpoint(hook_url, "hook-url")
    status, _, _ = _https_request("POST", validated, timeout_sec=20.0)
    if status < 200 or status >= 300:
        raise RuntimeError(f"Deploy webhook returned HTTP {status}.")


MIN_RELEASE_SHA_PREFIX = 12


def _release_matches(actual: object, expected_sha: str) -> bool:
    """Match exact release tags (>=6 chars) or 12+ char /health SHA prefixes of expected_sha."""
    if not isinstance(actual, str):
        return False
    norm_actual = actual.strip().lower()
    norm_expected = expected_sha.strip().lower()
    if not norm_actual or len(norm_expected) < 6 or len(norm_actual) < 6:
        return False
    if norm_actual == norm_expected:
        return True
    return (
        len(norm_actual) >= MIN_RELEASE_SHA_PREFIX
        and len(norm_expected) >= len(norm_actual)
        and norm_expected.startswith(norm_actual)
    )


def _payload_matches_health(data: object, expected_sha: str) -> bool:
    """Validate /health JSON payload readiness and expected release SHA when supplied."""
    if not isinstance(data, dict) or data.get("status") != "ready":
        return False
    if not data.get("backend_prepared"):
        return False
    clean_expected = expected_sha.strip()
    return _release_matches(data.get("release"), clean_expected) if clean_expected else True


def _check_health_ready(app_url: str, *, expected_sha: str = "") -> bool:
    """Return True if GET /health is ready JSON and strictly matches expected_sha when set."""
    status, _, raw = _https_request("GET", f"{app_url}/health", timeout_sec=15.0)
    if status != 200:
        return False
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return False
    return _payload_matches_health(data, expected_sha)


def _verify_home_headers(app_url: str) -> None:
    """Assert GET / returns HTTP 200 with CSP and nosniff hardening headers."""
    status, headers, _ = _https_request("GET", f"{app_url}/", timeout_sec=20.0)
    if status != 200:
        raise RuntimeError(f"Live GET / returned HTTP {status} instead of 200.")
    if "content-security-policy" not in headers:
        raise RuntimeError("Live GET / response missing Content-Security-Policy header.")
    if headers.get("x-content-type-options", "").lower() != "nosniff":
        raise RuntimeError("Live GET / response missing X-Content-Type-Options: nosniff.")


def _collect_allowed_output_roots() -> tuple[list[Path], list[Path]]:
    """Return raw and resolved allowed CI/temp root directories for GITHUB_OUTPUT."""
    raw_allowed = [Path(tempfile.gettempdir()), Path.cwd()]
    for env_key, use_parent in (("RUNNER_TEMP", False), ("GITHUB_WORKSPACE", True)):
        raw_val = os.environ.get(env_key, "").strip()
        if raw_val:
            entry = Path(raw_val)
            raw_allowed.append(entry.parent if use_parent else entry)
    return raw_allowed, [root.resolve() for root in raw_allowed]


def _reject_symlinked_ancestors(
    full_input: Path,
    raw_allowed: list[Path],
    allowed_roots: list[Path],
) -> None:
    """Reject any symlink component below allowed CI/temp roots prior to resolution."""
    curr = full_input
    while curr not in raw_allowed and curr not in allowed_roots and curr.parent != curr:
        if curr.is_symlink():
            raise ValueError("Refusing symlinked github-output path.")
        if curr.resolve() in allowed_roots:
            break
        curr = curr.parent


def _resolve_safe_output_path(raw_path: str) -> Path:
    """Resolve CI output path cleanly, rejecting traversal and symlinks before dereferencing."""
    raw_input = Path(raw_path)
    if ".." in raw_input.parts:
        raise ValueError("Refusing parent traversal in github-output path.")
    raw_allowed, allowed_roots = _collect_allowed_output_roots()
    full_input = raw_input if raw_input.is_absolute() else Path.cwd() / raw_input
    _reject_symlinked_ancestors(full_input, raw_allowed, allowed_roots)
    candidate = full_input.resolve()
    if not any(candidate == root or candidate.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Unsafe github-output path outside allowed CI/temp roots: {candidate}")
    return candidate


def _write_app_url_output(raw_output_path: str, app_url: str) -> None:
    """Write validated app_url output line into GITHUB_OUTPUT with O_NOFOLLOW."""
    safe_path = _resolve_safe_output_path(raw_output_path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(safe_path, flags, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(f"app_url={app_url}\n")


def verify_live_deployment(
    raw_app_url: str,
    *,
    raw_hook_url: str = "",
    expected_sha: str = "",
    deadline_sec: float = 120.0,
    poll_interval_sec: float = 5.0,
) -> str:
    """Optionally trigger webhook, wait for ready revision, check /, and write GITHUB_OUTPUT."""
    app_url = validate_https_endpoint(raw_app_url, "app-url")
    using_hook = bool(raw_hook_url.strip())
    if using_hook:
        if not expected_sha.strip():
            raise ValueError("--expected-sha is required when triggering an async deploy webhook.")
        _trigger_deploy_hook(raw_hook_url)

    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            if _check_health_ready(app_url, expected_sha=expected_sha):
                _verify_home_headers(app_url)
                gh_output = os.environ.get("GITHUB_OUTPUT", "").strip()
                if gh_output:
                    _write_app_url_output(gh_output, app_url)
                return app_url
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(poll_interval_sec)

    raise TimeoutError(f"Timed out waiting for ready /health response from {app_url}.")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for verifying live deployment readiness."""
    parser = argparse.ArgumentParser(description="Verify live deployment health and headers.")
    parser.add_argument("--app-url", default=os.environ.get("LIVE_APP_URL", ""))
    parser.add_argument("--hook-url", default=os.environ.get("LEAPCELL_DEPLOY_HOOK_URL", ""))
    parser.add_argument("--expected-sha", default=os.environ.get("EXPECTED_RELEASE_SHA", ""))
    parser.add_argument("--deadline-sec", type=float, default=120.0)
    parser.add_argument("--poll-interval-sec", type=float, default=5.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for live HTTPS deployment verification."""
    args = _parse_args(argv)
    try:
        verified_url = verify_live_deployment(
            args.app_url,
            raw_hook_url=args.hook_url,
            expected_sha=args.expected_sha,
            deadline_sec=args.deadline_sec,
            poll_interval_sec=args.poll_interval_sec,
        )
    except (RuntimeError, TimeoutError, ValueError) as exc:
        print(f"[verify_live_deployment] ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[verify_live_deployment] Verified ready HTTPS deployment: {verified_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
