#!/usr/bin/env python3
"""Verify a live HTTPS deployment (/health + /) and record environment outputs cleanly."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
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
        raise ValueError(f"{label} must be an HTTPS URL without credentials: {raw_url!r}")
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


def _check_health_ready(app_url: str) -> bool:
    """Return True if GET /health responds HTTP 200 with ready JSON status."""
    status, _, raw = _https_request("GET", f"{app_url}/health", timeout_sec=15.0)
    if status != 200:
        return False
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return False
    return data.get("status") == "ready" and bool(data.get("backend_prepared"))


def _verify_home_headers(app_url: str) -> None:
    """Assert GET / returns HTTP 200 with CSP and nosniff hardening headers."""
    status, headers, _ = _https_request("GET", f"{app_url}/", timeout_sec=20.0)
    if status != 200:
        raise RuntimeError(f"Live GET / returned HTTP {status} instead of 200.")
    if "content-security-policy" not in headers:
        raise RuntimeError("Live GET / response missing Content-Security-Policy header.")
    if headers.get("x-content-type-options", "").lower() != "nosniff":
        raise RuntimeError("Live GET / response missing X-Content-Type-Options: nosniff.")


def verify_live_deployment(
    raw_app_url: str,
    *,
    raw_hook_url: str = "",
    github_output: Path | None = None,
    deadline_sec: float = 120.0,
    poll_interval_sec: float = 5.0,
) -> str:
    """Optionally trigger webhook, wait for /health ready, verify GET /, and write output."""
    app_url = validate_https_endpoint(raw_app_url, "app-url")
    if raw_hook_url.strip():
        _trigger_deploy_hook(raw_hook_url)

    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            if _check_health_ready(app_url):
                _verify_home_headers(app_url)
                if github_output is not None:
                    github_output.parent.mkdir(parents=True, exist_ok=True)
                    with github_output.open("a", encoding="utf-8") as fh:
                        fh.write(f"app_url={app_url}\n")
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
    parser.add_argument("--github-output", type=Path, default=None)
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
            github_output=args.github_output,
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
