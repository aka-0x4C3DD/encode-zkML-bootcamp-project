"""Pure helpers, URL/browser discovery, parity checks, and HTTP probes."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_STREAMLIT_URL = "http://127.0.0.1:8501"
DEFAULT_TEXT_INPUT = (
    "I am genuinely excited and happy about privacy-preserving machine learning!"
)
DEFAULT_BLUESKY_QUERY = "zero knowledge proofs"
WAKE_BUTTON_TEXT = "Yes, get this app back up!"
DESKTOP_VIEWPORT = (1440, 900)
MOBILE_VIEWPORT = (390, 844)
EMOTION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_BROWSER_CANDIDATES = ("helium-browser", "chromium", "chromium-browser", "google-chrome")
BLUESKY_DATA_SOURCE_MARKERS: tuple[str, ...] = (
    "bluesky search",
    "bluesky public feed fallback",
)
BLUESKY_ALERT_MARKERS: tuple[str, ...] = (
    "bluesky is currently unavailable",
    "no matching bluesky posts",
    "server is busy",
)
MODE_BADGE_MARKERS: tuple[str, ...] = (
    "plaintext baseline",
    "tenseal ckks",
    "ezkl",
    "plaintext",
    "fhe",
    "zkp",
)
_CLOUD_WRAPPER_CONSOLE_NOISE: tuple[str, ...] = (
    "failed to load resource: net::err_blocked_by_client",
    "failed to load resource: the server responded with a status of 403",
    "failed to load resource: the server responded with a status of 404",
)


@dataclass(frozen=True, slots=True)
class ViewportReport:
    """Verification summary captured from one signed-out browser viewport."""

    name: str
    width: int
    height: int
    woke_from_sleep: bool
    horizontal_overflow_px: int
    console_errors: tuple[str, ...]
    page_errors: tuple[str, ...]
    parsed_scores: dict[str, float]


def parse_bool(raw_value: str) -> bool:
    """Parse boolean CLI flag values such as true/false/1/0."""
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {raw_value!r}")


def _is_invalid_url_parts(cleaned: str, parsed: Any, host: str) -> bool:
    """Return True when URL syntax includes empty host, whitespace, or embedded credentials."""
    return not cleaned or any(ch.isspace() for ch in cleaned) or "@" in parsed.netloc or not host


def _is_allowed_scheme(scheme: str, host: str, allow_local_http: bool) -> bool:
    """Return True for HTTPS URLs or loopback HTTP URLs when explicitly allowed."""
    if scheme == "https":
        return True
    return scheme == "http" and allow_local_http and host in _LOOPBACK_HOSTS


def validate_target_url(raw_url: str, *, allow_local_http: bool = True) -> str:
    """Validate an HTTPS deployment URL or local loopback HTTP URL."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if _is_invalid_url_parts(cleaned, parsed, host):
        raise ValueError(f"Invalid target URL: {raw_url!r}")
    if host == "leapcell.app" or host.endswith(".leapcell.app"):
        raise ValueError(f"Target URL must not reference retired .leapcell.app host: {raw_url!r}")
    if _is_allowed_scheme(parsed.scheme, host, allow_local_http):
        return cleaned
    raise ValueError(
        f"Target URL must use HTTPS (or loopback HTTP when enabled), got: {raw_url!r}"
    )


def _validate_executable_path(candidate: str) -> str:
    """Verify an explicitly configured browser binary exists and is executable."""
    resolved = Path(candidate)
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise FileNotFoundError(f"Chromium executable not found or not executable: {candidate}")
    return str(resolved)


def discover_chromium_executable(explicit_path: str = "") -> str | None:
    """Resolve Chromium executable path using explicit, env, system, or Playwright default."""
    candidate = explicit_path.strip() or os.environ.get(
        "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", ""
    ).strip()
    if candidate:
        return _validate_executable_path(candidate)

    helium_path = Path("/usr/bin/helium-browser")
    if helium_path.is_file() and os.access(helium_path, os.X_OK):
        return str(helium_path)

    for binary in _BROWSER_CANDIDATES:
        found = shutil.which(binary)
        if found:
            return found
    return None


def is_wake_button_text(text: str) -> bool:
    """Return True when text matches Streamlit Community Cloud's sleep wake CTA."""
    return WAKE_BUTTON_TEXT.lower() in text.strip().lower()


def _scale_score_probabilities(ordered: dict[str, float]) -> dict[str, float]:
    """Scale 0..100 percentage scores down to 0..1 probabilities when needed."""
    values = list(ordered.values())
    if max(values) <= 1.0 and sum(values) <= 1.5:
        return ordered
    return {label: val / 100.0 for label, val in ordered.items()}


def normalize_emotion_scores(raw_scores: Mapping[str, float]) -> dict[str, float]:
    """Normalize a 7-emotion mapping into canonical 0..1 probabilities."""
    lowered = {k.strip().lower(): float(v) for k, v in raw_scores.items()}
    missing = [label for label in EMOTION_LABELS if label not in lowered]
    if missing:
        raise ValueError(f"Missing emotion labels in score mapping: {missing}")
    ordered = {label: lowered[label] for label in EMOTION_LABELS}
    return _scale_score_probabilities(ordered)


def check_emotion_scores_parity(
    observed: Mapping[str, float],
    expected: Mapping[str, float],
    *,
    tolerance: float = 0.015,
) -> list[str]:
    """Return mismatch descriptions if observed scores diverge from expected beyond tolerance."""
    norm_obs = normalize_emotion_scores(observed)
    norm_exp = normalize_emotion_scores(expected)
    mismatches: list[str] = []
    for label in EMOTION_LABELS:
        if abs(norm_obs[label] - norm_exp[label]) > tolerance:
            mismatches.append(
                f"{label}: observed={norm_obs[label]:.4f}, expected={norm_exp[label]:.4f}"
            )
    return mismatches


def _extract_score_from_cells(cells: Sequence[str]) -> float | None:
    """Extract the first numeric score from table cells following an emotion label."""
    for cell in cells:
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", cell.strip())
        if match:
            return float(match.group(1))
    return None


def parse_emotion_scores_from_table_rows(rows: Sequence[Sequence[str]]) -> dict[str, float]:
    """Extract 7-emotion scores from HTML table cell rows."""
    parsed: dict[str, float] = {}
    label_set = frozenset(EMOTION_LABELS)
    for row in rows:
        for idx, cell in enumerate(row):
            label = cell.strip().lower()
            if label in label_set and label not in parsed:
                score = _extract_score_from_cells(row[idx + 1 :])
                if score is not None:
                    parsed[label] = score
                break
    return parsed


def parse_emotion_scores_from_text(page_text: str) -> dict[str, float]:
    """Extract 7-emotion scores from rendered page text when displayed as percentages or floats."""
    parsed: dict[str, float] = {}
    for label in EMOTION_LABELS:
        pattern = re.compile(rf"\b{label}\b[^\n\r0-9]{{0,24}}([0-9]+(?:\.[0-9]+)?)\s*%?", re.I)
        match = pattern.search(page_text)
        if match:
            parsed[label] = float(match.group(1))
    return parsed


def extract_data_source_line(body_text: str) -> str:
    """Return the lowercased Data Source disclosure line if present in body text."""
    for raw_line in body_text.splitlines():
        cleaned = raw_line.strip().lower()
        if cleaned.startswith("data source:"):
            return cleaned
    return ""


def _has_new_bluesky_source(source_line: str, prior_data_source: str) -> bool:
    """Return True if Data Source changed to a Bluesky search or fallback label."""
    if not source_line or source_line == prior_data_source:
        return False
    return any(marker in source_line for marker in BLUESKY_DATA_SOURCE_MARKERS)


def _has_new_bluesky_alert(alert_texts: Sequence[str], prior_alerts: Sequence[str]) -> bool:
    """Return True if a new Bluesky unavailability or empty-result alert appeared."""
    prior_set = {item.strip().lower() for item in prior_alerts}
    for alert in alert_texts:
        norm = alert.strip().lower()
        if norm not in prior_set and any(marker in norm for marker in BLUESKY_ALERT_MARKERS):
            return True
    return False


def match_bluesky_outcome(
    body_text: str,
    alert_texts: Sequence[str],
    *,
    prior_alerts: Sequence[str] = (),
    prior_data_source: str = "",
) -> str | None:
    """Return 'data_source' or 'alert' when a fresh Bluesky outcome renders."""
    if _has_new_bluesky_source(extract_data_source_line(body_text), prior_data_source):
        return "data_source"
    if _has_new_bluesky_alert(alert_texts, prior_alerts):
        return "alert"
    return None


def is_ignorable_cloud_console_error(msg_text: str, target_url: str) -> bool:
    """Ignore known Streamlit Cloud wrapper noise on *.streamlit.app hosts only."""
    host = (urlparse(target_url).hostname or "").lower()
    if not host.endswith(".streamlit.app"):
        return False
    lowered = msg_text.strip().lower()
    return any(noise in lowered for noise in _CLOUD_WRAPPER_CONSOLE_NOISE)


def find_free_loopback_port() -> int:
    """Bind an ephemeral loopback socket briefly to reserve a free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _open_http_connection(parsed: Any, timeout_sec: float) -> http.client.HTTPConnection:
    """Open an HTTP or HTTPS client connection for a validated parsed URL."""
    host = parsed.hostname or ""
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, port=parsed.port or 443, timeout=timeout_sec)
    return http.client.HTTPConnection(host, port=parsed.port or 80, timeout=timeout_sec)


def http_probe(url: str, *, timeout_sec: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    """Perform a validated HTTP(S) GET probe without shell calls or external URL openers."""
    parsed = urlparse(validate_target_url(url, allow_local_http=True))
    path = f"{parsed.path or '/'}?{parsed.query}" if parsed.query else (parsed.path or "/")
    conn = _open_http_connection(parsed, timeout_sec)
    try:
        conn.request("GET", path, headers={"Accept": "application/json,text/html,text/plain"})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def wait_for_http_ok(url: str, *, deadline_sec: float) -> None:
    """Poll a local or remote endpoint until HTTP 200 is returned or timeout expires."""
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            status, _, _ = http_probe(url, timeout_sec=3.0)
            if status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for HTTP 200 at {url}")


def _assert_flask_endpoints(base_url: str) -> None:
    """Assert Flask /health returns ready JSON and / returns 200 with hardening headers."""
    h_status, _, h_body = http_probe(f"{base_url}/health", timeout_sec=5.0)
    payload = json.loads(h_body.decode("utf-8"))
    if h_status != 200 or payload.get("status") != "ready":
        raise RuntimeError(f"Flask /health check failed: status={h_status} body={payload}")
    r_status, r_headers, _ = http_probe(f"{base_url}/", timeout_sec=5.0)
    if r_status != 200:
        raise RuntimeError(f"Flask GET / returned HTTP {r_status}")
    if "content-security-policy" not in r_headers:
        raise RuntimeError("Flask GET / missing Content-Security-Policy header.")
    if r_headers.get("x-content-type-options", "").lower() != "nosniff":
        raise RuntimeError("Flask GET / missing X-Content-Type-Options: nosniff.")


def assert_actual_processing_mode(page_text: str) -> None:
    """Assert the results section renders 'Actual Processing Mode:' with a known mode badge."""
    lowered = page_text.lower()
    marker = "actual processing mode:"
    if marker not in lowered:
        raise AssertionError("Missing 'Actual Processing Mode:' disclosure in rendered results.")
    tail_lines = lowered.split(marker, 1)[1].splitlines()
    mode_line = tail_lines[0] if tail_lines else ""
    if not any(badge in mode_line for badge in MODE_BADGE_MARKERS):
        raise AssertionError(
            f"Unrecognized mode badge in 'Actual Processing Mode:' line: {mode_line!r}"
        )


def locate_bluesky_query_input(surface: Any) -> Any:
    """Locate the Bluesky topic input by accessible label, falling back to text input."""
    labeled = surface.get_by_label("Topic or question")
    if labeled.count() > 0:
        return labeled.first
    return surface.locator('input[type="text"]').first


def verify_local_python_parity(text_input: str, parsed_scores: Mapping[str, float]) -> None:
    """Assert numerical parity between browser output and AnalysisService.analyze_texts."""
    if len(parsed_scores) != len(EMOTION_LABELS):
        raise AssertionError(
            f"Expected 7 parsed emotion scores for parity check, got: {sorted(parsed_scores)}"
        )
    from zkml_emotion.config import Settings
    from zkml_emotion.services.pipeline import AnalysisService

    service = AnalysisService(settings=Settings(env="development", privacy_backend="plaintext"))
    expected = service.analyze_texts([text_input], backend_mode="plaintext")
    mismatches = check_emotion_scores_parity(parsed_scores, expected.emotion_scores)
    if mismatches:
        raise AssertionError(f"Browser vs Python parity mismatch: {mismatches}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for Streamlit live browser verification."""
    parser = argparse.ArgumentParser(
        description="Verify live or local Streamlit showcase across desktop and mobile views."
    )
    parser.add_argument("--url", default=DEFAULT_STREAMLIT_URL)
    parser.add_argument("--start-local", action="store_true")
    parser.add_argument("--check-flask", action="store_true")
    parser.add_argument("--headed", nargs="?", const=True, default=False, type=parse_bool)
    parser.add_argument("--executable-path", default="")
    parser.add_argument("--text-input", default=DEFAULT_TEXT_INPUT)
    parser.add_argument("--bluesky-query", default=DEFAULT_BLUESKY_QUERY)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    return parser.parse_args(argv)


def verify_local_flask_health(timeout_sec: float = 20.0) -> None:
    """Start a transient local Flask server and verify /health and / security headers."""
    from werkzeug.serving import make_server

    from zkml_emotion.config import Settings
    from zkml_emotion.services.pipeline import AnalysisService
    from zkml_emotion.web import create_app

    settings = Settings(env="development", privacy_backend="plaintext", rate_limit_enabled=False)
    service = AnalysisService(settings=settings)
    service.prepare_backend("plaintext")
    port = find_free_loopback_port()
    server = make_server("127.0.0.1", port, create_app(settings=settings, service=service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        wait_for_http_ok(f"{base_url}/health", deadline_sec=timeout_sec)
        _assert_flask_endpoints(base_url)
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
