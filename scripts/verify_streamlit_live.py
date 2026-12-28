#!/usr/bin/env python3
"""Real-browser Playwright verification for the live or local Streamlit showcase."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import socket
import subprocess  # nosec B404 - invokes static sys.executable streamlit CLI with shell=False
import sys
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
_BLUESKY_OUTCOME_MARKERS = (
    "bluesky search",
    "public feed fallback",
    "public_feed_fallback",
    "bluesky_search",
    "public.api.bsky.app",
    "whats-hot",
    "unavailable",
    "no matching",
    "0 matching",
    "could not",
    "blocked",
    "rate limit",
    "403",
    "error",
)
_MODE_BADGE_MARKERS = (
    "plaintext baseline",
    "tenseal ckks",
    "ezkl",
    "plaintext",
    "fhe",
    "zkp",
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


def _parse_bool(raw_value: str) -> bool:
    """Parse boolean CLI flag values such as true/false/1/0."""
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {raw_value!r}")


def validate_target_url(raw_url: str, *, allow_local_http: bool = True) -> str:
    """Validate an HTTPS deployment URL or local loopback HTTP URL."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if not cleaned or any(ch.isspace() for ch in cleaned) or "@" in parsed.netloc or not host:
        raise ValueError(f"Invalid target URL: {raw_url!r}")
    if host == "leapcell.app" or host.endswith(".leapcell.app"):
        raise ValueError(f"Target URL must not reference retired .leapcell.app host: {raw_url!r}")
    if parsed.scheme == "https":
        return cleaned
    if parsed.scheme == "http" and allow_local_http and host in _LOOPBACK_HOSTS:
        return cleaned
    raise ValueError(
        f"Target URL must use HTTPS (or loopback HTTP when enabled), got: {raw_url!r}"
    )


def discover_chromium_executable(explicit_path: str = "") -> str | None:
    """Resolve Chromium executable path using explicit, env, system, or Playwright default."""
    candidate = explicit_path.strip() or os.environ.get(
        "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", ""
    ).strip()
    if candidate:
        resolved = Path(candidate)
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise FileNotFoundError(f"Chromium executable not found or not executable: {candidate}")
        return str(resolved)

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


def normalize_emotion_scores(raw_scores: Mapping[str, float]) -> dict[str, float]:
    """Normalize a 7-emotion mapping into canonical 0..1 probabilities."""
    lowered = {k.strip().lower(): float(v) for k, v in raw_scores.items()}
    missing = [label for label in EMOTION_LABELS if label not in lowered]
    if missing:
        raise ValueError(f"Missing emotion labels in score mapping: {missing}")
    ordered = {label: lowered[label] for label in EMOTION_LABELS}
    total = sum(ordered.values())
    if max(ordered.values()) > 1.0 or total > 1.5:
        return {label: val / 100.0 for label, val in ordered.items()}
    return ordered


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
        diff = abs(norm_obs[label] - norm_exp[label])
        if diff > tolerance:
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


def _find_free_loopback_port() -> int:
    """Bind an ephemeral loopback socket briefly to reserve a free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_probe(url: str, *, timeout_sec: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    """Perform a validated HTTP(S) GET probe without shell calls or external URL openers."""
    validated = validate_target_url(url, allow_local_http=True)
    parsed = urlparse(validated)
    host = parsed.hostname or ""
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port=parsed.port or 443, timeout=timeout_sec
        )
    else:
        conn = http.client.HTTPConnection(host, port=parsed.port or 80, timeout=timeout_sec)
    try:
        conn.request("GET", path, headers={"Accept": "application/json,text/html,text/plain"})
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _wait_for_http_ok(url: str, *, deadline_sec: float) -> None:
    """Poll a local or remote endpoint until HTTP 200 is returned or timeout expires."""
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            status, _, _ = _http_probe(url, timeout_sec=3.0)
            if status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for HTTP 200 at {url}")


def verify_local_flask_health(timeout_sec: float = 20.0) -> None:
    """Start a transient local Flask server and verify /health and / security headers."""
    from werkzeug.serving import make_server

    from zkml_emotion.config import Settings
    from zkml_emotion.services.pipeline import AnalysisService
    from zkml_emotion.web import create_app

    settings = Settings(env="development", privacy_backend="plaintext", rate_limit_enabled=False)
    service = AnalysisService(settings=settings)
    service.prepare_backend("plaintext")
    app = create_app(settings=settings, service=service)

    port = _find_free_loopback_port()
    server = make_server("127.0.0.1", port, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        _wait_for_http_ok(f"{base_url}/health", deadline_sec=timeout_sec)
        h_status, _, h_body = _http_probe(f"{base_url}/health", timeout_sec=5.0)
        payload = json.loads(h_body.decode("utf-8"))
        if h_status != 200 or payload.get("status") != "ready":
            raise RuntimeError(f"Flask /health check failed: status={h_status} body={payload}")
        r_status, r_headers, _ = _http_probe(f"{base_url}/", timeout_sec=5.0)
        if r_status != 200:
            raise RuntimeError(f"Flask GET / returned HTTP {r_status}")
        if "content-security-policy" not in r_headers:
            raise RuntimeError("Flask GET / missing Content-Security-Policy header.")
        if r_headers.get("x-content-type-options", "").lower() != "nosniff":
            raise RuntimeError("Flask GET / missing X-Content-Type-Options: nosniff.")
    finally:
        server.shutdown()
        thread.join(timeout=5.0)


def _start_local_streamlit(
    repo_root: Path, timeout_sec: float
) -> tuple[subprocess.Popen[str], str]:
    """Launch local Streamlit showcase on an ephemeral loopback port and wait until healthy."""
    app_path = repo_root / "deploy" / "streamlit" / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"Streamlit entrypoint not found: {app_path}")
    port = _find_free_loopback_port()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(  # noqa: S603  # nosec B603 - static streamlit CLI, shell=False
        cmd,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_for_http_ok(f"{base_url}/_stcore/health", deadline_sec=timeout_sec)
    except Exception:
        proc.terminate()
        proc.wait(timeout=5)
        raise
    return proc, base_url


def maybe_wake_streamlit_app(page: Any, *, timeout_ms: int = 15_000) -> bool:
    """Click Streamlit Community Cloud's sleep wake button if currently visible."""
    button = page.get_by_role("button", name=WAKE_BUTTON_TEXT)
    try:
        if button.count() > 0 and button.first.is_visible(timeout=2_000):
            button.first.click(timeout=timeout_ms)
            page.wait_for_timeout(2_000)
            return True
    except Exception:
        return False
    return False


def _click_mode_selector(page: Any, label: str, timeout_ms: int) -> None:
    """Select either 'Analyse text' or 'Search Bluesky' tab/control if present."""
    tab = page.get_by_role("tab", name=label)
    if tab.count() > 0:
        tab.first.click(timeout=timeout_ms)
        return
    radio = page.get_by_text(label, exact=True)
    if radio.count() > 0:
        radio.first.click(timeout=timeout_ms)


def _wait_for_text_markers(page: Any, markers: tuple[str, ...], *, timeout_ms: int) -> str:
    """Poll body text until at least one expected lowercase marker appears."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_text = ""
    while time.monotonic() < deadline:
        last_text = page.locator("body").inner_text()
        lowered = last_text.lower()
        if any(marker in lowered for marker in markers):
            return last_text
        page.wait_for_timeout(500)
    raise AssertionError(f"Timed out waiting for any marker {markers} in Streamlit page.")


def _wait_for_all_text_markers(page: Any, markers: tuple[str, ...], *, timeout_ms: int) -> str:
    """Poll body text until every expected lowercase marker appears."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_text = ""
    while time.monotonic() < deadline:
        last_text = page.locator("body").inner_text()
        lowered = last_text.lower()
        if all(marker in lowered for marker in markers):
            return last_text
        page.wait_for_timeout(500)
    missing = [marker for marker in markers if marker not in last_text.lower()]
    raise AssertionError(f"Timed out waiting for markers {missing} in Streamlit page.")


def _assert_all_emotions_rendered(page_text: str) -> None:
    """Assert all 7 canonical Ekman emotion labels appear in rendered page text."""
    lowered = page_text.lower()
    missing = [label for label in EMOTION_LABELS if label not in lowered]
    if missing:
        raise AssertionError(f"Missing emotion labels in rendered output: {missing}")


def _assert_actual_processing_mode(page_text: str) -> None:
    """Assert the results section renders 'Actual Processing Mode:' with a known mode badge."""
    lowered = page_text.lower()
    marker = "actual processing mode:"
    if marker not in lowered:
        raise AssertionError("Missing 'Actual Processing Mode:' disclosure in rendered results.")
    mode_line = lowered.split(marker, 1)[1].splitlines()[0]
    if not any(badge in mode_line for badge in _MODE_BADGE_MARKERS):
        raise AssertionError(
            f"Unrecognized mode badge in 'Actual Processing Mode:' line: {mode_line!r}"
        )


def _locate_bluesky_query_input(page: Any) -> Any:
    """Locate the Bluesky topic input by accessible label, falling back to text input."""
    labeled = page.get_by_label("Topic or question")
    if labeled.count() > 0:
        return labeled.first
    return page.locator('input[type="text"]').first


def _wait_for_table_scores(page: Any, *, timeout_ms: int) -> dict[str, float]:
    """Poll HTML table rows until all 7 emotion scores appear or timeout expires."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_scores: dict[str, float] = {}
    while time.monotonic() < deadline:
        table_rows: list[list[str]] = page.evaluate(
            "() => Array.from(document.querySelectorAll('table tr')).map("
            "tr => Array.from(tr.querySelectorAll('th,td')).map(c => c.innerText.trim()))"
        )
        last_scores = parse_emotion_scores_from_table_rows(table_rows)
        if len(last_scores) == len(EMOTION_LABELS):
            return last_scores
        page.wait_for_timeout(250)
    return last_scores


def _verify_text_analysis_flow(page: Any, text_input: str, timeout_ms: int) -> dict[str, float]:
    """Run 'Analyse text' with fresh visitor text and verify rendered outputs."""
    _click_mode_selector(page, "Analyse text", timeout_ms)
    textarea = page.locator("textarea").first
    textarea.wait_for(state="visible", timeout=timeout_ms)
    textarea.fill(text_input, timeout=timeout_ms)
    submit_btn = page.locator('button:not([role="tab"])').filter(has_text="Analyse text").first
    submit_btn.click(timeout=timeout_ms)

    _wait_for_text_markers(page, ("user-entered text",), timeout_ms=timeout_ms)
    body_text = _wait_for_all_text_markers(
        page,
        ("user-entered text", "actual processing mode:", *EMOTION_LABELS),
        timeout_ms=timeout_ms,
    )
    _assert_actual_processing_mode(body_text)
    _assert_all_emotions_rendered(body_text)
    table_scores = _wait_for_table_scores(page, timeout_ms=timeout_ms)
    if len(table_scores) == len(EMOTION_LABELS):
        return table_scores
    return parse_emotion_scores_from_text(body_text)


def _verify_bluesky_flow(page: Any, query: str, timeout_ms: int) -> None:
    """Run 'Search Bluesky' and verify honest source labeling or failure fallback notice."""
    _click_mode_selector(page, "Search Bluesky", timeout_ms)
    query_input = _locate_bluesky_query_input(page)
    query_input.wait_for(state="visible", timeout=timeout_ms)
    query_input.fill(query, timeout=timeout_ms)
    submit_btn = page.locator('button:not([role="tab"])').filter(has_text="Search Bluesky").first
    submit_btn.click(timeout=timeout_ms)

    _wait_for_text_markers(page, _BLUESKY_OUTCOME_MARKERS, timeout_ms=timeout_ms)
    _click_mode_selector(page, "Analyse text", timeout_ms)
    page.locator("textarea").first.wait_for(state="visible", timeout=timeout_ms)


def _verify_single_viewport(
    browser: Any,
    target_url: str,
    *,
    name: str,
    viewport: tuple[int, int],
    text_input: str,
    bluesky_query: str,
    timeout_sec: float,
) -> ViewportReport:
    """Open a clean signed-out context and verify desktop or mobile Streamlit flows."""
    timeout_ms = int(timeout_sec * 1000)
    width, height = viewport
    context = browser.new_context(viewport={"width": width, "height": height})
    page_errors: list[str] = []
    console_errors: list[str] = []
    try:
        page = context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
        woke = maybe_wake_streamlit_app(page, timeout_ms=timeout_ms)
        _wait_for_text_markers(page, ("analyse text",), timeout_ms=timeout_ms)

        parsed_scores = _verify_text_analysis_flow(page, text_input, timeout_ms)
        _verify_bluesky_flow(page, bluesky_query, timeout_ms)

        overflow_px = int(
            page.evaluate(
                "() => Math.max(0, document.documentElement.scrollWidth - window.innerWidth)"
            )
        )
        if name == "mobile" and overflow_px > 2:
            raise AssertionError(
                f"Mobile viewport ({width}x{height}) has horizontal overflow: {overflow_px}px"
            )
        if page_errors or console_errors:
            raise AssertionError(
                f"Browser errors on {name}: page_errors={page_errors}, console={console_errors}"
            )
        return ViewportReport(
            name=name,
            width=width,
            height=height,
            woke_from_sleep=woke,
            horizontal_overflow_px=overflow_px,
            console_errors=tuple(console_errors),
            page_errors=tuple(page_errors),
            parsed_scores=parsed_scores,
        )
    finally:
        context.close()


def _verify_local_python_parity(text_input: str, parsed_scores: Mapping[str, float]) -> None:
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


def run_browser_verification(
    *,
    url: str = DEFAULT_STREAMLIT_URL,
    start_local: bool = False,
    check_flask: bool = False,
    headed: bool = False,
    executable_path: str = "",
    text_input: str = DEFAULT_TEXT_INPUT,
    bluesky_query: str = DEFAULT_BLUESKY_QUERY,
    timeout_sec: float = 90.0,
) -> list[ViewportReport]:
    """Execute signed-out desktop and mobile Playwright checks against Streamlit."""
    from playwright.sync_api import sync_playwright

    repo_root = Path(__file__).resolve().parents[1]
    if check_flask:
        verify_local_flask_health(timeout_sec=min(timeout_sec, 30.0))

    browser_bin = discover_chromium_executable(executable_path)
    proc: subprocess.Popen[str] | None = None
    target_url = validate_target_url(url, allow_local_http=True)
    if start_local:
        proc, target_url = _start_local_streamlit(repo_root, timeout_sec=timeout_sec)

    try:
        launch_kwargs: dict[str, Any] = {"headless": not headed}
        if browser_bin:
            launch_kwargs["executable_path"] = browser_bin

        reports: list[ViewportReport] = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(**launch_kwargs)
            try:
                for vp_name, dims in (("desktop", DESKTOP_VIEWPORT), ("mobile", MOBILE_VIEWPORT)):
                    report = _verify_single_viewport(
                        browser,
                        target_url,
                        name=vp_name,
                        viewport=dims,
                        text_input=text_input,
                        bluesky_query=bluesky_query,
                        timeout_sec=timeout_sec,
                    )
                    if start_local:
                        _verify_local_python_parity(text_input, report.parsed_scores)
                    reports.append(report)
            finally:
                browser.close()
        return reports
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for Streamlit live browser verification."""
    parser = argparse.ArgumentParser(
        description="Verify live or local Streamlit showcase across desktop and mobile views."
    )
    parser.add_argument("--url", default=DEFAULT_STREAMLIT_URL)
    parser.add_argument("--start-local", action="store_true")
    parser.add_argument("--check-flask", action="store_true")
    parser.add_argument("--headed", nargs="?", const=True, default=False, type=_parse_bool)
    parser.add_argument("--executable-path", default="")
    parser.add_argument("--text-input", default=DEFAULT_TEXT_INPUT)
    parser.add_argument("--bluesky-query", default=DEFAULT_BLUESKY_QUERY)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for browser-based Streamlit verification."""
    args = parse_args(argv)
    try:
        reports = run_browser_verification(
            url=args.url,
            start_local=args.start_local,
            check_flask=args.check_flask,
            headed=args.headed,
            executable_path=args.executable_path,
            text_input=args.text_input,
            bluesky_query=args.bluesky_query,
            timeout_sec=args.timeout_sec,
        )
    except (AssertionError, FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"[verify_streamlit_live] ERROR: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"[verify_streamlit_live] ERROR: Playwright is unavailable: {exc}", file=sys.stderr)
        return 2

    for rep in reports:
        print(
            f"[verify_streamlit_live] {rep.name} ({rep.width}x{rep.height}) OK | "
            f"woke={rep.woke_from_sleep} overflow={rep.horizontal_overflow_px}px"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
