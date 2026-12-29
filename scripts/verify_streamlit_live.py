#!/usr/bin/env python3
"""Real-browser Playwright verification for the live or local Streamlit showcase."""

from __future__ import annotations

import os
import shutil as shutil
import subprocess  # nosec B404 - invokes static streamlit CLI with shell=False
import sys
import time
from pathlib import Path as Path
from typing import Any

if __package__ in {None, ""}:
    _repo_root_str = str(Path(__file__).resolve().parents[1])
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

from scripts import streamlit_live_helpers as _h  # noqa: E402
from scripts.streamlit_live_helpers import ViewportReport as ViewportReport  # noqa: E402

_assert_actual_processing_mode = _h.assert_actual_processing_mode
_locate_bluesky_query_input = _h.locate_bluesky_query_input
_verify_local_python_parity = _h.verify_local_python_parity
DEFAULT_BLUESKY_QUERY = _h.DEFAULT_BLUESKY_QUERY
DEFAULT_STREAMLIT_URL = _h.DEFAULT_STREAMLIT_URL
DEFAULT_TEXT_INPUT = _h.DEFAULT_TEXT_INPUT
DESKTOP_VIEWPORT = _h.DESKTOP_VIEWPORT
EMOTION_LABELS = _h.EMOTION_LABELS
MOBILE_VIEWPORT = _h.MOBILE_VIEWPORT
WAKE_BUTTON_TEXT = _h.WAKE_BUTTON_TEXT
check_emotion_scores_parity = _h.check_emotion_scores_parity
discover_chromium_executable = _h.discover_chromium_executable
extract_data_source_line = _h.extract_data_source_line
find_free_loopback_port = _h.find_free_loopback_port
is_ignorable_cloud_console_error = _h.is_ignorable_cloud_console_error
is_wake_button_text = _h.is_wake_button_text
match_bluesky_outcome = _h.match_bluesky_outcome
parse_args = _h.parse_args
parse_emotion_scores_from_table_rows = _h.parse_emotion_scores_from_table_rows
parse_emotion_scores_from_text = _h.parse_emotion_scores_from_text
validate_target_url = _h.validate_target_url
verify_local_flask_health = _h.verify_local_flask_health
wait_for_http_ok = _h.wait_for_http_ok


def _terminate_process(proc: subprocess.Popen[Any]) -> None:
    """Terminate a spawned subprocess and force-kill it if it misses the deadline."""
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _start_local_streamlit(
    repo_root: Path, timeout_sec: float
) -> tuple[subprocess.Popen[bytes], str]:
    """Launch local Streamlit showcase on an ephemeral loopback port and wait until healthy."""
    app_path = repo_root / "deploy" / "streamlit" / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"Streamlit entrypoint not found: {app_path}")
    port = find_free_loopback_port()
    proc_env = {
        **os.environ,
        "STREAMLIT_SERVER_ADDRESS": "127.0.0.1",
        "STREAMLIT_SERVER_PORT": str(port),
        "STREAMLIT_SERVER_HEADLESS": "true",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    proc = subprocess.Popen(  # noqa: S603  # nosec B603, B607
        ["python", "-m", "streamlit", "run", "deploy/streamlit/app.py"],  # noqa: S607
        executable=sys.executable,
        cwd=repo_root,
        env=proc_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        wait_for_http_ok(f"{base_url}/_stcore/health", deadline_sec=timeout_sec)
    except Exception:
        _terminate_process(proc)
        raise
    return proc, base_url


def _click_wake_button(surface: Any, timeout_ms: int) -> bool:
    """Click Streamlit Community Cloud's sleep wake button on one surface if visible."""
    try:
        button = surface.get_by_role("button", name=WAKE_BUTTON_TEXT)
        if button.count() > 0 and button.first.is_visible(timeout=1_500):
            button.first.click(timeout=timeout_ms)
            surface.wait_for_timeout(2_000)
            return True
    except Exception:
        return False
    return False


def maybe_wake_streamlit_app(page: Any, *, timeout_ms: int = 15_000) -> bool:
    """Click Streamlit Community Cloud's sleep wake button across page and frames."""
    surfaces: list[Any] = [page]
    main_frame = getattr(page, "main_frame", None)
    for frame in getattr(page, "frames", ()):
        if frame is not main_frame:
            surfaces.append(frame)
    return any(_click_wake_button(surface, timeout_ms) for surface in surfaces)


def _frame_has_streamlit_app(frame: Any) -> bool:
    """Return True if a child frame hosts the Streamlit capability showcase."""
    if "~/+/" in str(getattr(frame, "url", "") or ""):
        return True
    try:
        return bool(frame.get_by_text("Analyse text").count() > 0)
    except Exception:
        return False


def resolve_app_surface(page: Any) -> Any:
    """Return the interactive Streamlit iframe on Community Cloud, or page for local runs."""
    main_frame = getattr(page, "main_frame", None)
    for frame in getattr(page, "frames", ()):
        if frame is not main_frame and _frame_has_streamlit_app(frame):
            return frame
    return page


def _safe_body_text(surface: Any) -> str:
    """Read innerText from the surface body, returning empty string if detached."""
    try:
        return str(surface.locator("body").inner_text())
    except Exception:
        return ""


def _wait_for_ready_surface(page: Any, *, timeout_ms: int) -> tuple[Any, bool]:
    """Wake sleeping Community Cloud apps if needed and wait for the interactive surface."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    woke = False
    while time.monotonic() < deadline:
        if maybe_wake_streamlit_app(page, timeout_ms=timeout_ms):
            woke = True
        surface = resolve_app_surface(page)
        if "analyse text" in _safe_body_text(surface).lower():
            return surface, woke
        page.wait_for_timeout(500)
    raise AssertionError("Timed out waiting for Streamlit 'Analyse text' surface.")


def _click_mode_selector(surface: Any, label: str, timeout_ms: int) -> None:
    """Select either 'Analyse text' or 'Search Bluesky' tab/control if present."""
    tab = surface.get_by_role("tab", name=label)
    if tab.count() > 0:
        tab.first.click(timeout=timeout_ms)
        return
    control = surface.get_by_text(label, exact=True)
    if control.count() > 0:
        control.first.click(timeout=timeout_ms)


def _wait_for_all_text_markers(surface: Any, markers: tuple[str, ...], *, timeout_ms: int) -> str:
    """Poll body text until every expected lowercase marker appears."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_text = ""
    while time.monotonic() < deadline:
        last_text = _safe_body_text(surface)
        lowered = last_text.lower()
        if all(marker in lowered for marker in markers):
            return last_text
        surface.wait_for_timeout(500)
    missing = [marker for marker in markers if marker not in last_text.lower()]
    raise AssertionError(f"Timed out waiting for markers {missing} in Streamlit page.")


def _wait_for_table_scores(surface: Any, *, timeout_ms: int) -> dict[str, float]:
    """Poll HTML table rows until all 7 emotion scores appear or timeout expires."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    last_scores: dict[str, float] = {}
    while time.monotonic() < deadline:
        table_rows: list[list[str]] = surface.evaluate(
            "() => Array.from(document.querySelectorAll('table tr')).map("
            "tr => Array.from(tr.querySelectorAll('th,td')).map(c => c.innerText.trim()))"
        )
        last_scores = parse_emotion_scores_from_table_rows(table_rows)
        if len(last_scores) == len(EMOTION_LABELS):
            return last_scores
        surface.wait_for_timeout(250)
    return last_scores


def _verify_text_analysis_flow(surface: Any, text_input: str, timeout_ms: int) -> dict[str, float]:
    """Run 'Analyse text' with fresh visitor text and verify rendered outputs."""
    _click_mode_selector(surface, "Analyse text", timeout_ms)
    textarea = surface.locator("textarea").first
    textarea.wait_for(state="visible", timeout=timeout_ms)
    textarea.fill(text_input, timeout=timeout_ms)
    surface.locator('button:not([role="tab"])').filter(has_text="Analyse text").first.click(
        timeout=timeout_ms
    )
    body_text = _wait_for_all_text_markers(
        surface,
        ("user-entered text", "actual processing mode:", *EMOTION_LABELS),
        timeout_ms=timeout_ms,
    )
    _assert_actual_processing_mode(body_text)
    table_scores = _wait_for_table_scores(surface, timeout_ms=timeout_ms)
    if len(table_scores) == len(EMOTION_LABELS):
        return table_scores
    return parse_emotion_scores_from_text(body_text)


def _capture_alert_texts(surface: Any) -> tuple[str, ...]:
    """Collect trimmed innerText values from rendered Streamlit alert banners."""
    try:
        raw = surface.locator('[data-testid="stAlert"]').all_inner_texts()
        return tuple(str(item).strip() for item in raw if str(item).strip())
    except Exception:
        return ()


def _wait_for_bluesky_outcome(
    surface: Any,
    *,
    prior_alerts: tuple[str, ...],
    prior_data_source: str,
    timeout_ms: int,
) -> str:
    """Poll until a fresh Bluesky data source or Bluesky-specific alert renders."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        outcome = match_bluesky_outcome(
            _safe_body_text(surface),
            _capture_alert_texts(surface),
            prior_alerts=prior_alerts,
            prior_data_source=prior_data_source,
        )
        if outcome is not None:
            return outcome
        surface.wait_for_timeout(500)
    raise AssertionError("Timed out waiting for Bluesky search outcome or unavailability notice.")


def _verify_bluesky_flow(surface: Any, query: str, timeout_ms: int) -> None:
    """Run 'Search Bluesky' and verify honest source labeling or unavailability notice."""
    prior_alerts = _capture_alert_texts(surface)
    prior_source = extract_data_source_line(_safe_body_text(surface))
    _click_mode_selector(surface, "Search Bluesky", timeout_ms)
    query_input = _locate_bluesky_query_input(surface)
    query_input.wait_for(state="visible", timeout=timeout_ms)
    query_input.fill(query, timeout=timeout_ms)
    surface.locator('button:not([role="tab"])').filter(has_text="Search Bluesky").first.click(
        timeout=timeout_ms
    )
    _wait_for_bluesky_outcome(
        surface, prior_alerts=prior_alerts, prior_data_source=prior_source, timeout_ms=timeout_ms
    )
    _click_mode_selector(surface, "Analyse text", timeout_ms)
    surface.locator("textarea").first.wait_for(state="visible", timeout=timeout_ms)


def _measure_overflow_px(page: Any, surface: Any) -> int:
    """Measure horizontal overflow across the outer page and Streamlit app surface."""
    expr = "() => Math.max(0, document.documentElement.scrollWidth - window.innerWidth)"
    outer = int(page.evaluate(expr))
    inner = int(surface.evaluate(expr)) if surface is not page else 0
    return max(outer, inner)


def _assert_viewport_clean(
    name: str,
    viewport: tuple[int, int],
    overflow_px: int,
    page_errors: list[str],
    console_errors: list[str],
) -> None:
    """Assert zero browser errors and zero mobile horizontal overflow."""
    if name == "mobile" and overflow_px > 2:
        width, height = viewport
        raise AssertionError(
            f"Mobile viewport ({width}x{height}) has horizontal overflow: {overflow_px}px"
        )
    if page_errors or console_errors:
        raise AssertionError(
            f"Browser errors on {name}: page_errors={page_errors}, console={console_errors}"
        )


def _attach_error_listeners(page: Any, target_url: str) -> tuple[list[str], list[str]]:
    """Attach pageerror and console error listeners to a Playwright page."""
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "console",
        lambda msg: (
            console_errors.append(msg.text)
            if msg.type == "error" and not is_ignorable_cloud_console_error(msg.text, target_url)
            else None
        ),
    )
    return page_errors, console_errors


def _navigate_to_target(page: Any, target_url: str, timeout_ms: int) -> None:
    """Navigate to target URL, tolerating Streamlit Cloud auth redirect aborts."""
    try:
        page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as exc:
        if "err_aborted" not in str(exc).lower():
            raise
        page.goto(target_url, wait_until="commit", timeout=timeout_ms)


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
    context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]})
    try:
        page = context.new_page()
        page_errors, console_errors = _attach_error_listeners(page, target_url)
        _navigate_to_target(page, target_url, timeout_ms)
        surface, woke = _wait_for_ready_surface(page, timeout_ms=timeout_ms)
        parsed_scores = _verify_text_analysis_flow(surface, text_input, timeout_ms)
        _verify_bluesky_flow(surface, bluesky_query, timeout_ms)
        overflow_px = _measure_overflow_px(page, surface)
        _assert_viewport_clean(name, viewport, overflow_px, page_errors, console_errors)
        return ViewportReport(
            name=name,
            width=viewport[0],
            height=viewport[1],
            woke_from_sleep=woke,
            horizontal_overflow_px=overflow_px,
            console_errors=tuple(console_errors),
            page_errors=tuple(page_errors),
            parsed_scores=parsed_scores,
        )
    finally:
        context.close()


def _run_viewports(
    pw: Any,
    launch_kwargs: dict[str, Any],
    target_url: str,
    *,
    start_local: bool,
    text_input: str,
    bluesky_query: str,
    timeout_sec: float,
) -> list[ViewportReport]:
    """Launch Chromium once and run signed-out desktop and mobile viewport checks."""
    reports: list[ViewportReport] = []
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


def _build_launch_kwargs(executable_path: str, headed: bool) -> dict[str, Any]:
    """Build Chromium launch options from explicit/discovered executable path."""
    browser_bin = discover_chromium_executable(executable_path)
    kwargs: dict[str, Any] = {"headless": not headed}
    if browser_bin:
        kwargs["executable_path"] = browser_bin
    return kwargs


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

    launch_kwargs = _build_launch_kwargs(executable_path, headed)
    target_url = validate_target_url(url, allow_local_http=True)
    proc = _start_local_streamlit(repo_root, timeout_sec=timeout_sec) if start_local else None
    try:
        actual_url = proc[1] if proc is not None else target_url
        with sync_playwright() as pw:
            return _run_viewports(
                pw,
                launch_kwargs,
                actual_url,
                start_local=start_local,
                text_input=text_input,
                bluesky_query=bluesky_query,
                timeout_sec=timeout_sec,
            )
    finally:
        if proc is not None:
            _terminate_process(proc[0])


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
