"""Unit tests for frontend JavaScript DOM/fetch security and Flask auth/job endpoints."""

import re
import threading
from pathlib import Path

from flask.testing import FlaskClient

from tests.conftest import (
    APP_JS_PATH,
    FakeEmotionClassifier,
    FakePostFetcher,
    extract_csrf_token,
    make_synthetic_head_spec,
)
from zkml_emotion.config import Settings
from zkml_emotion.services.jobs import JobRunner
from zkml_emotion.services.pipeline import AnalysisService
from zkml_emotion.web import create_app


def test_app_js_fetch_uses_constant_literal_paths_only() -> None:
    """Verify app.js invokes fetch/apiFetch exclusively with static literal API paths."""
    source = APP_JS_PATH.read_text(encoding="utf-8")
    assert "postJson" not in source
    assert "fetch(url" not in source
    assert "apiFetch(url" not in source

    calls = re.findall(r"\b(?:apiFetch|fetch)\(\s*([^,\)]+)", source)
    assert len(calls) == 3
    assert set(calls) == {'"/api/v1/analyze"', '"/api/v1/auth/test"', '"/api/v1/jobs/status"'}


def test_app_js_xss_free_dom_and_eslint_globals() -> None:
    """Verify app.js avoids unsafe HTML DOM sinks and binds expected global aliases."""
    source = APP_JS_PATH.read_text(encoding="utf-8")
    for sink in (".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in source

    header = "\n".join(source.splitlines()[:12])
    assert "/* global Chart */" in header
    assert "= globalThis;" in header
    for alias in ("AbortController:", "clearTimeout:", "document:", "fetch:", "setTimeout:"):
        assert alias in header


def _assert_auth_test_security(
    client: FlaskClient,
    headers: dict[str, str],
    fetcher: FakePostFetcher,
) -> None:
    """Verify CSRF enforcement, payload validation, and credential checks on /api/v1/auth/test."""
    assert (
        client.post("/api/v1/auth/test", json={"username": "u", "password": "p"}).status_code == 400
    )
    assert client.post("/api/v1/auth/test", json={}, headers=headers).status_code == 400

    ok_resp = client.post(
        "/api/v1/auth/test",
        json={"username": "user.bsky.social", "password": "app-password-val"},
        headers=headers,
    )
    assert ok_resp.status_code == 200
    assert ok_resp.get_json()["success"] is True

    fetcher.valid_creds = False
    bad_resp = client.post(
        "/api/v1/auth/test",
        json={"username": "user.bsky.social", "password": "wrong"},
        headers=headers,
    )
    assert bad_resp.status_code == 401


def _assert_job_status_security(
    client: FlaskClient,
    headers: dict[str, str],
    runner: JobRunner,
) -> None:
    """Verify CSRF, path-like job ID rejection, 404 handling, and failed job reporting."""
    assert client.post("/api/v1/jobs/status", json={"job_id": "abcd1234efgh"}).status_code == 400
    assert (
        client.post("/api/v1/jobs/status", json={"job_id": "../bad"}, headers=headers).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/jobs/status", json={"job_id": "abcd1234efgh"}, headers=headers
        ).status_code
        == 404
    )

    failed_job = runner.submit(lambda _cb: (_ for _ in ()).throw(RuntimeError("boom")))
    failed_id = failed_job.job_id
    for _ in range(40):
        rec = runner.get(failed_id)
        if rec is not None and rec.status == "failed":
            break
        threading.Event().wait(0.02)

    fail_resp = client.post("/api/v1/jobs/status", json={"job_id": failed_id}, headers=headers)
    assert fail_resp.status_code == 200
    fail_json = fail_resp.get_json()
    assert fail_json["status"] == "failed"
    assert "error" in fail_json


def test_web_auth_test_and_job_status_security_contracts(tmp_path: Path) -> None:
    """Exercise CSRF, auth testing, and job status endpoints end to end."""
    spec = make_synthetic_head_spec(tmp_path)
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        privacy_backend="mock_zk",
        rate_limit_enabled=False,
    )
    fetcher = FakePostFetcher(valid_creds=True)
    svc = AnalysisService(settings=cfg, classifier=FakeEmotionClassifier(spec), fetcher=fetcher)
    svc.prepare_backend("mock_zk")
    runner = JobRunner(max_workers=1, max_queued=4)
    try:
        app = create_app(settings=cfg, service=svc, job_runner=runner)
        client = app.test_client()
        headers = {"X-CSRFToken": extract_csrf_token(client.get("/").get_data(as_text=True))}
        _assert_auth_test_security(client, headers, fetcher)
        _assert_job_status_security(client, headers, runner)
    finally:
        runner.shutdown(wait=True)
