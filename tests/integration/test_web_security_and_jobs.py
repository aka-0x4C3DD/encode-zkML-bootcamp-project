"""Integration tests for web security headers, async jobs, split FHE, and CLI commands."""

import base64
import concurrent.futures
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from flask import Flask
from flask.testing import FlaskClient

import zkml_emotion.cli as cli_mod
from tests.conftest import (
    APP_JS_PATH,
    FakeEmotionClassifier,
    FakePostFetcher,
    extract_csrf_token,
    make_synthetic_head_spec,
)
from zkml_emotion.cli import main as cli_main
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import (
    AuthenticationError,
    ExternalServiceError,
    PrivacyBackendError,
    ValidationError,
)
from zkml_emotion.domain.models import PostRecord, PrivacyMode
from zkml_emotion.ml.head import forward_head
from zkml_emotion.privacy.fhe_tenseal import FHEClientKeyring
from zkml_emotion.services.jobs import JobRunner
from zkml_emotion.services.pipeline import AnalysisService
from zkml_emotion.web import create_app


def _build_offline_app(
    tmp_path: Path,
    backend: PrivacyMode = "plaintext",
    prepare: bool = True,
) -> tuple[Flask, AnalysisService, Settings, FakePostFetcher]:
    """Create a Flask app wired to deterministic offline classifier and post fetcher doubles."""
    spec = make_synthetic_head_spec(tmp_path)
    clf = FakeEmotionClassifier(spec)
    fetcher = FakePostFetcher(
        posts=[
            PostRecord(text="Exciting zkML release! <img src=x onerror=alert(1)>", uri="at://1"),
            PostRecord(text="Great FHE cryptographic precision today.", uri="at://2"),
            PostRecord(text="Steady engineering progress on Bluesky search.", uri="at://3"),
        ]
    )
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        privacy_backend=backend,
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )
    svc = AnalysisService(settings=cfg, classifier=clf, fetcher=fetcher)
    if prepare:
        svc.prepare_backend(backend)
    app = create_app(settings=cfg, service=svc)
    return app, svc, cfg, fetcher


def test_app_security_headers_debug_off_and_csrf_enforced(tmp_path: Path) -> None:
    """Enforce debug=False, security headers, unprepared 503 health check, and CSRF checks."""
    app, _, _, _ = _build_offline_app(tmp_path, backend="fhe", prepare=False)
    assert app.debug is False
    client = app.test_client()

    assert client.get("/console").status_code == 404
    health_unprepared = client.get("/health")
    assert health_unprepared.status_code == 503
    assert health_unprepared.get_json()["status"] == "unprepared"

    home = client.get("/")
    assert home.status_code == 200
    assert "Content-Security-Policy" in home.headers
    assert home.headers["X-Content-Type-Options"] == "nosniff"
    assert home.headers["X-Frame-Options"] == "DENY"
    assert home.headers["Referrer-Policy"] == "same-origin"

    no_csrf = client.post("/api/v1/analyze", json={"question": "ethereum zkml"})
    assert no_csrf.status_code == 400


def test_app_js_contains_no_unsafe_dom_html_sinks() -> None:
    """Ensure app.js renders via textContent rather than HTML string insertion sinks."""
    app_js = APP_JS_PATH.read_text(encoding="utf-8")
    assert "innerHTML" not in app_js
    assert "outerHTML" not in app_js
    assert ".append(`" not in app_js
    assert "textContent" in app_js


def _poll_job_to_completion(client: FlaskClient, poll_url: str) -> dict:
    """Poll the async job status endpoint until completion or failure."""
    final = None
    for _ in range(40):
        resp = client.get(poll_url)
        assert resp.status_code == 200
        body = resp.get_json()
        if body["status"] in ("completed", "failed"):
            final = body
            break
        threading.Event().wait(0.05)

    assert final is not None
    assert final["status"] == "completed"
    return final


def _assert_job_status_and_legacy_routes(
    client: FlaskClient,
    job_id: str,
    headers: dict[str, str],
) -> None:
    """Verify v1 job status validation and legacy /analyze and /generate_proof shims."""
    assert client.get("/api/v1/jobs/nonexistent-id").status_code == 404
    status_post = client.post("/api/v1/jobs/status", json={"job_id": job_id}, headers=headers)
    assert status_post.status_code == 200
    assert status_post.get_json()["status"] == "completed"
    assert (
        client.post("/api/v1/jobs/status", json={"job_id": "bad/id"}, headers=headers).status_code
        == 400
    )
    assert (
        client.post("/api/v1/jobs/status", json={"job_id": "0" * 32}, headers=headers).status_code
        == 404
    )
    assert client.post("/api/v1/jobs/status", json={"job_id": job_id}).status_code == 400

    async_proof = client.post("/generate_proof", headers=headers)
    assert async_proof.status_code == 200
    assert async_proof.get_json()["is_verified"] is False
    assert async_proof.get_json()["is_mock"] is True

    legacy_analyze = client.post("/analyze", data={"question": "ethereum zkml"}, headers=headers)
    assert legacy_analyze.status_code == 200
    legacy_proof = client.post("/generate_proof", headers=headers)
    assert legacy_proof.status_code == 200
    assert legacy_proof.get_json()["is_verified"] is False
    assert legacy_proof.get_json()["is_mock"] is True


def _assert_auth_routes(
    client: FlaskClient,
    fetcher: FakePostFetcher,
    headers: dict[str, str],
) -> None:
    """Verify v1 and legacy authentication test endpoints."""
    auth_ok = client.post(
        "/api/v1/auth/test",
        json={"username": "alice.bsky.social", "password": "app-password-demo"},
        headers=headers,
    )
    assert auth_ok.status_code == 200
    fetcher.valid_creds = False
    auth_bad = client.post(
        "/test_auth",
        data={"username": "alice.bsky.social", "password": "wrong-entry-value"},
        headers=headers,
    )
    assert auth_bad.status_code == 401


def test_async_job_lifecycle_legacy_shims_and_auth_test(tmp_path: Path) -> None:
    """Verify async analyze polling, job status routes, legacy shims, and auth tests."""
    app, _, _, fetcher = _build_offline_app(tmp_path, backend="mock_zk", prepare=True)
    client = app.test_client()
    assert client.get("/health").status_code == 200

    headers = {"X-CSRFToken": extract_csrf_token(client.get("/").get_data(as_text=True))}
    queued = client.post(
        "/api/v1/analyze",
        json={"question": "ethereum zkml", "limit": 5, "privacy_backend": "mock_zk"},
        headers=headers,
    )
    assert queued.status_code == 202
    queued_json = queued.get_json()

    final = _poll_job_to_completion(client, queued_json["poll_url"])
    res = final["result"]
    assert res["post_count"] == 3
    assert res["privacy"]["is_mock"] is True
    assert res["privacy"]["verified"] is False
    assert any("<img src=x onerror=alert(1)>" in post for post in res["sample_posts"])

    _assert_job_status_and_legacy_routes(client, queued_json["job_id"], headers)
    _assert_auth_routes(client, fetcher, headers)


def test_split_client_fhe_endpoint_end_to_end(tmp_path: Path) -> None:
    """Verify split-client CKKS encryption round-trip and secret-context rejection."""
    app, svc, _, _ = _build_offline_app(tmp_path, backend="fhe", prepare=True)
    client = app.test_client()
    headers = {"X-CSRFToken": extract_csrf_token(client.get("/").get_data(as_text=True))}

    info = client.get("/api/v1/fhe/public-info")
    assert info.status_code == 200
    assert info.get_json()["input_dim"] == 256

    spec = svc.classifier.head_spec()
    keyring = FHEClientKeyring.generate(spec.architecture)
    features = np.full((1, spec.input_dim), 0.04, dtype=np.float32)
    enc_features_b64 = base64.b64encode(keyring.encrypt_features(features)).decode("ascii")

    resp = client.post(
        "/api/v1/fhe/classify",
        json={
            "public_context_b64": base64.b64encode(keyring.public_context_bytes()).decode("ascii"),
            "encrypted_features_b64": enc_features_b64,
        },
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["evaluator_context_is_private"] is False
    dec_logits = keyring.decrypt_predictions(
        base64.b64decode(body["encrypted_logits_b64"]),
        spec.output_dim,
    )
    assert np.allclose(dec_logits, forward_head(spec, features), atol=1e-3)

    bad = client.post(
        "/api/v1/fhe/classify",
        json={
            "public_context_b64": base64.b64encode(keyring.secret_context_bytes()).decode("ascii"),
            "encrypted_features_b64": enc_features_b64,
        },
        headers=headers,
    )
    assert bad.status_code == 400
    assert "traceback" not in bad.get_json()["error"].lower()
    assert "CKKS" not in bad.get_json()["error"]


def test_concurrent_fhe_jobs_isolate_temp_dirs_and_results(tmp_path: Path) -> None:
    """Execute concurrent FHE analyses safely without cross-job state collisions."""
    app, svc, _, _ = _build_offline_app(tmp_path, backend="fhe", prepare=True)
    del app

    def run_one(idx: int):
        """Run a single concurrent FHE analysis for ``idx``."""
        return svc.analyze_question(f"topic-{idx}", limit=3, backend_mode="fhe")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, range(10)))

    assert len(results) == 10
    assert [r.question for r in results] == [f"topic-{idx}" for idx in range(10)]
    assert all(r.privacy["verified"] is True and r.privacy["mode"] == "fhe" for r in results)


def _assert_queue_backpressure_and_shutdown(cfg: Settings, svc: AnalysisService) -> None:
    """Verify HTTP 429 queue backpressure and post-shutdown submission rejection."""
    runner = JobRunner(max_workers=1, max_queued=1)
    gate: concurrent.futures.Future[dict[str, bool]] = concurrent.futures.Future()
    runner.submit(lambda _cb: gate.result(timeout=2) or {"ok": True})
    full_resp = create_app(settings=cfg, service=svc, job_runner=runner)
    fc = full_resp.test_client()
    tok = extract_csrf_token(fc.get("/").get_data(as_text=True))
    queued_429 = fc.post(
        "/api/v1/analyze",
        json={"question": "overflow queue"},
        headers={"X-CSRFToken": tok},
    )
    assert queued_429.status_code == 429
    gate.set_result({"ok": True})
    runner.shutdown(wait=True)

    with pytest.raises(RuntimeError):
        runner.submit(lambda _cb: {"ok": True})
    assert runner._pending_count == 0


def test_cli_export_prepare_analyze_visualize_and_password_block(tmp_path: Path) -> None:
    """Exercise CLI model export, backend prep, SVG visualization, password block, and 429s."""
    _, svc, cfg, _ = _build_offline_app(tmp_path, backend="fhe", prepare=False)
    assert cli_main(["prepare-backend", "--check"], service=svc) == 1
    assert cli_main(["export-model"], service=svc) == 0
    assert (cfg.resolve_models_dir() / "emotion_head.onnx").is_file()

    assert cli_main(["prepare-backend", "--backend", "fhe"], service=svc) == 0
    assert cli_main(["prepare-backend", "--check"], service=svc) == 0

    assert cli_main(["analyze", "--question", "zkML privacy", "--visualize"], service=svc) == 0
    svg_path = cfg.resolve_results_dir() / "emotion_analysis.svg"
    assert svg_path.is_file()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg xmlns=" in svg_text and "Emotion Analysis" in svg_text

    assert cli_main(["analyze", "--question", "zk", "--password", "unsafe"], service=svc) == 2
    assert cli_main(["--password", "unsafe", "analyze", "--question", "zk"], service=svc) == 2
    assert cli_main(["analyze", "--question", "zk", "--password", ""], service=svc) == 2
    assert cli_main(["--question", "zk", "--password", "unsafe"], service=svc) == 2

    _assert_queue_backpressure_and_shutdown(cfg, svc)


def test_cli_serve_does_not_eagerly_construct_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``cli serve`` defers AnalysisService construction until needed."""
    constructed = 0
    seen_calls: list[tuple[str, int, bool]] = []

    class _FailIfConstructed:
        """Sentinel double that fails if AnalysisService is eagerly instantiated."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            """Increment counter and fail immediately on eager construction."""
            nonlocal constructed
            constructed += 1
            raise AssertionError("cli serve must not construct AnalysisService eagerly")

    monkeypatch.setattr(cli_mod, "AnalysisService", _FailIfConstructed)
    monkeypatch.setattr(
        Flask,
        "run",
        lambda _self, host="127.0.0.1", port=5000, debug=False, **_kw: seen_calls.append(
            (str(host), int(port), bool(debug))
        ),
    )
    assert cli_main(["serve", "--host", "127.0.0.1", "--port", "5055"]) == 0
    assert constructed == 0
    assert seen_calls == [("127.0.0.1", 5055, False)]


def _make_sync_ui_context(tmp_path: Path):
    """Create sync_ui Flask test client, spy fetcher, config, service, and CSRF token."""

    class _CredSpyFetcher(FakePostFetcher):
        def __init__(self) -> None:
            super().__init__()
            self.seen_credentials: list[tuple[str, str] | None] = []

        def search(self, query_plan, limit=20, credentials=None):
            self.seen_credentials.append(credentials)
            return super().search(query_plan, limit=limit, credentials=credentials)

    spec = make_synthetic_head_spec(tmp_path)
    spy_fetcher = _CredSpyFetcher()
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        privacy_backend="fhe",
        sync_ui=True,
        release_sha="abcdef123456",
        bluesky_username="bot.bsky.social",
        bluesky_app_password="fallback-app-password",  # noqa: S106  # nosec B106
        allow_operator_bluesky_fallback=False,
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )
    svc = AnalysisService(settings=cfg, classifier=FakeEmotionClassifier(spec), fetcher=spy_fetcher)
    svc.prepare_backend("fhe")
    client = create_app(settings=cfg, service=svc).test_client()
    return cfg, svc, spy_fetcher, client


def test_sync_ui_mode_and_server_bluesky_credential_fallback(tmp_path: Path) -> None:
    """Serve sync HTTP 200 results in sync_ui mode and gate operator credential fallback."""
    cfg, _, spy_fetcher, client = _make_sync_ui_context(tmp_path)
    assert client.get("/health").get_json()["release"] == "abcdef123456"
    html = client.get("/").get_data(as_text=True)
    assert '<meta name="zkml-sync-ui" content="true">' in html
    tok = extract_csrf_token(html)

    resp_default = client.post(
        "/api/v1/analyze",
        json={"question": "ethereum zkml", "limit": 2, "privacy_backend": "fhe"},
        headers={"X-CSRFToken": tok},
    )
    assert resp_default.status_code == 200
    body = resp_default.get_json()
    assert body["privacy"]["mode"] == "fhe" and body["privacy"]["verified"] is True
    assert "job_id" not in body

    partial = client.post(
        "/api/v1/analyze",
        json={"question": "partial user", "limit": 2, "username": "only.user"},
        headers={"X-CSRFToken": tok},
    )
    assert partial.status_code == 400

    cfg.allow_operator_bluesky_fallback = True
    client.post(
        "/api/v1/analyze",
        json={
            "question": "explicit user",
            "limit": 2,
            "username": "caller.bsky.social",
            "password": "caller-app-password",
        },
        headers={"X-CSRFToken": tok},
    )
    client.post(
        "/api/v1/analyze",
        json={"question": "anon opt-in", "limit": 2},
        headers={"X-CSRFToken": tok},
    )
    assert spy_fetcher.seen_credentials == [
        None,
        ("caller.bsky.social", "caller-app-password"),
        ("bot.bsky.social", "fallback-app-password"),
    ]
    assert "fallback-app-password" not in repr(cfg)


def test_sync_ui_mode_maps_domain_errors_and_empty_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sync_ui mode handles empty fallback creds, domain errors, and 0-post 404."""
    cfg, svc, spy_fetcher, client = _make_sync_ui_context(tmp_path)
    tok = extract_csrf_token(client.get("/").get_data(as_text=True))
    cfg.allow_operator_bluesky_fallback = True
    cfg.bluesky_app_password = ""
    client.post(
        "/api/v1/analyze",
        json={"question": "missing fallback pw", "limit": 2},
        headers={"X-CSRFToken": tok},
    )
    assert spy_fetcher.seen_credentials[-1] is None

    for exc, expected_code in (
        (ValidationError("bad"), 400),
        (AuthenticationError("auth"), 401),
        (ExternalServiceError("ext"), 502),
        (PrivacyBackendError("priv"), 422),
    ):

        def _raise_err(*_args: object, _e: Exception = exc, **_kwargs: object) -> None:
            raise _e

        monkeypatch.setattr(svc, "analyze_question", _raise_err)
        err_resp = client.post(
            "/api/v1/analyze",
            json={"question": "err probe", "limit": 2},
            headers={"X-CSRFToken": tok},
        )
        assert err_resp.status_code == expected_code

    monkeypatch.setattr(
        svc, "analyze_question", lambda *_a, **_kw: SimpleNamespace(post_count=0, privacy={})
    )
    empty_resp = client.post(
        "/api/v1/analyze",
        json={"question": "no posts", "limit": 2},
        headers={"X-CSRFToken": tok},
    )
    assert empty_resp.status_code == 404
