import base64
import concurrent.futures
import re
import time
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import FakeEmotionClassifier, FakePostFetcher, make_synthetic_head_spec

from zkml_emotion.cli import main as cli_main
from zkml_emotion.config import Settings
from zkml_emotion.domain.models import PostRecord
from zkml_emotion.ml.head import forward_head
from zkml_emotion.privacy.fhe_tenseal import FHEClientKeyring
from zkml_emotion.services.jobs import JobRunner
from zkml_emotion.services.pipeline import AnalysisService
from zkml_emotion.web import create_app


def _extract_csrf_token(html: str) -> str:
    match = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    assert match is not None, "CSRF meta token missing from index.html"
    return match.group(1)


def _build_offline_app(tmp_path: Path, backend: str = "plaintext", prepare: bool = True):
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
        privacy_backend=backend,  # type: ignore[arg-type]
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )
    svc = AnalysisService(settings=cfg, classifier=clf, fetcher=fetcher)
    if prepare:
        svc.prepare_backend(backend)  # type: ignore[arg-type]
    app = create_app(settings=cfg, service=svc)
    return app, svc, cfg


def test_app_security_headers_debug_off_and_csrf_enforced(tmp_path: Path) -> None:
    app, _, _ = _build_offline_app(tmp_path, backend="fhe", prepare=False)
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
    assert home.headers["Referrer-Policy"] == "no-referrer"

    no_csrf = client.post("/api/v1/analyze", json={"question": "ethereum zkml"})
    assert no_csrf.status_code == 400


def test_app_js_contains_no_unsafe_dom_html_sinks() -> None:
    app_js = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "zkml_emotion"
        / "web"
        / "static"
        / "js"
        / "app.js"
    ).read_text(encoding="utf-8")
    assert "innerHTML" not in app_js
    assert "outerHTML" not in app_js
    assert ".append(`" not in app_js
    assert "textContent" in app_js


def test_async_job_lifecycle_legacy_shims_and_auth_test(tmp_path: Path) -> None:
    app, svc, _ = _build_offline_app(tmp_path, backend="mock_zk", prepare=True)
    client = app.test_client()
    assert client.get("/health").status_code == 200

    csrf = _extract_csrf_token(client.get("/").get_data(as_text=True))
    headers = {"X-CSRFToken": csrf}

    queued = client.post(
        "/api/v1/analyze",
        json={"question": "ethereum zkml", "limit": 5, "privacy_backend": "mock_zk"},
        headers=headers,
    )
    assert queued.status_code == 202
    queued_json = queued.get_json()
    poll_url = queued_json["poll_url"]
    job_id = queued_json["job_id"]

    final = None
    for _ in range(40):
        resp = client.get(poll_url)
        assert resp.status_code == 200
        body = resp.get_json()
        if body["status"] in ("completed", "failed"):
            final = body
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "completed"
    res = final["result"]
    assert res["post_count"] == 3
    assert res["privacy"]["is_mock"] is True
    assert res["privacy"]["verified"] is False
    assert any("<img src=x onerror=alert(1)>" in post for post in res["sample_posts"])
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

    legacy_analyze = client.post(
        "/analyze",
        data={"question": "ethereum zkml"},
        headers=headers,
    )
    assert legacy_analyze.status_code == 200
    legacy_proof = client.post("/generate_proof", headers=headers)
    assert legacy_proof.status_code == 200
    assert legacy_proof.get_json()["is_verified"] is False
    assert legacy_proof.get_json()["is_mock"] is True

    auth_ok = client.post(
        "/api/v1/auth/test",
        json={"username": "alice.bsky.social", "password": "app-password-demo"},
        headers=headers,
    )
    assert auth_ok.status_code == 200
    svc._fetcher.valid_creds = False  # type: ignore[attr-defined]
    auth_bad = client.post(
        "/test_auth",
        data={"username": "alice.bsky.social", "password": "wrong-entry-value"},
        headers=headers,
    )
    assert auth_bad.status_code == 401


def test_split_client_fhe_endpoint_end_to_end(tmp_path: Path) -> None:
    app, svc, _ = _build_offline_app(tmp_path, backend="fhe", prepare=True)
    client = app.test_client()
    csrf = _extract_csrf_token(client.get("/").get_data(as_text=True))
    headers = {"X-CSRFToken": csrf}

    info = client.get("/api/v1/fhe/public-info")
    assert info.status_code == 200
    assert info.get_json()["input_dim"] == 256

    spec = svc.classifier.head_spec()
    keyring = FHEClientKeyring.generate(spec.architecture)
    features = np.full((1, spec.input_dim), 0.04, dtype=np.float32)
    enc_features = keyring.encrypt_features(features)

    resp = client.post(
        "/api/v1/fhe/classify",
        json={
            "public_context_b64": base64.b64encode(keyring.public_context_bytes()).decode("ascii"),
            "encrypted_features_b64": base64.b64encode(enc_features).decode("ascii"),
        },
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["evaluator_context_is_private"] is False
    enc_logits = base64.b64decode(body["encrypted_logits_b64"])
    dec_logits = keyring.decrypt_predictions(enc_logits, spec.output_dim)
    assert np.allclose(dec_logits, forward_head(spec, features), atol=1e-3)

    bad = client.post(
        "/api/v1/fhe/classify",
        json={
            "public_context_b64": base64.b64encode(keyring.secret_context_bytes()).decode("ascii"),
            "encrypted_features_b64": base64.b64encode(enc_features).decode("ascii"),
        },
        headers=headers,
    )
    assert bad.status_code == 400
    assert "traceback" not in bad.get_json()["error"].lower()
    assert "CKKS" not in bad.get_json()["error"]


def test_concurrent_fhe_jobs_isolate_temp_dirs_and_results(tmp_path: Path) -> None:
    app, svc, _ = _build_offline_app(tmp_path, backend="fhe", prepare=True)
    del app

    def run_one(idx: int):
        return svc.analyze_question(f"topic-{idx}", limit=3, backend_mode="fhe")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, range(10)))

    assert len(results) == 10
    assert [r.question for r in results] == [f"topic-{idx}" for idx in range(10)]
    assert all(r.privacy["verified"] is True and r.privacy["mode"] == "fhe" for r in results)


def test_cli_export_prepare_analyze_visualize_and_password_block(tmp_path: Path) -> None:
    _, svc, cfg = _build_offline_app(tmp_path, backend="fhe", prepare=False)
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

    runner = JobRunner(max_workers=1, max_queued=1)
    gate = concurrent.futures.Future()  # type: ignore[var-annotated]
    runner.submit(lambda _cb: gate.result(timeout=2) or {"ok": True})
    full_resp = create_app(settings=cfg, service=svc, job_runner=runner)
    fc = full_resp.test_client()
    tok = _extract_csrf_token(fc.get("/").get_data(as_text=True))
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


def test_cli_serve_does_not_eagerly_construct_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flask import Flask

    import zkml_emotion.cli as cli_mod

    constructed = 0
    seen_calls: list[tuple[str, int, bool]] = []

    class _FailIfConstructed:
        def __init__(self, *args, **kwargs):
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
