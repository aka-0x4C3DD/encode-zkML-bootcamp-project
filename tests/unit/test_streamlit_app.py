"""Offline AppTest and runtime unit tests for the Streamlit capability showcase."""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from deploy.streamlit import runtime
from tests.conftest import (
    FakeEmotionClassifier,
    FakePostFetcher,
    make_linear_head_spec,
    make_synthetic_head_spec,
)
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import (
    ExternalServiceError,
    PrivacyBackendError,
    ValidationError,
)
from zkml_emotion.domain.models import (
    BackendReadiness,
    ClassificationHeadSpec,
    PostRecord,
    PrivacyExecutionResult,
)
from zkml_emotion.ml.head import forward_head
from zkml_emotion.services.pipeline import AnalysisService

_APP_PATH = Path(__file__).resolve().parents[2] / "deploy" / "streamlit" / "app.py"
_RUNTIME_PATH = Path(__file__).resolve().parents[2] / "deploy" / "streamlit" / "runtime.py"


def _make_shared_runtime(
    tmp_path: Path,
    *,
    posts: list[PostRecord] | None = None,
    fetcher: object | None = None,
    backends: dict[Any, Any] | None = None,
    linear_fhe: bool = False,
) -> runtime.SharedRuntime:
    """Create an offline SharedRuntime backed by deterministic fakes."""
    spec = (
        make_linear_head_spec("distilroberta_hartmann", input_dim=16)
        if linear_fhe
        else make_synthetic_head_spec(tmp_path)
    )
    clf = FakeEmotionClassifier(spec)
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "runtime",
        privacy_backend="plaintext",
        max_question_length=runtime.MAX_BLUESKY_QUERY_CHARS,
        max_post_limit=runtime.MAX_BLUESKY_LIMIT,
        allow_operator_bluesky_fallback=False,
        rate_limit_enabled=False,
        min_similarity=-1.0,
    )
    active_fetcher = fetcher if fetcher is not None else FakePostFetcher(posts=posts)
    service = AnalysisService(
        settings=cfg,
        classifier=clf,
        fetcher=active_fetcher,  # type: ignore[arg-type]
        backends=backends,
    )
    return runtime.SharedRuntime(service=service, zkp_prepare_lock=threading.Lock())


def test_ensure_runtime_paths_populates_sys_path_and_pythonpath() -> None:
    """Verify ensure_runtime_paths registers src/ and repo root for spawn subprocesses."""
    repo_root, src_dir = runtime.ensure_runtime_paths()
    assert str(src_dir) in sys.path
    assert str(repo_root) in sys.path
    assert str(src_dir) in os.environ.get("PYTHONPATH", "").split(os.pathsep)


def test_capability_gating_defaults_flags_imports_and_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify capability gating handles defaults, flags, import errors, and st.secrets."""
    for var in (
        "ZKML_STREAMLIT_ENABLE_FHE",
        "ZKML_STREAMLIT_ENABLE_ZKP",
        "ZKML_STREAMLIT_MAX_FHE_SAMPLES",
        "ZKML_STREAMLIT_MAX_ZKP_SAMPLES",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(runtime, "st", SimpleNamespace(secrets={}))
    caps_default = runtime.get_capability_status()
    assert caps_default["plaintext"].enabled is True
    assert caps_default["fhe"].enabled is False
    assert caps_default["zkp"].enabled is False
    assert "ZKML_STREAMLIT_ENABLE_FHE=false" in caps_default["fhe"].reason
    assert "ZKML_STREAMLIT_ENABLE_ZKP=false" in caps_default["zkp"].reason

    # Missing secrets.toml exception never crashes capability lookup
    class _BrokenSecrets:
        def __contains__(self, _key: object) -> bool:
            raise FileNotFoundError("secrets.toml missing")

    monkeypatch.setattr(runtime, "st", SimpleNamespace(secrets=_BrokenSecrets()))
    assert runtime.get_capability_status()["plaintext"].enabled is True

    # Secrets fallback works when env var unset
    monkeypatch.setattr(
        runtime,
        "st",
        SimpleNamespace(
            secrets={
                "ZKML_STREAMLIT_ENABLE_FHE": "true",
                "ZKML_STREAMLIT_MAX_FHE_SAMPLES": "2",
            }
        ),
    )
    caps_secrets = runtime.get_capability_status()
    assert caps_secrets["fhe"].enabled is True
    assert caps_secrets["fhe"].max_samples == 2

    # Env vars override and import failures disable only the failing library
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "yes")
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "1")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", "2")
    real_import = runtime.importlib.import_module

    def _fail_ezkl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "ezkl":
            raise ImportError("ezkl missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(runtime.importlib, "import_module", _fail_ezkl)
    caps_partial = runtime.get_capability_status()
    assert caps_partial["fhe"].enabled is True
    assert caps_partial["zkp"].enabled is False
    assert "unavailable" in caps_partial["zkp"].reason
    assert caps_partial["zkp"].max_samples == 2


def test_input_validation_and_never_truncating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict bounds raise ValidationError without silent truncation."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_FHE_SAMPLES", "3")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", "1")
    caps = runtime.get_capability_status()

    with pytest.raises(ValidationError, match="non-empty"):
        runtime.run_text_analysis("   \n ", mode="plaintext", shared=shared, capabilities=caps)

    with pytest.raises(ValidationError, match="1500 characters"):
        runtime.run_text_analysis("a" * 1501, mode="plaintext", shared=shared, capabilities=caps)

    with pytest.raises(ValidationError, match="2000 characters"):
        runtime.run_text_analysis(
            f"{'a' * 1100}\n{'b' * 950}",
            mode="plaintext",
            split_lines=True,
            shared=shared,
            capabilities=caps,
        )

    with pytest.raises(ValidationError, match="At most 10 text items"):
        runtime.run_text_analysis(
            "\n".join(f"item {idx}" for idx in range(11)),
            mode="plaintext",
            split_lines=True,
            shared=shared,
            capabilities=caps,
        )

    with pytest.raises(ValidationError, match="FHE mode supports at most 3"):
        runtime.run_text_analysis(
            ["one", "two", "three", "four"],
            mode="fhe",
            shared=shared,
            capabilities=caps,
        )

    with pytest.raises(ValidationError, match="ZKP mode supports at most 1"):
        runtime.run_text_analysis(
            ["one", "two"],
            mode="zkp",
            shared=shared,
            capabilities=caps,
        )

    with pytest.raises(ValidationError, match="topic or question"):
        runtime.run_bluesky_analysis("   ", mode="plaintext", shared=shared, capabilities=caps)

    with pytest.raises(ValidationError, match="500 characters"):
        runtime.run_bluesky_analysis("x" * 501, mode="plaintext", shared=shared, capabilities=caps)

    with pytest.raises(ValidationError, match="between 1 and 15"):
        runtime.run_bluesky_analysis(
            "privacy", limit=16, mode="plaintext", shared=shared, capabilities=caps
        )

    with pytest.raises(ValidationError, match="both Bluesky handle and app password"):
        runtime.run_bluesky_analysis(
            "privacy",
            limit=2,
            mode="plaintext",
            username="alice.bsky.social",
            app_password="",
            shared=shared,
            capabilities=caps,
        )

    # Bluesky limit is capped to mode cap (1 for ZKP) without failing
    seen_limits: list[int] = []

    class _SpyFetcher(FakePostFetcher):
        def search(
            self,
            query_plan: Any,
            limit: int = 20,
            credentials: Any = None,
        ) -> list[PostRecord]:
            seen_limits.append(limit)
            return super().search(query_plan, limit=limit, credentials=credentials)

    class _StubZkpBackend:
        mode = "zkp"

        def prepare(
            self,
            head_spec: ClassificationHeadSpec,
            artifact_dir: Path,
        ) -> BackendReadiness:
            return BackendReadiness("zkp", "potion_8m", True, str(artifact_dir), "sha")

        def is_prepared(self, head_spec: ClassificationHeadSpec, artifact_dir: Path) -> bool:
            return True

        def execute(
            self,
            features: np.ndarray,
            head_spec: ClassificationHeadSpec,
            artifact_dir: Path,
            job_dir: Path,
        ) -> PrivacyExecutionResult:
            del artifact_dir, job_dir
            return PrivacyExecutionResult(
                logits=forward_head(head_spec, features),
                mode="zkp",
                verified=True,
                is_mock=False,
                privacy_boundary="verifiable_head_zkp",
                execution_ms=1.0,
                artifacts_digest="vk_sha",
            )

    shared_zkp = _make_shared_runtime(
        tmp_path / "zkp_cap",
        fetcher=_SpyFetcher(),
        backends={"zkp": _StubZkpBackend()},
    )
    res_zkp, _ = runtime.run_bluesky_analysis(
        "zkml", limit=5, mode="zkp", shared=shared_zkp, capabilities=caps
    )
    assert seen_limits == [1]
    assert res_zkp.post_count == 1
    assert res_zkp.privacy["verified"] is True


def test_ephemeral_fhe_runner_isolates_keys_and_evaluates_publicly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ephemeral split-client FHE uses public context only and verifies output."""
    shared = _make_shared_runtime(tmp_path, linear_fhe=True)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "true")
    caps = runtime.get_capability_status()

    seen_public_checks: list[bool] = []
    orig_eval = shared.service.evaluate_split_client_fhe

    def _spy_eval(pub_bytes: bytes, enc_payload: bytes) -> bytes:
        import tenseal as ts

        ctx = ts.context_from(pub_bytes)
        seen_public_checks.append(bool(ctx.is_private()))
        return orig_eval(pub_bytes, enc_payload)

    monkeypatch.setattr(shared.service, "evaluate_split_client_fhe", _spy_eval)

    result, telemetry = runtime.run_text_analysis(
        "Private homomorphic evaluation check!",
        mode="fhe",
        shared=shared,
        capabilities=caps,
    )
    assert seen_public_checks == [False]
    assert result.data_source == "user_text"
    assert result.privacy["mode"] == "fhe"
    assert result.privacy["verified"] is True
    assert result.privacy["is_mock"] is False
    assert result.privacy["privacy_boundary"] == "ephemeral_session_split_client_fhe"
    assert result.privacy["metadata"]["evaluator_context_is_private"] is False
    assert result.privacy["metadata"]["ephemeral_session_key"] is True
    assert telemetry.backend_mode == "fhe"
    assert telemetry.elapsed_ms > 0
    assert telemetry.peak_rss_mb > 0


def test_zkp_prepare_lock_and_concurrency_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZKP prepares once behind lock and concurrency guard fails fast when busy."""
    prepare_calls = 0
    prepared = False

    class _CountingZkpBackend:
        mode = "zkp"

        def prepare(
            self,
            head_spec: ClassificationHeadSpec,
            artifact_dir: Path,
        ) -> BackendReadiness:
            nonlocal prepare_calls, prepared
            prepare_calls += 1
            prepared = True
            return BackendReadiness("zkp", "potion_8m", True, str(artifact_dir), "vk_digest")

        def is_prepared(self, head_spec: ClassificationHeadSpec, artifact_dir: Path) -> bool:
            del head_spec, artifact_dir
            return prepared

        def execute(
            self,
            features: np.ndarray,
            head_spec: ClassificationHeadSpec,
            artifact_dir: Path,
            job_dir: Path,
        ) -> PrivacyExecutionResult:
            del artifact_dir, job_dir
            return PrivacyExecutionResult(
                logits=forward_head(head_spec, features),
                mode="zkp",
                verified=True,
                is_mock=False,
                privacy_boundary="verifiable_head_zkp",
                execution_ms=2.0,
                artifacts_digest="vk_digest",
                metadata={"proof_scope": "classification_head_only"},
            )

    shared = _make_shared_runtime(tmp_path, backends={"zkp": _CountingZkpBackend()})
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "true")
    caps = runtime.get_capability_status()

    res1, _ = runtime.run_text_analysis(
        "First ZKP sample", mode="zkp", shared=shared, capabilities=caps
    )
    res2, _ = runtime.run_text_analysis(
        "Second ZKP sample", mode="zkp", shared=shared, capabilities=caps
    )
    assert prepare_calls == 1
    assert res1.privacy["verified"] is True
    assert res2.privacy["metadata"]["proof_scope"] == "classification_head_only"

    # Concurrency guard fast-fail
    monkeypatch.setattr(runtime, "CONCURRENCY_TIMEOUT_SEC", 0.02)
    acquired = runtime._INFERENCE_SEMAPHORE.acquire(timeout=1.0)
    assert acquired is True
    try:
        with pytest.raises(runtime.RuntimeBusyError, match="currently running"):
            runtime.run_text_analysis(
                "Busy test", mode="plaintext", shared=shared, capabilities=caps
            )
    finally:
        runtime._INFERENCE_SEMAPHORE.release()


def test_xss_guard_and_zero_user_text_or_secret_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify no unsafe_allow_html usage and zero logging of text, queries, or passwords."""
    assert "unsafe_allow_html" not in _APP_PATH.read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in _RUNTIME_PATH.read_text(encoding="utf-8")

    shared = _make_shared_runtime(tmp_path)
    secret_payload = "sk_super_secret_app_password_987"
    xss_text = "<script>alert('xss-payload')</script> private-user-text-token"
    query_text = "sensitive_user_query_marker"

    with caplog.at_level(logging.DEBUG):
        runtime.run_text_analysis(xss_text, mode="plaintext", shared=shared)
        runtime.run_bluesky_analysis(
            query_text,
            limit=1,
            mode="plaintext",
            username="alice.bsky.social",
            app_password=secret_payload,
            shared=shared,
        )

    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert xss_text not in joined_logs
    assert "xss-payload" not in joined_logs
    assert query_text not in joined_logs
    assert secret_payload not in joined_logs
    assert "alice.bsky.social" not in joined_logs


def test_apptest_initial_render_and_sample_hint_does_not_auto_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify initial render, disabled crypto badges, and explicit sample-hint population."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_FHE", raising=False)
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_ZKP", raising=False)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()
    assert not at.exception
    assert at.session_state["last_result"] is None

    radio = at.radio(key="processing_mode_selector")
    assert radio.value == "plaintext"
    assert len(radio.options) == 3
    assert "[Available]" in radio.options[0]
    assert "[Disabled]" in radio.options[1]
    assert "[Disabled]" in radio.options[2]

    at.button(key="hint_joyful_launch").click().run()
    assert not at.exception
    assert "privacy-preserving emotion classifier" in at.session_state["analyse_text_input"]
    assert at.session_state["last_result"] is None


def test_apptest_analyse_text_and_multiline_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Analyse text single/multi-line workflows, telemetry, and validation errors."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()

    # Empty submission produces clear validation error
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert any("non-empty" in err.value for err in at.error)

    # Single text submission with HTML characters renders safely
    at.text_area(key="analyse_text_input").set_value(
        "<img src=x onerror=alert(1)> Happy zkML progress!"
    ).run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert not at.error
    result = at.session_state["last_result"]
    assert result["data_source"] == "user_text"
    assert result["post_count"] == 1
    assert result["privacy"]["mode"] == "plaintext"
    assert result["privacy"]["verified"] is False
    assert any("User-entered text" in md.value for md in at.markdown)
    assert any("Plaintext Baseline (unverified)" in md.value for md in at.markdown)
    assert len(at.table) == 1
    table_df = at.table[0].value
    assert list(table_df.index) == [
        "Anger",
        "Disgust",
        "Fear",
        "Joy",
        "Neutral",
        "Sadness",
        "Surprise",
    ]
    assert all(str(val).endswith("%") for val in table_df["Score (%)"])
    assert any("Telemetry:" in cap.value for cap in at.caption)

    # Multi-line split mode
    at.checkbox(key="split_lines_input").check().run()
    at.text_area(key="analyse_text_input").set_value("First line.\n\nSecond line.").run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert at.session_state["last_result"]["post_count"] == 2

    # Oversized text produces validation error without truncating
    at.checkbox(key="split_lines_input").uncheck().run()
    at.text_area(key="analyse_text_input").set_value("x" * 1501).run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert any("1500 characters" in err.value for err in at.error)


def test_apptest_search_bluesky_search_fallback_zero_match_and_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Bluesky search, public_feed_fallback badge, 0-match, and failure recovery."""
    # 1. Search path with credentials
    search_fetcher = FakePostFetcher(
        posts=[
            PostRecord(text="Live search zkML post", uri="at://s/1", source="search"),
        ]
    )
    seen_creds: list[tuple[str, str] | None] = []
    orig_search = search_fetcher.search

    def _capture_search(
        plan: Any,
        limit: int = 20,
        credentials: tuple[str, str] | None = None,
    ) -> list[PostRecord]:
        seen_creds.append(credentials)
        return orig_search(plan, limit=limit, credentials=credentials)

    search_fetcher.search = _capture_search  # type: ignore[method-assign]
    shared_search = _make_shared_runtime(tmp_path / "bs_search", fetcher=search_fetcher)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared_search)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()
    at.text_input(key="bluesky_query_input").set_value("zero knowledge proofs").run()
    at.text_input(key="bsky_username").set_value("alice.bsky.social").run()
    at.text_input(key="bsky_app_password").set_value("secret-pass").run()
    at.button(key="submit_search_bluesky").click().run()
    assert not at.exception
    assert seen_creds == [("alice.bsky.social", "secret-pass")]
    assert at.session_state["last_result"]["data_source"] == "bluesky_search"
    assert "secret-pass" not in str(at.session_state["last_result"])
    assert any("Bluesky Search (public.api.bsky.app)" in md.value for md in at.markdown)

    # 2. Public feed fallback distinction
    shared_fb = _make_shared_runtime(
        tmp_path / "bs_fb",
        posts=[
            PostRecord(
                text="Fallback whats-hot topic post",
                uri="at://fb/1",
                source="public_feed_fallback",
            )
        ],
    )
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared_fb)
    at_fb = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at_fb.run()
    at_fb.text_input(key="bluesky_query_input").set_value("zero knowledge proofs").run()
    at_fb.button(key="submit_search_bluesky").click().run()
    assert not at_fb.exception
    assert at_fb.session_state["last_result"]["data_source"] == "bluesky_public_feed_fallback"
    assert any(
        "Bluesky Public Feed Fallback (whats-hot, topic-filtered)" in md.value
        for md in at_fb.markdown
    )
    assert any("whats-hot" in w.value for w in at_fb.warning)

    # 3. Zero matches warning
    empty_fetcher = FakePostFetcher(posts=[])
    empty_fetcher.posts = []
    shared_empty = _make_shared_runtime(tmp_path / "bs_empty", fetcher=empty_fetcher)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared_empty)
    at_empty = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at_empty.run()
    at_empty.text_input(key="bluesky_query_input").set_value("obscure topic").run()
    at_empty.button(key="submit_search_bluesky").click().run()
    assert not at_empty.exception
    assert at_empty.session_state["last_result"]["post_count"] == 0
    assert any("No matching Bluesky posts were found" in w.value for w in at_empty.warning)

    # 4. Upstream failure keeps "Analyse text" usable and never substitutes recorded posts
    failing_fetcher = SimpleNamespace(
        search=lambda *_a, **_kw: (_ for _ in ()).throw(ExternalServiceError("AppView 403")),
        verify_credentials=lambda *_a: False,
    )
    shared_fail = _make_shared_runtime(tmp_path / "bs_fail", fetcher=failing_fetcher)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared_fail)
    at_fail = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at_fail.run()
    at_fail.text_input(key="bluesky_query_input").set_value("privacy").run()
    at_fail.button(key="submit_search_bluesky").click().run()
    assert not at_fail.exception
    assert at_fail.session_state["last_result"] is None
    assert any(
        "No prerecorded posts were substituted" in err.value
        and "Analyse text" in err.value
        for err in at_fail.error
    )

    at_fail.text_area(key="analyse_text_input").set_value("Text analysis still works!").run()
    at_fail.button(key="submit_analyse_text").click().run()
    assert not at_fail.exception
    assert at_fail.session_state["last_result"]["data_source"] == "user_text"
    assert at_fail.session_state["last_result"]["post_count"] == 1


def test_apptest_disabled_mode_never_falls_back_to_plaintext_or_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify selecting a disabled mode fails explicitly without silent fallback."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_FHE", raising=False)
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_ZKP", raising=False)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()
    at.radio(key="processing_mode_selector").set_value("fhe").run()
    at.text_area(key="analyse_text_input").set_value("Test disabled FHE").run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert any("ZKML_STREAMLIT_ENABLE_FHE=false" in err.value for err in at.error)

    # Also verify runtime rejects disabled ZKP without running backend
    with pytest.raises(PrivacyBackendError, match="ZKML_STREAMLIT_ENABLE_ZKP=false"):
        runtime.run_text_analysis("Test disabled ZKP", mode="zkp", shared=shared)
