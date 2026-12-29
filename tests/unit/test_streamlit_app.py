"""Offline AppTest UI tests for the Streamlit capability showcase."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from deploy.streamlit import runtime, validation
from tests.conftest import (
    FakeEmotionClassifier,
    FakePostFetcher,
    make_synthetic_head_spec,
)
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ExternalServiceError
from zkml_emotion.domain.models import PostRecord
from zkml_emotion.services.pipeline import AnalysisService

_APP_PATH = Path(__file__).resolve().parents[2] / "deploy" / "streamlit" / "app.py"


def _make_shared_runtime(
    tmp_path: Path,
    *,
    posts: list[PostRecord] | None = None,
    fetcher: object | None = None,
) -> runtime.SharedRuntime:
    """Create an offline SharedRuntime backed by deterministic fakes."""
    spec = make_synthetic_head_spec(tmp_path)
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
    )
    return runtime.SharedRuntime(service=service, zkp_prepare_lock=threading.Lock())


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


def test_apptest_analyse_text_single_and_empty_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Analyse text empty validation error and safe single-item rendering."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()

    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert any("non-empty" in err.value for err in at.error)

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
    expected_labels = ["Anger", "Disgust", "Fear", "Joy", "Neutral", "Sadness", "Surprise"]
    assert list(table_df.index) == expected_labels
    assert all(str(val).endswith("%") for val in table_df["Score (%)"])
    assert any("Telemetry:" in cap.value for cap in at.caption)


def test_apptest_analyse_text_multiline_and_oversized_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-line text splitting and oversized input validation errors."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()

    at.checkbox(key="split_lines_input").check().run()
    at.text_area(key="analyse_text_input").set_value("First line.\n\nSecond line.").run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert at.session_state["last_result"]["post_count"] == 2

    at.checkbox(key="split_lines_input").uncheck().run()
    at.text_area(key="analyse_text_input").set_value("x" * 1501).run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert any("1500 characters" in err.value for err in at.error)


def test_apptest_search_bluesky_with_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Bluesky search passes credentials ephemerally without storing them."""
    search_fetcher = FakePostFetcher(
        posts=[PostRecord(text="Live search zkML post", uri="at://s/1", source="search")]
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
    shared = _make_shared_runtime(tmp_path, fetcher=search_fetcher)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)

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


def test_apptest_search_bluesky_public_feed_fallback_and_zero_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify public_feed_fallback badge/warning and explicit 0-match warning."""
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


def test_apptest_bluesky_failure_keeps_analyse_text_usable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify upstream Bluesky errors do not substitute posts or break Analyse text."""
    failing_fetcher = SimpleNamespace(
        search=lambda *_a, **_kw: (_ for _ in ()).throw(ExternalServiceError("AppView 403")),
        verify_credentials=lambda *_a: False,
    )
    shared = _make_shared_runtime(tmp_path, fetcher=failing_fetcher)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()
    at.text_input(key="bluesky_query_input").set_value("privacy").run()
    at.button(key="submit_search_bluesky").click().run()
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert any(
        "No prerecorded posts were substituted" in err.value and "Analyse text" in err.value
        for err in at.error
    )

    at.text_area(key="analyse_text_input").set_value("Text analysis still works!").run()
    at.button(key="submit_analyse_text").click().run()
    assert not at.exception
    assert at.session_state["last_result"]["data_source"] == "user_text"
    assert at.session_state["last_result"]["post_count"] == 1


def test_apptest_bluesky_slider_mode_switch_plaintext_to_fhe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify switching from plaintext limit=10 to FHE max=3 never crashes st.slider."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(runtime, "get_shared_service", lambda: shared)
    monkeypatch.setattr(validation, "_has_tenseal", lambda: True)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_FHE_SAMPLES", "3")

    at = AppTest.from_file(str(_APP_PATH), default_timeout=90)
    at.run()
    assert not at.exception

    at.slider(key="bluesky_limit_slider_plaintext").set_value(10).run()
    assert not at.exception
    assert at.slider(key="bluesky_limit_slider_plaintext").value == 10

    at.radio(key="processing_mode_selector").set_value("fhe").run()
    assert not at.exception
    fhe_slider = at.slider(key="bluesky_limit_slider_fhe")
    assert fhe_slider.max == 3
    assert fhe_slider.value == 1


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
