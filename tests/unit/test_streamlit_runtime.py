"""Unit tests for Streamlit runtime capability gating, validation, and isolation."""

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

from deploy.streamlit import runtime, validation
from tests.conftest import (
    FakeEmotionClassifier,
    FakePostFetcher,
    make_linear_head_spec,
    make_synthetic_head_spec,
)
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import PrivacyBackendError, ValidationError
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
_VALIDATION_PATH = (
    Path(__file__).resolve().parents[2] / "deploy" / "streamlit" / "validation.py"
)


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


def test_capability_gating_defaults_and_missing_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default disabled crypto flags and graceful missing secrets.toml handling."""
    for var in (
        "ZKML_STREAMLIT_ENABLE_FHE",
        "ZKML_STREAMLIT_ENABLE_ZKP",
        "ZKML_STREAMLIT_MAX_FHE_SAMPLES",
        "ZKML_STREAMLIT_MAX_ZKP_SAMPLES",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(validation, "st", SimpleNamespace(secrets={}))
    caps_default = runtime.get_capability_status()
    assert caps_default["plaintext"].enabled is True
    assert caps_default["fhe"].enabled is False
    assert caps_default["zkp"].enabled is False
    assert "ZKML_STREAMLIT_ENABLE_FHE=false" in caps_default["fhe"].reason
    assert "ZKML_STREAMLIT_ENABLE_ZKP=false" in caps_default["zkp"].reason

    class _BrokenSecrets:
        def __contains__(self, _key: object) -> bool:
            raise FileNotFoundError("secrets.toml missing")

    monkeypatch.setattr(validation, "st", SimpleNamespace(secrets=_BrokenSecrets()))
    assert runtime.get_capability_status()["plaintext"].enabled is True


def test_capability_gating_secrets_and_import_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify st.secrets fallback, env overrides, and static crypto import checks."""
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_FHE", raising=False)
    monkeypatch.delenv("ZKML_STREAMLIT_ENABLE_ZKP", raising=False)
    monkeypatch.delenv("ZKML_STREAMLIT_MAX_FHE_SAMPLES", raising=False)
    monkeypatch.setattr(validation, "_has_tenseal", lambda: True)
    monkeypatch.setattr(validation, "_has_ezkl", lambda: False)
    monkeypatch.setattr(
        validation,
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

    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "yes")
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "1")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", "2")
    monkeypatch.setattr(validation, "_has_tenseal", lambda: False)
    monkeypatch.setattr(validation, "_has_ezkl", lambda: False)

    caps_partial = runtime.get_capability_status()
    assert caps_partial["fhe"].enabled is False
    assert "unavailable" in caps_partial["fhe"].reason
    assert caps_partial["zkp"].enabled is False
    assert "unavailable" in caps_partial["zkp"].reason
    assert caps_partial["zkp"].max_samples == 2


def test_text_validation_rejects_empty_and_oversized_without_truncation(
    tmp_path: Path,
) -> None:
    """Verify text bounds raise ValidationError without silent truncation."""
    shared = _make_shared_runtime(tmp_path)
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


def test_text_validation_enforces_fhe_and_zkp_sample_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FHE and ZKP sample caps raise ValidationError on excess items."""
    shared = _make_shared_runtime(tmp_path)
    monkeypatch.setattr(validation, "_has_tenseal", lambda: True)
    monkeypatch.setattr(validation, "_has_ezkl", lambda: True)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_FHE", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_FHE_SAMPLES", "3")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", "1")
    caps = runtime.get_capability_status()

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


def test_bluesky_validation_rejects_bad_inputs(
    tmp_path: Path,
) -> None:
    """Verify Bluesky validation rejects blank, oversized, invalid limit, and partial creds."""
    shared = _make_shared_runtime(tmp_path)
    caps = runtime.get_capability_status()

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


class _CountingZkpBackend:
    """Deterministic ZKP backend stub tracking one-time prepare calls."""

    mode = "zkp"

    def __init__(self, *, prepared: bool = False) -> None:
        self.prepare_calls = 0
        self.prepared = prepared

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Mark backend prepared and increment counter."""
        del head_spec
        self.prepare_calls += 1
        self.prepared = True
        return BackendReadiness("zkp", "potion_8m", True, str(artifact_dir), "vk_digest")

    def is_prepared(self, head_spec: ClassificationHeadSpec, artifact_dir: Path) -> bool:
        """Return whether the stub backend has been prepared."""
        del head_spec, artifact_dir
        return self.prepared

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Return verified head logits with classification_head_only boundary."""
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


def test_bluesky_limit_capped_for_zkp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Bluesky fetch limit is capped to ZKP max_samples cleanly."""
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

    monkeypatch.setattr(validation, "_has_ezkl", lambda: True)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "true")
    monkeypatch.setenv("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", "1")
    caps = runtime.get_capability_status()
    shared_zkp = _make_shared_runtime(
        tmp_path,
        fetcher=_SpyFetcher(),
        backends={"zkp": _CountingZkpBackend(prepared=True)},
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


def test_zkp_prepare_lock_runs_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZKP prepares artifacts once behind the shared preparation lock."""
    backend = _CountingZkpBackend(prepared=False)
    shared = _make_shared_runtime(tmp_path, backends={"zkp": backend})
    monkeypatch.setattr(validation, "_has_ezkl", lambda: True)
    monkeypatch.setenv("ZKML_STREAMLIT_ENABLE_ZKP", "true")
    caps = runtime.get_capability_status()

    res1, _ = runtime.run_text_analysis(
        "First ZKP sample", mode="zkp", shared=shared, capabilities=caps
    )
    res2, _ = runtime.run_text_analysis(
        "Second ZKP sample", mode="zkp", shared=shared, capabilities=caps
    )
    assert backend.prepare_calls == 1
    assert res1.privacy["verified"] is True
    assert res2.privacy["metadata"]["proof_scope"] == "classification_head_only"


def test_concurrency_guard_fails_fast_when_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-flight inference semaphore raises RuntimeBusyError when contended."""
    shared = _make_shared_runtime(tmp_path)
    caps = runtime.get_capability_status()
    monkeypatch.setattr(runtime, "CONCURRENCY_TIMEOUT_SEC", 0.02)
    assert runtime._INFERENCE_SEMAPHORE.acquire(timeout=1.0) is True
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
    for file_path in (_APP_PATH, _RUNTIME_PATH, _VALIDATION_PATH):
        assert "unsafe_allow_html" not in file_path.read_text(encoding="utf-8")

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
    for sensitive in (xss_text, "xss-payload", query_text, secret_payload, "alice.bsky.social"):
        assert sensitive not in joined_logs

    with pytest.raises(PrivacyBackendError, match="ZKML_STREAMLIT_ENABLE_ZKP=false"):
        runtime.run_text_analysis("Test disabled ZKP", mode="zkp", shared=shared)
