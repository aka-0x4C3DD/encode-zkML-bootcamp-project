"""Session-isolated Streamlit runtime wrapping AnalysisService and privacy modes."""

from __future__ import annotations

import gc
import resource
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

_STREAMLIT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STREAMLIT_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _entry in (_SRC_DIR, _REPO_ROOT):
    _entry_str = str(_entry)
    if _entry_str not in sys.path:
        sys.path.insert(0, _entry_str)

from deploy.streamlit.validation import (  # noqa: E402
    DATA_SOURCE_LABELS,
    DEFAULT_FHE_SAMPLES,
    DEFAULT_PLAIN_BLUESKY_LIMIT,
    DEFAULT_ZKP_SAMPLES,
    MAX_BLUESKY_LIMIT,
    MAX_BLUESKY_QUERY_CHARS,
    MAX_TEXT_ITEM_CHARS,
    MAX_TEXT_ITEMS,
    MAX_TEXT_TOTAL_CHARS,
    MODE_DISPLAY_META,
    CapabilityState,
    ShowcaseMode,
    ensure_runtime_paths,
    get_capability_status,
    get_max_fhe_samples,
    get_max_zkp_samples,
    parse_user_texts,
    read_config_value,
    validate_bluesky_inputs,
    validate_mode_enabled,
    validate_text_items_for_mode,
)
from zkml_emotion.config import Settings  # noqa: E402
from zkml_emotion.domain.exceptions import ZkmlError  # noqa: E402
from zkml_emotion.domain.models import (  # noqa: E402
    EMOTION_LABELS,
    AnalysisResult,
    ClassificationHeadSpec,
    PrivacyExecutionResult,
    PrivacyMode,
)
from zkml_emotion.logging_config import configure_logging  # noqa: E402
from zkml_emotion.services.pipeline import AnalysisService, result_to_dict  # noqa: E402

ensure_runtime_paths()
configure_logging()

CONCURRENCY_TIMEOUT_SEC = 1.5
_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(value=1)

__all__ = [
    "CONCURRENCY_TIMEOUT_SEC",
    "DATA_SOURCE_LABELS",
    "DEFAULT_FHE_SAMPLES",
    "DEFAULT_PLAIN_BLUESKY_LIMIT",
    "DEFAULT_ZKP_SAMPLES",
    "MAX_BLUESKY_LIMIT",
    "MAX_BLUESKY_QUERY_CHARS",
    "MAX_TEXT_ITEM_CHARS",
    "MAX_TEXT_ITEMS",
    "MAX_TEXT_TOTAL_CHARS",
    "MODE_DISPLAY_META",
    "CapabilityState",
    "RuntimeBusyError",
    "SharedRuntime",
    "ShowcaseMode",
    "TelemetrySnapshot",
    "build_score_rows",
    "describe_data_source",
    "describe_processing_mode",
    "ensure_runtime_paths",
    "get_capability_status",
    "get_max_fhe_samples",
    "get_max_zkp_samples",
    "get_peak_rss_mb",
    "get_shared_service",
    "parse_user_texts",
    "run_bluesky_analysis",
    "run_text_analysis",
    "serialize_session_outcome",
    "validate_bluesky_inputs",
    "validate_mode_enabled",
    "validate_text_items_for_mode",
]


class RuntimeBusyError(ZkmlError):
    """Raised when the inference slot is occupied beyond the fast-fail wait budget."""


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Per-request timing and peak memory telemetry without any user input data."""

    elapsed_ms: float
    peak_rss_mb: float
    backend_mode: PrivacyMode
    sample_count: int
    data_source: str
    privacy_boundary: str


@dataclass(frozen=True, slots=True)
class SharedRuntime:
    """Shared immutable service container cached across Streamlit sessions."""

    service: AnalysisService
    zkp_prepare_lock: threading.Lock


def _resolve_writable_runtime_dir() -> Path:
    """Return a writable runtime directory for ONNX and ZKP public artifacts."""
    configured = read_config_value("ZKML_RUNTIME_DIR", "")
    candidate = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / "zkml_streamlit_runtime"
    )
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate.resolve()


@st.cache_resource(show_spinner="Loading zkml-emotion model assets...")
def get_shared_service() -> SharedRuntime:
    """Return a process-wide cached AnalysisService and ZKP preparation lock."""
    runtime_dir = _resolve_writable_runtime_dir()
    settings = Settings(
        env="development",
        runtime_dir=runtime_dir,
        max_question_length=MAX_BLUESKY_QUERY_CHARS,
        max_post_limit=MAX_BLUESKY_LIMIT,
        allow_operator_bluesky_fallback=False,
    )
    service = AnalysisService(settings)
    return SharedRuntime(service=service, zkp_prepare_lock=threading.Lock())


def _read_proc_vmhwm_mb() -> float | None:
    """Read Linux VmHWM peak RSS in MiB when /proc/self/status is available."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        lines = status_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(float(parts[1]) / 1024.0, 2)
    return None


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB via VmHWM or getrusage."""
    proc_rss = _read_proc_vmhwm_mb()
    if proc_rss is not None:
        return proc_rss
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(ru_kb / divisor, 2)


@contextmanager
def _acquire_inference_slot(timeout_sec: float = CONCURRENCY_TIMEOUT_SEC) -> Iterator[None]:
    """Acquire the shared single-flight inference semaphore or fail fast."""
    acquired = _INFERENCE_SEMAPHORE.acquire(timeout=timeout_sec)
    if not acquired:
        raise RuntimeBusyError(
            "Another inference request is currently running; please retry in a few seconds."
        )
    try:
        yield
    finally:
        _INFERENCE_SEMAPHORE.release()


def _make_ephemeral_fhe_runner(service: AnalysisService) -> Any:
    """Create a per-request split-client FHE runner that destroys its keyring on exit."""

    def _run_ephemeral_fhe(
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
    ) -> PrivacyExecutionResult:
        from zkml_emotion.privacy.fhe_tenseal import FHEClientKeyring

        start = time.perf_counter()
        keyring = FHEClientKeyring.generate(head_spec.architecture)
        try:
            pub_bytes = keyring.public_context_bytes()
            enc_features = keyring.encrypt_features(features)
            enc_logits = service.evaluate_split_client_fhe(pub_bytes, enc_features)
            logits = keyring.decrypt_predictions(enc_logits, head_spec.output_dim)
            return PrivacyExecutionResult(
                logits=logits,
                mode="fhe",
                verified=True,
                is_mock=False,
                privacy_boundary="ephemeral_session_split_client_fhe",
                execution_ms=round((time.perf_counter() - start) * 1000.0, 2),
                artifacts_digest=head_spec.manifest_sha256,
                metadata={
                    "sample_count": int(features.shape[0]),
                    "architecture": head_spec.architecture,
                    "evaluator_context_is_private": False,
                    "ephemeral_session_key": True,
                },
            )
        finally:
            del keyring
            gc.collect()

    return _run_ephemeral_fhe


def _prepare_runner_for_mode(runtime: SharedRuntime, mode: ShowcaseMode) -> Any:
    """Prepare ZKP public artifacts or construct an ephemeral FHE runner for mode."""
    if mode == "fhe":
        return _make_ephemeral_fhe_runner(runtime.service)
    if mode == "zkp":
        with runtime.zkp_prepare_lock:
            if not runtime.service.is_backend_prepared("zkp"):
                runtime.service.prepare_backend("zkp")
    return None


def _build_telemetry(result: AnalysisResult, started_at: float) -> TelemetrySnapshot:
    """Construct a sanitized TelemetrySnapshot from completed analysis results."""
    privacy = result.privacy if isinstance(result.privacy, dict) else {}
    return TelemetrySnapshot(
        elapsed_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
        peak_rss_mb=get_peak_rss_mb(),
        backend_mode=privacy.get("mode", "plaintext"),
        sample_count=result.post_count,
        data_source=result.data_source,
        privacy_boundary=str(privacy.get("privacy_boundary", "none")),
    )


def run_text_analysis(
    raw_text: str | Sequence[str],
    *,
    mode: ShowcaseMode = "plaintext",
    split_lines: bool = False,
    shared: SharedRuntime | None = None,
    capabilities: dict[ShowcaseMode, CapabilityState] | None = None,
) -> tuple[AnalysisResult, TelemetrySnapshot]:
    """Execute validated visitor text analysis through AnalysisService."""
    cap_state = validate_mode_enabled(mode, capabilities)
    items = (
        parse_user_texts(raw_text, split_lines=split_lines)
        if isinstance(raw_text, str)
        else list(raw_text)
    )
    validated_items = validate_text_items_for_mode(items, mode, cap_state)
    runtime = shared if shared is not None else get_shared_service()

    started = time.perf_counter()
    with _acquire_inference_slot():
        custom_runner = _prepare_runner_for_mode(runtime, mode)
        result = runtime.service.analyze_texts(
            validated_items,
            backend_mode=mode,
            question_label="Visitor text analysis",
            max_text_length=MAX_TEXT_ITEM_CHARS,
            custom_privacy_runner=custom_runner,
        )
    return result, _build_telemetry(result, started)


def run_bluesky_analysis(
    query: str,
    *,
    limit: int = DEFAULT_PLAIN_BLUESKY_LIMIT,
    mode: ShowcaseMode = "plaintext",
    username: str = "",
    app_password: str = "",
    shared: SharedRuntime | None = None,
    capabilities: dict[ShowcaseMode, CapabilityState] | None = None,
) -> tuple[AnalysisResult, TelemetrySnapshot]:
    """Execute validated Bluesky topic analysis through AnalysisService."""
    cap_state = validate_mode_enabled(mode, capabilities)
    cleaned_query, effective_limit, credentials = validate_bluesky_inputs(
        query,
        limit,
        mode,
        cap_state,
        username=username,
        app_password=app_password,
    )
    runtime = shared if shared is not None else get_shared_service()

    started = time.perf_counter()
    with _acquire_inference_slot():
        custom_runner = _prepare_runner_for_mode(runtime, mode)
        result = runtime.service.analyze_question(
            cleaned_query,
            limit=effective_limit,
            backend_mode=mode,
            credentials=credentials,
            custom_privacy_runner=custom_runner,
        )
    return result, _build_telemetry(result, started)


def serialize_session_outcome(
    result: AnalysisResult,
    telemetry: TelemetrySnapshot,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serialize result and telemetry into plain dictionaries for st.session_state."""
    payload = result_to_dict(result)
    telemetry_dict = {
        "elapsed_ms": telemetry.elapsed_ms,
        "peak_rss_mb": telemetry.peak_rss_mb,
        "backend_mode": telemetry.backend_mode,
        "sample_count": telemetry.sample_count,
        "data_source": telemetry.data_source,
        "privacy_boundary": telemetry.privacy_boundary,
    }
    return payload, telemetry_dict


def describe_data_source(data_source: str) -> tuple[str, str]:
    """Return human-readable badge title and explanation for AnalysisResult.data_source."""
    return DATA_SOURCE_LABELS.get(
        data_source,
        ("Unknown source", "Source metadata could not be verified."),
    )


def describe_processing_mode(privacy: dict[str, Any]) -> tuple[str, str]:
    """Return honest mode badge and boundary description from result privacy metadata."""
    mode = str(privacy.get("mode", "plaintext"))
    verified = bool(privacy.get("verified", False))
    if bool(privacy.get("is_mock", False)):
        return (
            "Mock Mode (simulated, not cryptographic)",
            "Simulated output only; no real encryption or proof verification.",
        )
    if mode == "fhe" and verified:
        return MODE_DISPLAY_META["fhe"]
    if mode == "zkp" and verified:
        return MODE_DISPLAY_META["zkp"]
    if mode in ("fhe", "zkp"):
        return (
            f"{mode.upper()} (unverified)",
            "Cryptographic verification did not succeed; treat output as unverified.",
        )
    return MODE_DISPLAY_META["plaintext"]


def build_score_rows(
    emotion_scores: dict[str, float],
    emotion_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Build canonical 7-emotion table rows sorted cleanly for charts and screen readers."""
    return [
        {
            "Emotion": label.capitalize(),
            "label_key": label,
            "Percentage": round(float(emotion_scores.get(label, 0.0)) * 100.0, 1),
            "Dominant Count": int(emotion_counts.get(label, 0)),
        }
        for label in EMOTION_LABELS
    ]
