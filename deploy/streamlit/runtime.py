"""Session-isolated Streamlit runtime wrapping AnalysisService and privacy modes."""

from __future__ import annotations

import gc
import importlib
import os
import resource
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"


def ensure_runtime_paths() -> tuple[Path, Path]:
    """Prepend repository root and src/ to sys.path and PYTHONPATH for spawn children."""
    for path_entry in (_SRC_DIR, _REPO_ROOT):
        entry_str = str(path_entry)
        if entry_str not in sys.path:
            sys.path.insert(0, entry_str)

    src_str = str(_SRC_DIR)
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [part for part in existing_pp.split(os.pathsep) if part]
    if src_str not in pp_parts:
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([src_str, *pp_parts]) if pp_parts else src_str
        )
    return _REPO_ROOT, _SRC_DIR


ensure_runtime_paths()

from zkml_emotion.config import Settings  # noqa: E402
from zkml_emotion.domain.exceptions import (  # noqa: E402
    PrivacyBackendError,
    ValidationError,
    ZkmlError,
)
from zkml_emotion.domain.models import (  # noqa: E402
    EMOTION_LABELS,
    AnalysisResult,
    ClassificationHeadSpec,
    PrivacyExecutionResult,
    PrivacyMode,
)
from zkml_emotion.logging_config import configure_logging  # noqa: E402
from zkml_emotion.services.pipeline import AnalysisService, result_to_dict  # noqa: E402

configure_logging()

ShowcaseMode = Literal["plaintext", "fhe", "zkp"]

MAX_TEXT_ITEM_CHARS = 1500
MAX_TEXT_TOTAL_CHARS = 2000
MAX_TEXT_ITEMS = 10
MAX_BLUESKY_QUERY_CHARS = 500
MAX_BLUESKY_LIMIT = 15
DEFAULT_PLAIN_BLUESKY_LIMIT = 5
DEFAULT_FHE_SAMPLES = 3
DEFAULT_ZKP_SAMPLES = 1
CONCURRENCY_TIMEOUT_SEC = 1.5

_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(value=1)

DATA_SOURCE_LABELS: dict[str, tuple[str, str]] = {
    "user_text": (
        "User-entered text",
        "Computed live from text entered in this session.",
    ),
    "bluesky_search": (
        "Bluesky Search (public.api.bsky.app)",
        "Computed live from posts returned by Bluesky searchPosts.",
    ),
    "bluesky_public_feed_fallback": (
        "Bluesky Public Feed Fallback (whats-hot, topic-filtered)",
        "Anonymous searchPosts was unavailable; posts came from Bluesky's public "
        "whats-hot feed filtered to your topic.",
    ),
}

MODE_DISPLAY_META: dict[ShowcaseMode, tuple[str, str]] = {
    "plaintext": (
        "Plaintext Baseline (unverified)",
        "Runs the pinned potion-base-8M encoder and polynomial MLP head directly in "
        "memory without encryption or zero-knowledge proofs.",
    ),
    "fhe": (
        "TenSEAL CKKS FHE (verified, session-isolated key)",
        "Encrypts 256-dim embeddings under a fresh per-request CKKS keyring; the public "
        "evaluator holds no secret key and cannot decrypt features or predictions.",
    ),
    "zkp": (
        "EZKL Halo2/KZG ZKP (verified, classification head only)",
        "Generates and verifies a Halo2/KZG proof for the 256->64->7 classification head "
        "only; text encoding into 256-dim features runs in plaintext.",
    ),
}


class RuntimeBusyError(ZkmlError):
    """Raised when the inference slot is occupied beyond the fast-fail wait budget."""


@dataclass(frozen=True, slots=True)
class CapabilityState:
    """Availability and boundary metadata for one showcase processing mode."""

    mode: ShowcaseMode
    label: str
    enabled: bool
    flag_enabled: bool
    library_available: bool
    max_samples: int
    reason: str
    boundary_note: str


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


def _read_config_value(name: str, default: str = "") -> str:
    """Read a setting from os.environ or optional st.secrets without failing if absent."""
    env_val = os.environ.get(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        return default
    return default


def _parse_truthy(raw: str) -> bool:
    """Return True when a configuration string represents an enabled boolean flag."""
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_bounded_int(raw: str, *, default: int, minimum: int, maximum: int) -> int:
    """Parse an integer setting clamped into [minimum, maximum], falling back to default."""
    try:
        parsed = int(raw.strip())
    except (ValueError, AttributeError):
        return default
    return max(minimum, min(maximum, parsed))


def _can_import(module_name: str) -> bool:
    """Return True iff module_name imports cleanly in the current Python runtime."""
    try:
        importlib.import_module(module_name)
    except Exception:
        return False
    return True


def get_max_fhe_samples() -> int:
    """Return configured per-request sample cap for FHE mode."""
    raw = _read_config_value("ZKML_STREAMLIT_MAX_FHE_SAMPLES", str(DEFAULT_FHE_SAMPLES))
    return _parse_bounded_int(
        raw, default=DEFAULT_FHE_SAMPLES, minimum=1, maximum=MAX_BLUESKY_LIMIT
    )


def get_max_zkp_samples() -> int:
    """Return configured per-request sample cap for ZKP mode."""
    raw = _read_config_value("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", str(DEFAULT_ZKP_SAMPLES))
    return _parse_bounded_int(raw, default=DEFAULT_ZKP_SAMPLES, minimum=1, maximum=8)


def get_capability_status() -> dict[ShowcaseMode, CapabilityState]:
    """Return live capability states for plaintext, fhe, and zkp modes."""
    fhe_flag = _parse_truthy(_read_config_value("ZKML_STREAMLIT_ENABLE_FHE", "false"))
    zkp_flag = _parse_truthy(_read_config_value("ZKML_STREAMLIT_ENABLE_ZKP", "false"))
    fhe_lib = _can_import("tenseal")
    zkp_lib = _can_import("ezkl")
    max_fhe = get_max_fhe_samples()
    max_zkp = get_max_zkp_samples()

    fhe_enabled = fhe_flag and fhe_lib
    zkp_enabled = zkp_flag and zkp_lib

    plain_label, plain_note = MODE_DISPLAY_META["plaintext"]
    fhe_label, fhe_note = MODE_DISPLAY_META["fhe"]
    zkp_label, zkp_note = MODE_DISPLAY_META["zkp"]

    fhe_reason = _format_mode_reason(
        enabled=fhe_enabled,
        flag_enabled=fhe_flag,
        lib_available=fhe_lib,
        env_var="ZKML_STREAMLIT_ENABLE_FHE",
        lib_name="TenSEAL",
        max_samples=max_fhe,
    )
    zkp_reason = _format_mode_reason(
        enabled=zkp_enabled,
        flag_enabled=zkp_flag,
        lib_available=zkp_lib,
        env_var="ZKML_STREAMLIT_ENABLE_ZKP",
        lib_name="EZKL",
        max_samples=max_zkp,
    )

    return {
        "plaintext": CapabilityState(
            mode="plaintext",
            label=plain_label,
            enabled=True,
            flag_enabled=True,
            library_available=True,
            max_samples=MAX_BLUESKY_LIMIT,
            reason="Enabled for all visitors (up to 15 Bluesky posts or 10 text items).",
            boundary_note=plain_note,
        ),
        "fhe": CapabilityState(
            mode="fhe",
            label=fhe_label,
            enabled=fhe_enabled,
            flag_enabled=fhe_flag,
            library_available=fhe_lib,
            max_samples=max_fhe,
            reason=fhe_reason,
            boundary_note=fhe_note,
        ),
        "zkp": CapabilityState(
            mode="zkp",
            label=zkp_label,
            enabled=zkp_enabled,
            flag_enabled=zkp_flag,
            library_available=zkp_lib,
            max_samples=max_zkp,
            reason=zkp_reason,
            boundary_note=zkp_note,
        ),
    }


def _format_mode_reason(
    *,
    enabled: bool,
    flag_enabled: bool,
    lib_available: bool,
    env_var: str,
    lib_name: str,
    max_samples: int,
) -> str:
    """Build an accurate status explanation for FHE or ZKP mode."""
    if enabled:
        return f"Enabled (capped at {max_samples} sample(s) per request)."
    if not lib_available:
        return f"{lib_name} is unavailable in this environment; plaintext remains available."
    if not flag_enabled:
        return (
            f"Disabled by configuration ({env_var}=false) until verified within host "
            "memory limits; plaintext remains available."
        )
    return "Disabled; plaintext remains available."


def _resolve_writable_runtime_dir() -> Path:
    """Return a writable runtime directory for ONNX and ZKP public artifacts."""
    configured = _read_config_value("ZKML_RUNTIME_DIR", "")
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


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB via VmHWM or getrusage."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except OSError:
            pass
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


def validate_mode_enabled(
    mode: ShowcaseMode,
    capabilities: dict[ShowcaseMode, CapabilityState] | None = None,
) -> CapabilityState:
    """Ensure the selected processing mode is valid and explicitly enabled."""
    caps = capabilities if capabilities is not None else get_capability_status()
    if mode not in caps:
        raise ValidationError(f"Unsupported processing mode: {mode}")
    state = caps[mode]
    if not state.enabled:
        raise PrivacyBackendError(state.reason)
    return state


def parse_user_texts(raw_text: str, *, split_lines: bool = False) -> list[str]:
    """Parse and validate visitor text input without silently truncating content."""
    if not isinstance(raw_text, str):
        raise ValidationError("Text input must be a string.")
    if split_lines:
        items = [line.strip() for line in raw_text.splitlines() if line.strip()]
    else:
        cleaned = raw_text.strip()
        items = [cleaned] if cleaned else []

    if not items:
        raise ValidationError("Enter non-empty text to analyse.")
    if len(items) > MAX_TEXT_ITEMS:
        raise ValidationError(
            f"At most {MAX_TEXT_ITEMS} text items are allowed per request (got {len(items)})."
        )

    total_chars = sum(len(item) for item in items)
    if total_chars > MAX_TEXT_TOTAL_CHARS:
        raise ValidationError(
            f"Combined text exceeds {MAX_TEXT_TOTAL_CHARS} characters (got {total_chars})."
        )
    for item in items:
        if len(item) > MAX_TEXT_ITEM_CHARS:
            raise ValidationError(
                f"Each text item must be at most {MAX_TEXT_ITEM_CHARS} characters "
                f"(got {len(item)})."
            )
    return items


def validate_text_items_for_mode(
    items: Sequence[str],
    mode: ShowcaseMode,
    cap_state: CapabilityState,
) -> list[str]:
    """Validate pre-split text items against character and per-mode sample bounds."""
    cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    if not cleaned:
        raise ValidationError("Enter at least one non-empty text item to analyse.")
    if len(cleaned) > MAX_TEXT_ITEMS:
        raise ValidationError(
            f"At most {MAX_TEXT_ITEMS} text items are allowed per request (got {len(cleaned)})."
        )
    total_chars = sum(len(item) for item in cleaned)
    if total_chars > MAX_TEXT_TOTAL_CHARS:
        raise ValidationError(
            f"Combined text exceeds {MAX_TEXT_TOTAL_CHARS} characters (got {total_chars})."
        )
    for item in cleaned:
        if len(item) > MAX_TEXT_ITEM_CHARS:
            raise ValidationError(
                f"Each text item must be at most {MAX_TEXT_ITEM_CHARS} characters "
                f"(got {len(item)})."
            )
    if mode in ("fhe", "zkp") and len(cleaned) > cap_state.max_samples:
        raise ValidationError(
            f"{mode.upper()} mode supports at most {cap_state.max_samples} sample(s) "
            f"per request (got {len(cleaned)})."
        )
    return cleaned


def validate_bluesky_inputs(
    query: str,
    limit: int,
    mode: ShowcaseMode,
    cap_state: CapabilityState,
    *,
    username: str = "",
    app_password: str = "",
) -> tuple[str, int, tuple[str, str] | None]:
    """Validate Bluesky query, bounded post limit, and optional credentials."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        raise ValidationError("Enter a Bluesky topic or question to search.")
    if len(cleaned_query) > MAX_BLUESKY_QUERY_CHARS:
        raise ValidationError(
            f"Bluesky query exceeds {MAX_BLUESKY_QUERY_CHARS} characters "
            f"(got {len(cleaned_query)})."
        )
    if limit < 1 or limit > MAX_BLUESKY_LIMIT:
        raise ValidationError(
            f"Bluesky post limit must be between 1 and {MAX_BLUESKY_LIMIT}."
        )
    effective_limit = min(limit, cap_state.max_samples)

    clean_user = username.strip()
    if bool(clean_user) != bool(app_password):
        raise ValidationError(
            "Provide both Bluesky handle and app password, or leave both fields blank."
        )
    credentials = (clean_user, app_password) if clean_user and app_password else None
    del mode
    return cleaned_query, effective_limit, credentials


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


def _ensure_zkp_prepared(shared: SharedRuntime) -> None:
    """Prepare EZKL public circuit and keys once per runtime behind zkp_prepare_lock."""
    with shared.zkp_prepare_lock:
        if not shared.service.is_backend_prepared("zkp"):
            shared.service.prepare_backend("zkp")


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
        custom_runner = None
        if mode == "fhe":
            custom_runner = _make_ephemeral_fhe_runner(runtime.service)
        elif mode == "zkp":
            _ensure_zkp_prepared(runtime)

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
        custom_runner = None
        if mode == "fhe":
            custom_runner = _make_ephemeral_fhe_runner(runtime.service)
        elif mode == "zkp":
            _ensure_zkp_prepared(runtime)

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
    is_mock = bool(privacy.get("is_mock", False))
    if is_mock:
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
    rows: list[dict[str, Any]] = []
    for label in EMOTION_LABELS:
        score = float(emotion_scores.get(label, 0.0))
        count = int(emotion_counts.get(label, 0))
        rows.append(
            {
                "Emotion": label.capitalize(),
                "label_key": label,
                "Percentage": round(score * 100.0, 1),
                "Dominant Count": count,
            }
        )
    return rows
