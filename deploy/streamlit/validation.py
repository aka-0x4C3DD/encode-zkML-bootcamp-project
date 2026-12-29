"""Capability gating and strict input validation for the Streamlit showcase."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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

from zkml_emotion.domain.exceptions import (  # noqa: E402
    PrivacyBackendError,
    ValidationError,
)

ShowcaseMode = Literal["plaintext", "fhe", "zkp"]

MAX_TEXT_ITEM_CHARS = 1500
MAX_TEXT_TOTAL_CHARS = 2000
MAX_TEXT_ITEMS = 10
MAX_BLUESKY_QUERY_CHARS = 500
MAX_BLUESKY_LIMIT = 15
DEFAULT_PLAIN_BLUESKY_LIMIT = 5
DEFAULT_FHE_SAMPLES = 3
DEFAULT_ZKP_SAMPLES = 1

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


def read_config_value(name: str, default: str = "") -> str:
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


def _has_tenseal() -> bool:
    """Return True iff tenseal imports cleanly in the current Python runtime."""
    try:
        import tenseal
    except Exception:
        return False
    return tenseal is not None


def _has_ezkl() -> bool:
    """Return True iff ezkl imports cleanly in the current Python runtime."""
    try:
        import ezkl
    except Exception:
        return False
    return ezkl is not None


def get_max_fhe_samples() -> int:
    """Return configured per-request sample cap for FHE mode."""
    raw = read_config_value("ZKML_STREAMLIT_MAX_FHE_SAMPLES", str(DEFAULT_FHE_SAMPLES))
    return _parse_bounded_int(
        raw, default=DEFAULT_FHE_SAMPLES, minimum=1, maximum=MAX_BLUESKY_LIMIT
    )


def get_max_zkp_samples() -> int:
    """Return configured per-request sample cap for ZKP mode."""
    raw = read_config_value("ZKML_STREAMLIT_MAX_ZKP_SAMPLES", str(DEFAULT_ZKP_SAMPLES))
    return _parse_bounded_int(raw, default=DEFAULT_ZKP_SAMPLES, minimum=1, maximum=8)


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


def _build_crypto_capability(
    mode: Literal["fhe", "zkp"],
    *,
    env_var: str,
    lib_name: str,
    lib_available: bool,
    max_samples: int,
) -> CapabilityState:
    """Construct CapabilityState for an optional cryptographic processing mode."""
    flag_enabled = _parse_truthy(read_config_value(env_var, "false"))
    enabled = flag_enabled and lib_available
    label, boundary_note = MODE_DISPLAY_META[mode]
    reason = _format_mode_reason(
        enabled=enabled,
        flag_enabled=flag_enabled,
        lib_available=lib_available,
        env_var=env_var,
        lib_name=lib_name,
        max_samples=max_samples,
    )
    return CapabilityState(
        mode=mode,
        label=label,
        enabled=enabled,
        flag_enabled=flag_enabled,
        library_available=lib_available,
        max_samples=max_samples,
        reason=reason,
        boundary_note=boundary_note,
    )


def get_capability_status() -> dict[ShowcaseMode, CapabilityState]:
    """Return live capability states for plaintext, fhe, and zkp modes."""
    plain_label, plain_note = MODE_DISPLAY_META["plaintext"]
    plaintext_state = CapabilityState(
        mode="plaintext",
        label=plain_label,
        enabled=True,
        flag_enabled=True,
        library_available=True,
        max_samples=MAX_BLUESKY_LIMIT,
        reason="Enabled for all visitors (up to 15 Bluesky posts or 10 text items).",
        boundary_note=plain_note,
    )
    fhe_state = _build_crypto_capability(
        "fhe",
        env_var="ZKML_STREAMLIT_ENABLE_FHE",
        lib_name="TenSEAL",
        lib_available=_has_tenseal(),
        max_samples=get_max_fhe_samples(),
    )
    zkp_state = _build_crypto_capability(
        "zkp",
        env_var="ZKML_STREAMLIT_ENABLE_ZKP",
        lib_name="EZKL",
        lib_available=_has_ezkl(),
        max_samples=get_max_zkp_samples(),
    )
    return {"plaintext": plaintext_state, "fhe": fhe_state, "zkp": zkp_state}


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


def _validate_text_collection(items: list[str], *, empty_message: str) -> list[str]:
    """Validate non-empty text item count and character bounds without truncation."""
    if not items:
        raise ValidationError(empty_message)
    if len(items) > MAX_TEXT_ITEMS:
        raise ValidationError(
            f"At most {MAX_TEXT_ITEMS} text items are allowed per request (got {len(items)})."
        )
    total_chars = sum(len(item) for item in items)
    if total_chars > MAX_TEXT_TOTAL_CHARS:
        raise ValidationError(
            f"Combined text exceeds {MAX_TEXT_TOTAL_CHARS} characters (got {total_chars})."
        )
    oversized = max((len(item) for item in items), default=0)
    if oversized > MAX_TEXT_ITEM_CHARS:
        raise ValidationError(
            f"Each text item must be at most {MAX_TEXT_ITEM_CHARS} characters (got {oversized})."
        )
    return items


def parse_user_texts(raw_text: str, *, split_lines: bool = False) -> list[str]:
    """Parse and validate visitor text input without silently truncating content."""
    if not isinstance(raw_text, str):
        raise ValidationError("Text input must be a string.")
    if split_lines:
        items = [line.strip() for line in raw_text.splitlines() if line.strip()]
    else:
        cleaned = raw_text.strip()
        items = [cleaned] if cleaned else []
    return _validate_text_collection(items, empty_message="Enter non-empty text to analyse.")


def validate_text_items_for_mode(
    items: Sequence[str],
    mode: ShowcaseMode,
    cap_state: CapabilityState,
) -> list[str]:
    """Validate pre-split text items against character and per-mode sample bounds."""
    cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    validated = _validate_text_collection(
        cleaned,
        empty_message="Enter at least one non-empty text item to analyse.",
    )
    if mode in ("fhe", "zkp") and len(validated) > cap_state.max_samples:
        raise ValidationError(
            f"{mode.upper()} mode supports at most {cap_state.max_samples} sample(s) "
            f"per request (got {len(validated)})."
        )
    return validated


def _normalize_optional_credentials(
    username: str,
    app_password: str,
) -> tuple[str, str] | None:
    """Validate and normalize optional Bluesky credentials without logging secrets."""
    clean_user = username.strip()
    if bool(clean_user) != bool(app_password):
        raise ValidationError(
            "Provide both Bluesky handle and app password, or leave both fields blank."
        )
    return (clean_user, app_password) if clean_user and app_password else None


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
    del mode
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
    credentials = _normalize_optional_credentials(username, app_password)
    return cleaned_query, min(limit, cap_state.max_samples), credentials
