"""Streamlit live capability showcase for zkml-emotion."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _entry in (_SRC_DIR, _REPO_ROOT):
    _entry_str = str(_entry)
    if _entry_str not in sys.path:
        sys.path.insert(0, _entry_str)

from deploy.streamlit import runtime  # noqa: E402
from zkml_emotion.domain.exceptions import (  # noqa: E402
    ExternalServiceError,
    PrivacyBackendError,
    ValidationError,
    ZkmlError,
)
from zkml_emotion.domain.models import EMOTION_COLORS, EMOTION_LABELS  # noqa: E402

_SAMPLE_HINTS: tuple[tuple[str, str], ...] = (
    (
        "Joyful launch",
        "We finally verified the privacy-preserving emotion classifier end-to-end "
        "and the predictions are remarkably accurate!",
    ),
    (
        "Frustrated bug",
        "This intermittent timeout in production is frustrating and broke our release "
        "pipeline right before the demo.",
    ),
    (
        "Calm update",
        "Published the reproducible dependency manifest and offline verification notes "
        "for the afternoon engineering review.",
    ),
)


def _apply_sample_hint(sample_text: str) -> None:
    """Populate the text input box on explicit button click without submitting."""
    st.session_state["analyse_text_input"] = sample_text


def _init_session_state() -> None:
    """Initialize non-sensitive per-session UI keys."""
    defaults: dict[str, Any] = {
        "analyse_text_input": "",
        "last_result": None,
        "last_telemetry": None,
        "last_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _format_mode_option(
    mode: runtime.ShowcaseMode,
    capabilities: dict[runtime.ShowcaseMode, runtime.CapabilityState],
) -> str:
    """Format a processing mode option label showing live availability."""
    state = capabilities[mode]
    status = "Available" if state.enabled else "Disabled"
    return f"{state.label} [{status}]"


def _render_capability_section(
    capabilities: dict[runtime.ShowcaseMode, runtime.CapabilityState],
) -> runtime.ShowcaseMode:
    """Render the processing mode selector and honest capability boundary panel."""
    modes: list[runtime.ShowcaseMode] = ["plaintext", "fhe", "zkp"]
    selected = st.radio(
        "Processing mode",
        options=modes,
        index=0,
        horizontal=True,
        format_func=lambda m: _format_mode_option(m, capabilities),
        key="processing_mode_selector",
    )
    active_state = capabilities[selected]
    if active_state.enabled:
        st.info(f"**Boundary:** {active_state.boundary_note}")
    else:
        st.warning(f"**Mode unavailable:** {active_state.reason}")

    with st.expander("Capability status & cryptographic boundaries", expanded=False):
        for mode_key in modes:
            cap = capabilities[mode_key]
            badge = "Enabled" if cap.enabled else "Disabled"
            st.markdown(f"- **{cap.label}** (`{badge}`): {cap.reason}")
            st.caption(f"  Scope: {cap.boundary_note}")
    return selected


def _execute_text_submission(
    raw_text: str,
    *,
    split_lines: bool,
    selected_mode: runtime.ShowcaseMode,
) -> None:
    """Run text analysis and record sanitized results or explicit errors."""
    try:
        with st.spinner("Computing emotion scores..."):
            result, telemetry = runtime.run_text_analysis(
                raw_text,
                mode=selected_mode,
                split_lines=split_lines,
            )
    except (ValidationError, PrivacyBackendError, runtime.RuntimeBusyError, ZkmlError) as exc:
        st.session_state["last_error"] = str(exc)
        st.session_state["last_result"] = None
        st.session_state["last_telemetry"] = None
        return

    payload, telemetry_dict = runtime.serialize_session_outcome(result, telemetry)
    st.session_state["last_error"] = None
    st.session_state["last_result"] = payload
    st.session_state["last_telemetry"] = telemetry_dict


def _execute_bluesky_submission(
    query: str,
    *,
    limit: int,
    selected_mode: runtime.ShowcaseMode,
    username: str,
    app_password: str,
) -> None:
    """Run Bluesky topic analysis and preserve text fallback guidance on errors."""
    try:
        with st.spinner("Fetching public Bluesky posts and scoring emotions..."):
            result, telemetry = runtime.run_bluesky_analysis(
                query,
                limit=limit,
                mode=selected_mode,
                username=username,
                app_password=app_password,
            )
    except ExternalServiceError as exc:
        st.session_state["last_error"] = (
            f"Bluesky is currently unavailable or returned no usable posts ({exc}). "
            "No prerecorded posts were substituted; the 'Analyse text' tab remains usable."
        )
        st.session_state["last_result"] = None
        st.session_state["last_telemetry"] = None
        return
    except (ValidationError, PrivacyBackendError, runtime.RuntimeBusyError, ZkmlError) as exc:
        st.session_state["last_error"] = str(exc)
        st.session_state["last_result"] = None
        st.session_state["last_telemetry"] = None
        return

    payload, telemetry_dict = runtime.serialize_session_outcome(result, telemetry)
    st.session_state["last_error"] = None
    st.session_state["last_result"] = payload
    st.session_state["last_telemetry"] = telemetry_dict


def _render_analyse_text_tab(selected_mode: runtime.ShowcaseMode) -> None:
    """Render the direct visitor text analysis workflow."""
    st.subheader("Analyse visitor-entered text")
    st.caption(
        "Optional sample hints populate the input box only when clicked; "
        "scores are always computed live."
    )
    hint_cols = st.columns(len(_SAMPLE_HINTS))
    for col, (label, sample_text) in zip(hint_cols, _SAMPLE_HINTS, strict=True):
        with col:
            st.button(
                label,
                key=f"hint_{label.lower().replace(' ', '_')}",
                on_click=_apply_sample_hint,
                args=(sample_text,),
            )

    raw_text = st.text_area(
        "Enter text to analyse",
        height=140,
        placeholder="Paste a sentence or paragraph to compute fresh 7-emotion scores...",
        key="analyse_text_input",
    )
    split_lines = st.checkbox(
        "Treat each non-empty line as a separate item (max 10 items)",
        value=False,
        key="split_lines_input",
    )
    st.caption(
        f"Current length: {len(raw_text)} chars "
        f"(max {runtime.MAX_TEXT_ITEM_CHARS}/item, {runtime.MAX_TEXT_TOTAL_CHARS} total)."
    )
    if st.button("Analyse text", type="primary", key="submit_analyse_text"):
        _execute_text_submission(
            raw_text,
            split_lines=split_lines,
            selected_mode=selected_mode,
        )


def _render_bluesky_limit_control(
    selected_mode: runtime.ShowcaseMode,
    capabilities: dict[runtime.ShowcaseMode, runtime.CapabilityState],
) -> int:
    """Render a mode-bounded post limit selector safe even when max_samples == 1."""
    max_limit = capabilities[selected_mode].max_samples
    if max_limit <= 1:
        st.caption("Posts to analyse: 1 (capped for this processing mode)")
        return 1
    default_limit = 1 if selected_mode in ("fhe", "zkp") else runtime.DEFAULT_PLAIN_BLUESKY_LIMIT
    return int(
        st.slider(
            "Posts to analyse",
            min_value=1,
            max_value=max_limit,
            value=min(default_limit, max_limit),
            key=f"bluesky_limit_slider_{selected_mode}",
        )
    )


def _render_bluesky_tab(
    selected_mode: runtime.ShowcaseMode,
    capabilities: dict[runtime.ShowcaseMode, runtime.CapabilityState],
) -> None:
    """Render the live Bluesky topic search workflow."""
    st.subheader("Search Bluesky public posts")
    query = st.text_input(
        "Topic or question",
        placeholder="How do people feel about zero knowledge proofs?",
        key="bluesky_query_input",
    )
    limit = _render_bluesky_limit_control(selected_mode, capabilities)

    with st.expander("Optional Bluesky credentials (never stored or logged)", expanded=False):
        username = st.text_input(
            "Bluesky handle",
            placeholder="handle.bsky.social",
            key="bsky_username",
        )
        app_password = st.text_input(
            "Bluesky app password",
            type="password",
            key="bsky_app_password",
        )

    if st.button("Search Bluesky", type="primary", key="submit_search_bluesky"):
        _execute_bluesky_submission(
            query,
            limit=limit,
            selected_mode=selected_mode,
            username=username,
            app_password=app_password,
        )


def _render_emotion_chart(rows: list[dict[str, Any]]) -> None:
    """Render a horizontal 7-emotion Altair bar chart using canonical colors."""
    import altair as alt
    import pandas as pd

    frame = pd.DataFrame(rows)
    domain = [label.capitalize() for label in EMOTION_LABELS]
    color_range = [EMOTION_COLORS[label] for label in EMOTION_LABELS]
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Percentage:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Emotion:N", sort=domain, title=None),
            color=alt.Color(
                "Emotion:N",
                scale=alt.Scale(domain=domain, range=color_range),
                legend=None,
            ),
            tooltip=["Emotion:N", "Percentage:Q", "Dominant Count:Q"],
        )
        .properties(height=250)
    )
    st.altair_chart(chart, width="stretch")


def _render_item_breakdowns(result: dict[str, Any]) -> None:
    """Render per-item emotion breakdown without unsafe HTML."""
    posts = result.get("sample_posts", [])
    items = result.get("emotions_data", [])
    if not items:
        return

    is_bluesky = result.get("data_source") != "user_text"
    with st.expander(f"Per-item breakdown ({len(items)})", expanded=True):
        for entry in items:
            idx = int(entry.get("post_index", 0))
            snippet = str(posts[idx])[:280] if 0 <= idx < len(posts) else ""
            dom = str(entry.get("dominant_emotion", "neutral")).capitalize()
            score_pct = round(float(entry.get("dominant_score", 0.0)) * 100.0, 1)
            sim = float(entry.get("similarity_score", 0.0))
            header = f"Item {idx + 1}: {dom} ({score_pct}%)"
            if is_bluesky:
                header = f"{header} | relevance {sim:.2f}"
            st.caption(header)
            st.text(snippet)


def _render_result_header(result: dict[str, Any]) -> int:
    """Render top-level metrics, source disclosure, and fallback notices."""
    data_source = str(result.get("data_source", "bluesky_search"))
    source_title, source_desc = runtime.describe_data_source(data_source)
    mode_title, mode_desc = runtime.describe_processing_mode(result.get("privacy", {}))
    post_count = int(result.get("post_count", 0))

    col_emotion, col_count = st.columns(2)
    with col_emotion:
        st.metric("Overall Emotion", str(result.get("overall_emotion", "neutral")).capitalize())
    with col_count:
        count_label = "Samples Analysed" if data_source == "user_text" else "Posts Analysed"
        st.metric(count_label, post_count)

    st.markdown(f"**Data Source:** `{source_title}` — {source_desc}")
    st.markdown(f"**Actual Processing Mode:** `{mode_title}` — {mode_desc}")

    if data_source == "bluesky_public_feed_fallback":
        st.warning(
            "Fallback notice: results came from Bluesky's public `whats-hot` feed "
            "(filtered to your topic), not direct `searchPosts`."
        )
    return post_count


def _render_score_table(rows: list[dict[str, Any]]) -> None:
    """Render an accessible native HTML emotion probability table."""
    import pandas as pd

    table_df = pd.DataFrame(
        [
            {
                "Emotion": row["Emotion"],
                "Score (%)": f"{row['Percentage']:.1f}%",
                "Dominant Count": row["Dominant Count"],
            }
            for row in rows
        ]
    ).set_index("Emotion")
    st.table(table_df)


def _render_results(result: dict[str, Any], telemetry: dict[str, Any] | None) -> None:
    """Render verified metrics, source disclosure, chart, table, and telemetry."""
    if _render_result_header(result) == 0:
        st.warning(
            "No matching Bluesky posts were found for that query. Try another topic or "
            "switch to the 'Analyse text' tab."
        )
        return

    rows = runtime.build_score_rows(
        result.get("emotion_scores", {}),
        result.get("emotion_counts", {}),
    )
    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        _render_emotion_chart(rows)
    with table_col:
        _render_score_table(rows)

    _render_item_breakdowns(result)

    if telemetry is not None:
        st.caption(
            f"Telemetry: {telemetry.get('elapsed_ms', 0.0)} ms | "
            f"Peak RSS: {telemetry.get('peak_rss_mb', 0.0)} MiB | "
            f"Boundary: {telemetry.get('privacy_boundary', 'unknown')}"
        )


def main() -> None:
    """Render the zkml-emotion Streamlit capability showcase."""
    st.set_page_config(
        page_title="zkml-emotion | Live Capability Showcase",
        page_icon="🔐",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()

    st.title("zkml-emotion Live Capability Showcase")
    st.caption(
        "Fresh seven-emotion scoring powered by pinned minishlab/potion-base-8M and the "
        "distilled 256 -> 64 -> 7 polynomial MLP head."
    )

    capabilities = runtime.get_capability_status()
    selected_mode = _render_capability_section(capabilities)

    tab_text, tab_bsky = st.tabs(["Analyse text", "Search Bluesky"])
    with tab_text:
        _render_analyse_text_tab(selected_mode)
    with tab_bsky:
        _render_bluesky_tab(selected_mode, capabilities)

    if st.session_state.get("last_error"):
        st.error(str(st.session_state["last_error"]))

    if st.session_state.get("last_result") is not None:
        st.divider()
        _render_results(
            st.session_state["last_result"],
            st.session_state.get("last_telemetry"),
        )


if __name__ == "__main__":
    main()
