"""Unified CLI for model export, backend preparation, analysis, and web serving."""

from __future__ import annotations

import argparse
import getpass
import html
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from zkml_emotion.config import Settings
from zkml_emotion.domain.models import EMOTION_COLORS, AnalysisResult, PrivacyMode
from zkml_emotion.io_safe import write_text_artifact
from zkml_emotion.logging_config import configure_logging
from zkml_emotion.services.pipeline import AnalysisService

logger = logging.getLogger(__name__)


_SVG_WIDTH = 760
_SVG_HEIGHT = 380
_SVG_CHART_TOP = 56
_SVG_CHART_BOTTOM = 300


def _append_svg_bars(
    parts: list[str],
    labels: list[str],
    values: list[int],
) -> None:
    """Append SVG bar rectangles, value counts, and axis labels to parts."""
    chart_height = _SVG_CHART_BOTTOM - _SVG_CHART_TOP
    max_val = max(values) if values and max(values) > 0 else 1
    bar_slot = (_SVG_WIDTH - 80) / max(1, len(labels))
    bar_width = min(64.0, bar_slot * 0.65)
    for idx, (label, val) in enumerate(zip(labels, values, strict=True)):
        bar_h = (val / max_val) * chart_height
        x = 40 + idx * bar_slot + (bar_slot - bar_width) / 2.0
        y = _SVG_CHART_BOTTOM - bar_h
        color = EMOTION_COLORS.get(label, "#A9A9A9")
        cx = x + bar_width / 2.0
        parts.extend(
            [
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_h:.1f}" fill="{html.escape(color, quote=True)}" rx="4"/>',
                f'<text x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12" fill="#212529">{val}</text>',
                f'<text x="{cx:.1f}" y="{_SVG_CHART_BOTTOM + 20}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12" fill="#212529">'
                f"{html.escape(label, quote=True)}</text>",
            ]
        )


def visualize_emotions(result: AnalysisResult, output_path: Path) -> Path:
    """Render an XML-escaped SVG bar chart of emotion counts to output_path."""
    output_path = Path(output_path).resolve()
    labels = list(result.emotion_counts.keys())
    values = [int(result.emotion_counts[lbl]) for lbl in labels]
    title_raw = (
        f"Emotion Analysis ({result.privacy.get('mode')}, "
        f"verified={result.privacy.get('verified')})"
    )
    subtitle_raw = f"Overall: {result.overall_emotion} | Profile: {result.classifier_profile}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_SVG_WIDTH}" height="{_SVG_HEIGHT}" '
        f'viewBox="0 0 {_SVG_WIDTH} {_SVG_HEIGHT}" role="img" aria-label="Emotion analysis chart">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{_SVG_WIDTH // 2}" y="30" text-anchor="middle" '
        f'font-family="sans-serif" font-size="18" font-weight="bold" fill="#212529">'
        f"{html.escape(title_raw, quote=True)}</text>",
        f'<line x1="40" y1="{_SVG_CHART_BOTTOM}" x2="{_SVG_WIDTH - 40}" y2="{_SVG_CHART_BOTTOM}" '
        'stroke="#6c757d" stroke-width="1"/>',
    ]
    _append_svg_bars(parts, labels, values)
    parts.append(
        f'<text x="{_SVG_WIDTH // 2}" y="{_SVG_HEIGHT - 18}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="13" fill="#495057">'
        f"{html.escape(subtitle_raw, quote=True)}</text>"
    )
    parts.append("</svg>\n")
    return write_text_artifact(output_path.parent, output_path.name, "\n".join(parts))


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting modern subcommands and legacy flags."""
    parser = argparse.ArgumentParser(
        prog="zkml-emotion",
        description="Privacy-preserving Bluesky emotion analysis CLI.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("export-model", help="Export active classification head to ONNX.")

    prep = sub.add_parser("prepare-backend", help="Prepare privacy backend artifacts.")
    prep.add_argument("--backend", choices=["fhe", "zkp", "mock_zk", "plaintext"], default=None)
    prep.add_argument("--check", action="store_true", help="Exit 0 iff prepared & verified.")

    analyze_p = sub.add_parser("analyze", help="Analyze Bluesky posts for a question.")
    analyze_p.add_argument("--question", required=True, help="Question or topic to analyze.")
    analyze_p.add_argument("--limit", type=int, default=20, help="Max posts to analyze.")
    analyze_p.add_argument("--backend", choices=["fhe", "zkp", "mock_zk", "plaintext"])
    analyze_p.add_argument("--username", help="Optional Bluesky handle/email.")
    analyze_p.add_argument(
        "--password",
        type=str,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    analyze_p.add_argument(
        "--prompt-password",
        action="store_true",
        help="Prompt securely for Bluesky app password (or set ZKML_BLUESKY_APP_PASSWORD).",
    )
    analyze_p.add_argument("--visualize", action="store_true", help="Save summary PNG chart.")

    serve_p = sub.add_parser("serve", help="Start web UI server.")
    serve_p.add_argument("--host", default=None)
    serve_p.add_argument("--port", type=int, default=None)

    # Legacy compatibility flags
    parser.add_argument("--export-model", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepare-fhe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepare-ezkl", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--question", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=20, help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=["fhe", "zkp", "mock_zk", "plaintext"], default=None)
    parser.add_argument("--username", type=str, help=argparse.SUPPRESS)
    parser.add_argument(
        "--password",
        dest="legacy_password",
        type=str,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--prompt-password", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--visualize", action="store_true", help=argparse.SUPPRESS)
    return parser


def _has_cli_action(args: argparse.Namespace) -> bool:
    """Return True when a subcommand or legacy action flag is selected."""
    return args.command in ("export-model", "prepare-backend", "analyze") or bool(
        getattr(args, "export_model", False)
        or args.prepare_fhe
        or args.prepare_ezkl
        or args.question
    )


def _serve_web_app(
    args: argparse.Namespace, settings: Settings, service: AnalysisService | None
) -> int:
    """Start the Flask web interface using the lazy or injected service."""
    from zkml_emotion.web import create_app

    app = create_app(settings=settings, service=service)
    app.run(
        host=args.host or settings.flask_host,
        port=args.port or settings.flask_port,
        debug=settings.flask_debug,
    )
    return 0


def _dispatch_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    settings: Settings,
    service: AnalysisService | None,
) -> int:
    """Route parsed CLI arguments without eagerly loading models for serve/help."""
    cmd = args.command
    if cmd == "serve":
        return _serve_web_app(args, settings, service)
    if not _has_cli_action(args):
        parser.print_help()
        return 0

    svc = service or AnalysisService(settings=settings)
    if cmd == "export-model" or getattr(args, "export_model", False):
        exported = svc.export_head_onnx()
        print(f"Exported ONNX head to {exported.onnx_path} (diff={exported.max_abs_diff:.2e})")
        return 0
    if cmd == "prepare-backend" or any((args.prepare_fhe, args.prepare_ezkl)):
        return _handle_prepare(args, svc)
    return _handle_analyze(args, svc, svc.settings)


def main(
    argv: Sequence[str] | None = None,
    service: AnalysisService | None = None,
) -> int:
    """CLI entry point returning an integer exit code."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if (
        getattr(args, "password", None) is not None
        or getattr(args, "legacy_password", None) is not None
    ):
        print(
            "Error: --password CLI flag is disabled for security. "
            "Set ZKML_BLUESKY_APP_PASSWORD or pass --prompt-password.",
            file=sys.stderr,
        )
        return 2

    return _dispatch_command(args, parser, Settings(), service)


def _handle_prepare(args: argparse.Namespace, svc: AnalysisService) -> int:
    """Execute prepare-backend command or --check gate."""
    mode: PrivacyMode | None = args.backend
    if args.prepare_fhe:
        mode = "fhe"
    elif args.prepare_ezkl:
        mode = "zkp"

    if getattr(args, "check", False):
        ok = svc.is_backend_prepared(mode)
        print("prepared=true" if ok else "prepared=false")
        return 0 if ok else 1

    readiness = svc.prepare_backend(mode)
    print(
        f"Prepared backend={readiness.backend} profile={readiness.classifier_profile} "
        f"digest={readiness.artifacts_digest[:12]} dir={readiness.artifact_dir}"
    )
    return 0


def _handle_analyze(
    args: argparse.Namespace,
    svc: AnalysisService,
    settings: Settings,
) -> int:
    """Run full privacy-preserving analysis and print honest result summary."""
    creds: tuple[str, str] | None = None
    if args.username:
        secret = os.environ.get("ZKML_BLUESKY_APP_PASSWORD", "")
        if not secret and getattr(args, "prompt_password", False):
            secret = getpass.getpass("Bluesky app password: ")
        if secret:
            creds = (args.username, secret)

    mode: PrivacyMode | None = args.backend
    result = svc.analyze_question(
        question=args.question,
        limit=args.limit,
        backend_mode=mode,
        credentials=creds,
    )
    if result.post_count == 0:
        print("No posts found for the given question.")
        return 1

    if args.visualize:
        out_path = settings.resolve_results_dir() / "emotion_analysis.svg"
        visualize_emotions(result, out_path)
        print(f"Saved chart: {out_path}")

    print("\n--- Emotion Analysis Results ---")
    print(f"Question: {result.question}")
    print(f"Classifier: {result.classifier_profile} ({result.head_architecture})")
    print(
        f"Backend: {result.privacy['mode']} | verified={result.privacy['verified']} | "
        f"is_mock={result.privacy['is_mock']} | boundary={result.privacy['privacy_boundary']}"
    )
    print(f"Posts analyzed: {result.post_count} (fetched={result.fetched_count})")
    print(f"Overall emotion: {result.overall_emotion}")
    for emotion, count in result.emotion_counts.items():
        print(f"  - {emotion}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
