#!/usr/bin/env python3
"""Build static GitHub Pages documentation site into an isolated output directory."""

from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_REPO_URL = "https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project"
DEFAULT_PAGES_URL = "https://aka-0x4c3dd.github.io/encode-zkML-bootcamp-project/"
_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")


class _RelativeLinkExtractor(HTMLParser):
    """Collect href and src attribute values from rendered HTML."""

    def __init__(self) -> None:
        """Initialize empty link list."""
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record non-empty href and src attributes on start tags."""
        for name, value in attrs:
            if name in {"href", "src"} and value is not None:
                self.refs.append(value.strip())


def _resolve_safe_dir(raw_path: Path, repo_root: Path) -> Path:
    """Resolve output directory and enforce containment within repo_root or tempdir."""
    base = repo_root.resolve()
    tmp_base = Path(tempfile.gettempdir()).resolve()
    candidate = raw_path if raw_path.is_absolute() else (base / raw_path)
    resolved = candidate.resolve()
    if resolved in {base, tmp_base}:
        raise ValueError(f"Refusing to overwrite root directory directly: {resolved}")
    if not any(resolved == root or resolved.is_relative_to(root) for root in (base, tmp_base)):
        raise ValueError(f"Unsafe output directory outside repo or temp root: {resolved}")
    return resolved


def _clear_directory_contents(directory: Path) -> None:
    """Create directory if absent and remove any stale children safely."""
    directory.mkdir(parents=True, exist_ok=True)
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _validate_https_url(raw_url: str, label: str) -> str:
    """Validate that a URL uses HTTPS with a non-retired host and no credentials."""
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower().split(":", 1)[0]
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or "@" in parsed.netloc
        or any(ch.isspace() for ch in cleaned)
    ):
        raise ValueError(f"{label} must be a valid HTTPS URL without credentials: {raw_url!r}")
    if host == "leapcell.app" or host.endswith(".leapcell.app"):
        raise ValueError(f"{label} must not reference retired .leapcell.app host: {raw_url!r}")
    return cleaned


def _resolve_cta_context(canonical_app: str, canonical_repo: str) -> dict[str, str]:
    """Build honest hero CTA and navigation link labels from validated app/repo URLs."""
    if canonical_app and canonical_app != canonical_repo:
        return {
            "{{PRIMARY_CTA_URL}}": canonical_app,
            "{{PRIMARY_CTA_LABEL}}": "Launch Live Demo",
            "{{SECONDARY_CTA_URL}}": canonical_repo,
            "{{SECONDARY_CTA_LABEL}}": "View Source on GitHub",
            "{{NAV_LIVE_LINK_URL}}": canonical_app,
            "{{NAV_LIVE_LINK_LABEL}}": "Live Demo",
        }
    return {
        "{{PRIMARY_CTA_URL}}": canonical_repo,
        "{{PRIMARY_CTA_LABEL}}": "Browse Source on GitHub",
        "{{SECONDARY_CTA_URL}}": "#preview",
        "{{SECONDARY_CTA_LABEL}}": "View Capability Preview",
        "{{NAV_LIVE_LINK_URL}}": f"{canonical_repo}/blob/main/deploy/streamlit/app.py",
        "{{NAV_LIVE_LINK_LABEL}}": "Streamlit Entrypoint",
    }


def _verify_relative_target(out_dir: Path, ref: str) -> None:
    """Assert that a relative href/src target resolves inside out_dir to an existing file."""
    if not ref or ref.startswith("#"):
        return
    parsed = urlparse(ref)
    if parsed.scheme in {"http", "https", "mailto"}:
        return
    if parsed.scheme:
        raise AssertionError(f"Disallowed URL scheme in built Pages HTML: {ref!r}")
    rel_part = parsed.path.lstrip("/")
    if not rel_part:
        return
    resolved_root = out_dir.resolve()
    target = (resolved_root / rel_part).resolve()
    if not target.is_relative_to(resolved_root) or not target.is_file():
        raise AssertionError(f"Broken or escaping relative Pages reference: {ref!r}")


def _verify_built_site(out_dir: Path, rendered_html: str) -> None:
    """Verify no unresolved placeholders remain and all relative links exist."""
    unresolved = _PLACEHOLDER_RE.findall(rendered_html)
    if unresolved:
        raise AssertionError(f"Unresolved template placeholders in index.html: {unresolved}")
    extractor = _RelativeLinkExtractor()
    extractor.feed(rendered_html)
    for ref in extractor.refs:
        _verify_relative_target(out_dir, ref)


def build_pages(
    repo_root: Path,
    out_dir: Path,
    *,
    app_url: str = "",
    repo_url: str = DEFAULT_REPO_URL,
    pages_url: str = DEFAULT_PAGES_URL,
) -> Path:
    """Build static GitHub Pages bundle and verify all relative links and assets."""
    safe_out_dir = _resolve_safe_dir(out_dir, repo_root)
    canonical_repo = _validate_https_url(repo_url, "repo-url").rstrip("/")
    raw_app = app_url.strip()
    canonical_app = _validate_https_url(raw_app, "app-url").rstrip("/") if raw_app else ""
    canonical_pages = _validate_https_url(pages_url or DEFAULT_PAGES_URL, "pages-url")

    _clear_directory_contents(safe_out_dir)

    pages_src = repo_root / "docs" / "pages"
    rendered_html = (pages_src / "index.html").read_text(encoding="utf-8")
    replacements = {
        **_resolve_cta_context(canonical_app, canonical_repo),
        "{{REPO_URL}}": canonical_repo,
        "{{PAGES_URL}}": canonical_pages,
    }
    for placeholder, value in replacements.items():
        rendered_html = rendered_html.replace(placeholder, html.escape(value, quote=True))
    (safe_out_dir / "index.html").write_text(rendered_html, encoding="utf-8")
    shutil.copy2(pages_src / "styles.css", safe_out_dir / "styles.css")

    assets_dir = safe_out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        repo_root / "screenshots" / "ui-live-analysis.png",
        assets_dir / "ui-live-analysis.png",
    )
    shutil.copy2(repo_root / "LICENSE", safe_out_dir / "LICENSE.txt")
    shutil.copy2(repo_root / "THIRD_PARTY_NOTICES.md", safe_out_dir / "THIRD_PARTY_NOTICES.md")
    shutil.copy2(repo_root / "SECURITY.md", safe_out_dir / "SECURITY.md")
    (safe_out_dir / ".nojekyll").write_text("", encoding="utf-8")

    _verify_built_site(safe_out_dir, rendered_html)
    return safe_out_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for static GitHub Pages generation."""
    parser = argparse.ArgumentParser(description="Build static GitHub Pages site for zkml-emotion.")
    parser.add_argument("--out-dir", type=Path, default=Path("_site"))
    parser.add_argument("--app-url", default="")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    parser.add_argument("--pages-url", default=DEFAULT_PAGES_URL)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building and validating the static GitHub Pages site."""
    args = _parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        built_dir = build_pages(
            repo_root,
            args.out_dir,
            app_url=args.app_url,
            repo_url=args.repo_url,
            pages_url=args.pages_url,
        )
    except (AssertionError, FileNotFoundError, ValueError) as exc:
        print(f"[build_pages] ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[build_pages] Built and verified static site at {built_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
