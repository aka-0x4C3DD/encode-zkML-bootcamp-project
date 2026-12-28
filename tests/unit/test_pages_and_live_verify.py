"""Unit tests for GitHub Pages site generation, live deployment checks, and workflows."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

from scripts import build_pages, verify_live_deployment

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}(?:\s+#.*)?$")


def _has_parsed_url(refs: list[str], *, netloc: str, path: str = "", query: str = "") -> bool:
    """Return True when at least one parsed HTTPS href matches expected components."""
    for ref in refs:
        parsed = urlparse(ref)
        if parsed.scheme != "https" or parsed.netloc != netloc:
            continue
        if (not path or parsed.path == path) and (not query or parsed.query == query):
            return True
    return False


def test_build_pages_renders_assets_and_escapes_urls(tmp_path: Path) -> None:
    """Verify build_pages renders expected HTML links and required static assets."""
    out_dir = tmp_path / "pages_site"
    rc = build_pages.main(
        [
            "--out-dir",
            str(out_dir),
            "--space-url",
            "aka-0x4C3DD/zkml_emotion",
            "--repo-url",
            "https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project",
            "--pages-url",
            "https://aka-0x4c3dd.github.io/encode-zkML-bootcamp-project/?tag=a&b=1",
        ]
    )
    assert rc == 0

    rendered = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "{{" not in rendered and "}}" not in rendered and "Launch Live Web App" in rendered
    extractor = build_pages._RelativeLinkExtractor()
    extractor.feed(rendered)
    assert _has_parsed_url(extractor.refs, netloc="aka-0x4c3dd-zkml-emotion.hf.space")
    assert _has_parsed_url(
        extractor.refs,
        netloc="aka-0x4c3dd.github.io",
        path="/encode-zkML-bootcamp-project/",
        query="tag=a&b=1",
    )
    for rel in (".nojekyll", "index.html", "styles.css", "assets/ui-live-analysis.png"):
        assert (out_dir / rel).exists(), f"Missing built Pages artifact: {rel}"


def test_build_pages_rejects_missing_assets_and_bad_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail cleanly when output targets escape repo/temp roots or screenshot is missing."""
    with pytest.raises(ValueError, match="Unsafe output directory"):
        build_pages.build_pages(REPO_ROOT, Path("/etc/pages-escape"))

    mini_repo = tmp_path / "mini_repo"
    (mini_repo / "docs" / "pages").mkdir(parents=True)
    (mini_repo / "screenshots").mkdir()
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", "SECURITY.md"):
        shutil.copy2(REPO_ROOT / name, mini_repo / name)
    for name in ("index.html", "styles.css"):
        shutil.copy2(REPO_ROOT / "docs" / "pages" / name, mini_repo / "docs" / "pages" / name)

    with pytest.raises(FileNotFoundError):
        build_pages.build_pages(mini_repo, tmp_path / "broken_out")

    monkeypatch.setattr(sys, "argv", ["build_pages.py", "--out-dir", "/etc/pages-escape"])
    assert build_pages.main(["--out-dir", "/etc/pages-escape"]) == 2


def test_build_pages_verify_built_site_rejects_broken_link_and_placeholder(tmp_path: Path) -> None:
    """Reject unresolved placeholders or broken relative links during Pages self-check."""
    with pytest.raises(AssertionError, match="Unresolved template placeholders"):
        build_pages._verify_built_site(tmp_path, '<a href="{{MISSING_VAR}}">x</a>')
    with pytest.raises(AssertionError, match="Broken or escaping"):
        build_pages._verify_built_site(tmp_path, '<img src="assets/does-not-exist.png">')


def test_verify_live_deployment_validates_https_endpoints_and_redacts_hooks() -> None:
    """Validate strict HTTPS endpoint checks and redacted hook error output."""
    assert verify_live_deployment.validate_https_endpoint("https://zkml.leapcell.app/") == (
        "https://zkml.leapcell.app"
    )
    for bad in (
        "http://zkml.leapcell.app",
        "https://user:pw@zkml.leapcell.app",
        "https://bad host",
    ):
        with pytest.raises(ValueError):
            verify_live_deployment.validate_https_endpoint(bad)
    with pytest.raises(ValueError, match="<redacted>") as exc_info:
        verify_live_deployment.validate_https_endpoint(
            "http://secret-hook-token.invalid", "hook-url"
        )
    assert "secret-hook-token" not in str(exc_info.value)
    assert verify_live_deployment.main(["--app-url", "http://insecure.invalid"]) == 2


def _health_payload_bytes(release: str) -> bytes:
    """Encode ready /health JSON bytes for mocked deployment verifier probes."""
    return json.dumps({"status": "ready", "backend_prepared": True, "release": release}).encode(
        "utf-8"
    )


def test_verify_live_deployment_polls_health_checks_headers_and_triggers_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Poll /health until prepared release matches, verify headers, and write GITHUB_OUTPUT."""
    calls: list[tuple[str, str]] = []
    health_seq: list[tuple[int, dict[str, str], bytes]] = [
        (200, {}, b"[]"),
        (200, {}, _health_payload_bytes("0000000stale")),
        (200, {}, _health_payload_bytes("abcdef123456")),
    ]

    def _fake_req(
        method: str, url: str, *, timeout_sec: float = 15.0
    ) -> tuple[int, dict[str, str], bytes]:
        del timeout_sec
        calls.append((method, url))
        if method == "POST":
            return (202, {}, b"{}")
        if url.endswith("/health"):
            return health_seq.pop(0)
        hdrs = {
            "content-security-policy": "default-src 'self'",
            "x-content-type-options": "nosniff",
        }
        return (200, hdrs, b"ok")

    monkeypatch.setattr(verify_live_deployment, "_https_request", _fake_req)
    monkeypatch.setattr(verify_live_deployment.time, "sleep", lambda _s: None)
    gh_out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    live = verify_live_deployment.verify_live_deployment(
        "https://zkml.leapcell.app/",
        raw_hook_url="https://hooks.leapcell.invalid/trigger",
        expected_sha="abcdef1234567890",
        deadline_sec=30.0,
        poll_interval_sec=0.0,
    )
    assert live == "https://zkml.leapcell.app"
    assert gh_out.read_text(encoding="utf-8") == "app_url=https://zkml.leapcell.app\n"
    assert calls[0] == ("POST", "https://hooks.leapcell.invalid/trigger")
    assert calls[-1] == ("GET", "https://zkml.leapcell.app/")
    with pytest.raises(ValueError, match="--expected-sha"):
        verify_live_deployment.verify_live_deployment(
            "https://zkml.leapcell.app/", raw_hook_url="https://hooks.leapcell.invalid/trigger"
        )


def test_verify_live_deployment_symlink_guards_and_release_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject traversal, leaf/parent/root symlinks, and short SHAs while allowing root alias."""
    with pytest.raises(ValueError, match="Unsafe github-output"):
        verify_live_deployment._write_app_url_output("/etc/zkml-escape-out", "https://a.example")

    real_prefix = tmp_path / "real_os"
    real_runner = real_prefix / "runner_temp"
    real_runner.mkdir(parents=True)
    monkeypatch.setenv("RUNNER_TEMP", str(real_runner))

    sym_leaf = real_runner / "sym_out.txt"
    sym_leaf.symlink_to(real_runner / "target.txt")
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_leaf))

    sym_dir = real_runner / "sym_parent"
    sym_dir.symlink_to(real_prefix)
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_dir / "out.txt"))

    sym_to_root = real_runner / "sym_to_root"
    sym_to_root.symlink_to(real_runner)
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_to_root / "out.txt"))

    sym_outside = real_runner / "sym_outside"
    sym_outside.symlink_to("/etc")
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_outside / "out.txt"))

    with pytest.raises(ValueError, match="parent traversal"):
        verify_live_deployment._resolve_safe_output_path(str(real_runner / ".." / "out.txt"))

    alias_prefix = tmp_path / "alias_os"
    alias_prefix.symlink_to(real_prefix)
    alias_out = alias_prefix / "runner_temp" / "nested" / "out.txt"
    assert verify_live_deployment._resolve_safe_output_path(str(alias_out)) == (
        real_runner / "nested" / "out.txt"
    ).resolve()

    assert verify_live_deployment._release_matches("v1.2.3", "v1.2.3")
    assert verify_live_deployment._release_matches("abcdef123456", "abcdef1234567890")
    assert not verify_live_deployment._release_matches("x", "x")
    assert not verify_live_deployment._release_matches("abcdef1", "abcdef123456")
    assert not verify_live_deployment._release_matches("abcdef123456", "a")


def _extract_uses_values(workflow_text: str) -> list[str]:
    """Extract all GitHub Actions `uses:` targets from a workflow YAML file."""
    return [
        line.strip().split("uses:", 1)[1].strip()
        for line in workflow_text.splitlines()
        if line.strip().startswith(("uses:", "- uses:"))
    ]


@pytest.mark.parametrize(
    ("filename", "env_name", "required_snippets"),
    [
        (
            "deploy-leapcell.yml",
            "leapcell-hobby",
            (
                "persist-credentials: false",
                "name: leapcell-hobby",
                "scripts/verify_live_deployment.py",
            ),
        ),
        (
            "deploy-hf-space.yml",
            "huggingface-spaces",
            (
                "persist-credentials: false",
                "name: huggingface-spaces",
                "scripts/hf_space.py deploy",
            ),
        ),
        (
            "deploy-pages.yml",
            "github-pages",
            (
                "persist-credentials: false",
                "name: github-pages",
                "scripts/build_pages.py",
                "--app-url",
            ),
        ),
    ],
)
def test_deployment_workflows_are_sha_pinned_and_environment_wired(
    filename: str,
    env_name: str,
    required_snippets: tuple[str, ...],
) -> None:
    """Verify deploy workflows pin all actions to 40-char SHAs and wire environments."""
    content = (WORKFLOW_DIR / filename).read_text(encoding="utf-8")
    uses_targets = _extract_uses_values(content)
    assert uses_targets, f"No uses: directives found in {filename}"
    for target in uses_targets:
        assert SHA_PIN_RE.match(target), f"Unpinned action in {filename}: {target}"
    assert f"name: {env_name}" in content
    for snippet in required_snippets:
        assert snippet in content, f"Missing {snippet!r} in {filename}"
