"""Unit tests for GitHub Pages site generation, live deployment checks, and workflows."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

from scripts import build_pages, verify_live_deployment, verify_streamlit_live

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


def test_build_pages_renders_live_demo_when_app_url_is_set(tmp_path: Path) -> None:
    """Verify build_pages renders Launch Live Demo and assets when app_url is set."""
    out_dir = tmp_path / "pages_site"
    rc = build_pages.main(
        [
            "--out-dir",
            str(out_dir),
            "--app-url",
            "https://zkml-demo.streamlit.app/",
            "--repo-url",
            "https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project",
            "--pages-url",
            "https://aka-0x4c3dd.github.io/encode-zkML-bootcamp-project/?tag=a&b=1",
        ]
    )
    assert rc == 0

    rendered = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "{{" not in rendered and "}}" not in rendered
    assert "Launch Live Demo" in rendered
    assert "View Source on GitHub" in rendered
    assert "Live Demo" in rendered
    extractor = build_pages._RelativeLinkExtractor()
    extractor.feed(rendered)
    assert _has_parsed_url(extractor.refs, netloc="zkml-demo.streamlit.app")
    assert _has_parsed_url(
        extractor.refs,
        netloc="aka-0x4c3dd.github.io",
        path="/encode-zkML-bootcamp-project/",
        query="tag=a&b=1",
    )
    for rel in (".nojekyll", "index.html", "styles.css", "assets/ui-live-analysis.png"):
        assert (out_dir / rel).exists(), f"Missing built Pages artifact: {rel}"


def test_build_pages_renders_honest_repo_links_when_app_url_is_empty(tmp_path: Path) -> None:
    """Never render Launch Live CTAs pointing to GitHub when LIVE_APP_URL is unset."""
    out_dir = tmp_path / "pages_unset"
    rc = build_pages.main(
        [
            "--out-dir",
            str(out_dir),
            "--app-url",
            "",
            "--repo-url",
            "https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project",
        ]
    )
    assert rc == 0
    rendered = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "{{" not in rendered and "}}" not in rendered
    assert "Browse Source on GitHub" in rendered
    assert "Streamlit Entrypoint" in rendered
    assert "Launch Live" not in rendered


def test_build_pages_rejects_leapcell_and_bad_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject retired .leapcell.app URLs, unsafe output dirs, and missing assets."""
    with pytest.raises(ValueError, match="leapcell"):
        build_pages.build_pages(
            REPO_ROOT,
            tmp_path / "leapcell_out",
            app_url="https://zkml.leapcell.app",
        )
    assert (
        build_pages.main(
            ["--out-dir", str(tmp_path / "leapcell_cli"), "--app-url", "https://zkml.leapcell.app"]
        )
        == 2
    )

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
    assert verify_live_deployment.validate_https_endpoint("https://zkml-demo.streamlit.app/") == (
        "https://zkml-demo.streamlit.app"
    )
    for bad in (
        "http://zkml-demo.streamlit.app",
        "https://user:pw@zkml-demo.streamlit.app",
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
        "https://zkml-api.example.invalid/",
        raw_hook_url="https://hooks.example.invalid/trigger",
        expected_sha="abcdef1234567890",
        deadline_sec=30.0,
        poll_interval_sec=0.0,
    )
    assert live == "https://zkml-api.example.invalid"
    assert gh_out.read_text(encoding="utf-8") == "app_url=https://zkml-api.example.invalid\n"
    assert calls[0] == ("POST", "https://hooks.example.invalid/trigger")
    assert calls[-1] == ("GET", "https://zkml-api.example.invalid/")
    with pytest.raises(ValueError, match="--expected-sha"):
        verify_live_deployment.verify_live_deployment(
            "https://zkml-api.example.invalid/",
            raw_hook_url="https://hooks.example.invalid/trigger",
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


def test_verify_streamlit_live_cli_and_url_validation() -> None:
    """Validate Streamlit browser verifier CLI options and target URL rules."""
    args = verify_streamlit_live.parse_args(
        [
            "--url",
            "https://zkml-demo.streamlit.app/",
            "--start-local",
            "--check-flask",
            "--headed=false",
            "--timeout-sec",
            "45",
        ]
    )
    assert args.url == "https://zkml-demo.streamlit.app/"
    assert args.start_local is True
    assert args.check_flask is True
    assert args.headed is False
    assert args.timeout_sec == 45.0
    assert verify_streamlit_live.parse_args(["--headed"]).headed is True

    assert (
        verify_streamlit_live.validate_target_url("https://zkml-demo.streamlit.app/")
        == "https://zkml-demo.streamlit.app"
    )
    assert verify_streamlit_live.validate_target_url("http://127.0.0.1:8501/") == (
        "http://127.0.0.1:8501"
    )
    for bad in (
        "http://zkml-demo.streamlit.app",
        "https://zkml.leapcell.app",
        "https://user:pass@zkml-demo.streamlit.app",
        "https://bad host.streamlit.app",
        "",
    ):
        with pytest.raises(ValueError):
            verify_streamlit_live.validate_target_url(bad)


def test_verify_streamlit_live_browser_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Chromium discovery honors explicit path, env var, system path, and fallback."""
    explicit_bin = tmp_path / "custom-chromium"
    explicit_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    explicit_bin.chmod(0o755)
    env_bin = tmp_path / "env-chromium"
    env_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    env_bin.chmod(0o755)

    monkeypatch.setenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", str(env_bin))
    assert verify_streamlit_live.discover_chromium_executable(str(explicit_bin)) == str(
        explicit_bin
    )
    assert verify_streamlit_live.discover_chromium_executable() == str(env_bin)

    with pytest.raises(FileNotFoundError):
        verify_streamlit_live.discover_chromium_executable(str(tmp_path / "missing-browser"))

    monkeypatch.delenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", raising=False)
    monkeypatch.setattr(
        verify_streamlit_live.Path,
        "is_file",
        lambda self: False,
    )
    monkeypatch.setattr(
        verify_streamlit_live.shutil,
        "which",
        lambda name: "/usr/bin/chromium" if name == "chromium" else None,
    )
    assert verify_streamlit_live.discover_chromium_executable() == "/usr/bin/chromium"

    monkeypatch.setattr(verify_streamlit_live.shutil, "which", lambda _name: None)
    assert verify_streamlit_live.discover_chromium_executable() is None


def test_verify_streamlit_live_wake_and_parity_helpers() -> None:
    """Verify Streamlit wake-button handling, score parsing, and numerical parity checks."""
    assert verify_streamlit_live.is_wake_button_text("Yes, get this app back up!")
    assert not verify_streamlit_live.is_wake_button_text("Analyse text")

    class _FakeLocator:
        def __init__(self, visible: bool) -> None:
            self._visible = visible
            self.clicked = False
            self.first = self

        def count(self) -> int:
            return 1 if self._visible else 0

        def is_visible(self, timeout: int = 0) -> bool:
            del timeout
            return self._visible

        def click(self, timeout: int = 0) -> None:
            del timeout
            self.clicked = True

    class _FakePage:
        def __init__(self, visible: bool) -> None:
            self.locator_obj = _FakeLocator(visible)

        def get_by_role(self, role: str, *, name: str) -> _FakeLocator:
            assert role == "button"
            assert name == verify_streamlit_live.WAKE_BUTTON_TEXT
            return self.locator_obj

        def wait_for_timeout(self, ms: int) -> None:
            del ms

    awake_page = _FakePage(visible=False)
    assert verify_streamlit_live.maybe_wake_streamlit_app(awake_page) is False

    sleeping_page = _FakePage(visible=True)
    assert verify_streamlit_live.maybe_wake_streamlit_app(sleeping_page) is True
    assert sleeping_page.locator_obj.clicked is True

    expected = {
        "anger": 0.05,
        "disgust": 0.02,
        "fear": 0.03,
        "joy": 0.70,
        "neutral": 0.10,
        "sadness": 0.04,
        "surprise": 0.06,
    }
    percent_table = "\n".join(f"{label}  {val * 100:.1f}%" for label, val in expected.items())
    parsed = verify_streamlit_live.parse_emotion_scores_from_text(percent_table)
    assert verify_streamlit_live.check_emotion_scores_parity(parsed, expected) == []
    drifted = {**parsed, "joy": 12.0}
    mismatches = verify_streamlit_live.check_emotion_scores_parity(drifted, expected)
    assert len(mismatches) == 1 and "joy" in mismatches[0]


def test_verify_streamlit_live_mode_disclosure_and_bluesky_locator() -> None:
    """Verify Actual Processing Mode check and Bluesky label-based input locator."""
    verify_streamlit_live._assert_actual_processing_mode(
        "Processing mode\nPlaintext Baseline [Available]\n"
        "Actual Processing Mode: Plaintext Baseline (unverified) — runs direct NumPy."
    )
    with pytest.raises(AssertionError, match="Actual Processing Mode"):
        verify_streamlit_live._assert_actual_processing_mode("Plaintext Baseline [Available]")

    class _FakeInputPage:
        def __init__(self, label_count: int) -> None:
            self._label_count = label_count

        def get_by_label(self, label: str) -> object:
            assert label == "Topic or question"
            return type(
                "L",
                (),
                {"count": lambda _s: self._label_count, "first": "labeled_input"},
            )()

        def locator(self, selector: str) -> object:
            assert selector == 'input[type="text"]'
            return type("L", (), {"first": "fallback_input"})()

    assert verify_streamlit_live._locate_bluesky_query_input(_FakeInputPage(1)) == "labeled_input"
    assert verify_streamlit_live._locate_bluesky_query_input(_FakeInputPage(0)) == "fallback_input"

    with pytest.raises(AssertionError, match="Expected 7 parsed emotion scores"):
        verify_streamlit_live._verify_local_python_parity("hello", {"joy": 90.0})

    table_rows = [
        ["", "Emotion", "Score (%)", "Dominant Count"],
        ["0", "Anger", "5.0", "0"],
        ["1", "Disgust", "2.0%", "0"],
        ["2", "Fear", "3.0", "0"],
        ["3", "Joy", "70.0", "1"],
        ["4", "Neutral", "10.0", "0"],
        ["5", "Sadness", "4.0", "0"],
        ["6", "Surprise", "6.0", "0"],
    ]
    parsed_table = verify_streamlit_live.parse_emotion_scores_from_table_rows(table_rows)
    assert len(parsed_table) == 7 and parsed_table["joy"] == 70.0
    assert (
        verify_streamlit_live.check_emotion_scores_parity(
            parsed_table,
            {
                "anger": 0.05,
                "disgust": 0.02,
                "fear": 0.03,
                "joy": 0.70,
                "neutral": 0.10,
                "sadness": 0.04,
                "surprise": 0.06,
            },
        )
        == []
    )


def _extract_uses_values(workflow_text: str) -> list[str]:
    """Extract all GitHub Actions `uses:` targets from a workflow YAML file."""
    return [
        line.strip().split("uses:", 1)[1].strip()
        for line in workflow_text.splitlines()
        if line.strip().startswith(("uses:", "- uses:"))
    ]


def test_leapcell_workflow_is_deleted() -> None:
    """Confirm retired deploy-leapcell.yml workflow has been removed."""
    assert not (WORKFLOW_DIR / "deploy-leapcell.yml").exists()


@pytest.mark.parametrize(
    ("filename", "env_name", "required_snippets", "forbidden_snippets"),
    [
        (
            "deploy-hf-space.yml",
            "huggingface-spaces",
            (
                "persist-credentials: false",
                "name: huggingface-spaces",
                "scripts/hf_space.py deploy",
            ),
            ("leapcell",),
        ),
        (
            "deploy-pages.yml",
            "github-pages",
            (
                "persist-credentials: false",
                "name: github-pages",
                "scripts/build_pages.py",
                "--app-url",
                "LIVE_APP_URL",
            ),
            ("HF_SPACE_URL", "leapcell"),
        ),
    ],
)
def test_deployment_workflows_are_sha_pinned_and_environment_wired(
    filename: str,
    env_name: str,
    required_snippets: tuple[str, ...],
    forbidden_snippets: tuple[str, ...],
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
    for forbidden in forbidden_snippets:
        assert forbidden.lower() not in content.lower(), f"Forbidden {forbidden!r} in {filename}"
