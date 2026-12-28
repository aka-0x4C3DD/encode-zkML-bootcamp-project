"""Unit tests for HF Space staging/deploy, GitHub Pages builder, and workflow hygiene."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import huggingface_hub
import pytest

from scripts import build_pages, hf_space, verify_live_deployment

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}(?:\s+#.*)?$")


class _FakeResponse:
    """Minimal HTTPResponse stand-in for mocked HTTPSConnection probes."""

    def __init__(self, status: int, body: bytes) -> None:
        """Store HTTP status code and raw response body."""
        self.status = status
        self._body = body

    def read(self) -> bytes:
        """Return buffered response bytes."""
        return self._body


_ScriptEntry = tuple[int, bytes] | Callable[[], tuple[int, bytes]]


class _FakeHTTPSConnectionFactory:
    """Callable HTTPSConnection mock recording requests and yielding scripted responses."""

    def __init__(self, script: dict[str, list[_ScriptEntry]]) -> None:
        """Initialize per-path FIFO queues of (status, body) entries or callables."""
        self.script: dict[str, list[_ScriptEntry]] = {
            path: list(items) for path, items in script.items()
        }
        self.requests: list[tuple[str, int, str, str]] = []

    def __call__(self, host: str, port: int = 443, timeout: float = 10.0) -> _FakeHTTPSConnection:
        """Construct a connection bound to this factory's scripted responses."""
        del timeout
        return _FakeHTTPSConnection(self, host, port)


class _FakeHTTPSConnection:
    """Single mocked HTTPSConnection instance."""

    def __init__(self, factory: _FakeHTTPSConnectionFactory, host: str, port: int) -> None:
        """Bind connection host/port to parent factory."""
        self._factory = factory
        self._host = host
        self._port = port
        self._last_path = "/"

    def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
        """Record request metadata."""
        del headers
        self._last_path = path
        self._factory.requests.append((self._host, self._port, method, path))

    def getresponse(self) -> _FakeResponse:
        """Pop the next scripted response for the requested path."""
        queue = self._factory.script[self._last_path]
        entry = queue.pop(0) if len(queue) > 1 else queue[0]
        status, body = entry() if callable(entry) else entry
        return _FakeResponse(status, body)

    def close(self) -> None:
        """No-op close hook."""


class _FakeHfApi:
    """In-memory Hugging Face HfApi double with zero network calls."""

    def __init__(
        self,
        stages: list[str],
        host: str | None = None,
        *,
        runtime_shas: list[str] | None = None,
        info_shas: list[str] | None = None,
        fail_runtime_once: bool = False,
        upload_oid: str = "revnew123456",
    ) -> None:
        """Initialize scripted runtime stages, revisions, and optional Space host override."""
        self.stages = list(stages)
        self.runtime_shas = list(runtime_shas or [])
        self.info_shas = list(info_shas) if info_shas is not None else [upload_oid]
        self.fail_runtime_once = fail_runtime_once
        self.upload_oid = upload_oid
        self.last_release_sha = ""
        self.host = host
        self.created_repos: list[dict[str, Any]] = []
        self.secrets: list[tuple[str, str, str]] = []
        self.variables: list[tuple[str, str, str]] = []
        self.uploads: list[dict[str, Any]] = []
        self.token: str | None = None

    def __call__(self, *, token: str) -> _FakeHfApi:
        """Accept HfApi(token=...) instantiation and return self."""
        self.token = token
        return self

    def create_repo(self, **kwargs: Any) -> None:
        """Record Space repository creation call."""
        self.created_repos.append(kwargs)

    def add_space_secret(self, *, repo_id: str, key: str, value: str) -> None:
        """Record Space secret assignment."""
        self.secrets.append((repo_id, key, value))

    def add_space_variable(self, *, repo_id: str, key: str, value: str) -> None:
        """Record Space variable assignment."""
        self.variables.append((repo_id, key, value))

    def upload_folder(self, **kwargs: Any) -> Any:
        """Record folder upload parameters, release tag, and return CommitInfo-like object."""
        dockerfile_text = (Path(kwargs["folder_path"]) / "Dockerfile").read_text(encoding="utf-8")
        match = re.search(r'ARG ZKML_RELEASE_SHA="([^"]*)"', dockerfile_text)
        self.last_release_sha = match.group(1) if match else ""
        staged_files = sorted(
            str(p.relative_to(kwargs["folder_path"]))
            for p in Path(kwargs["folder_path"]).rglob("*")
            if p.is_file()
        )
        self.uploads.append({**kwargs, "staged_files": staged_files})
        return SimpleNamespace(oid=self.upload_oid)

    def space_info(self, space_id: str) -> Any:
        """Return Space metadata namespace with optional host and active HEAD SHA."""
        del space_id
        sha = self.info_shas.pop(0) if len(self.info_shas) > 1 else (
            self.info_shas[0] if self.info_shas else self.upload_oid
        )
        return type("SpaceInfo", (), {"host": self.host, "sha": sha, "runtime": None})()

    def get_space_runtime(self, space_id: str) -> Any:
        """Pop the next scripted runtime stage and optional raw SHA."""
        del space_id
        if self.fail_runtime_once:
            self.fail_runtime_once = False
            raise OSError("Transient Space runtime poll error")
        stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
        raw_sha = (
            self.runtime_shas.pop(0)
            if len(self.runtime_shas) > 1
            else (self.runtime_shas[0] if self.runtime_shas else "")
        )
        return type("SpaceRuntime", (), {"stage": stage, "raw": {"sha": raw_sha}})()


def test_hf_space_stage_copies_allowlist_and_blocks_escapes(tmp_path: Path) -> None:
    """Verify stage copies allowlisted inputs, omits forbidden files, and guards paths."""
    out_dir = tmp_path / "hf_stage"
    stale = out_dir / "stale.txt"
    out_dir.mkdir()
    stale.write_text("remove-me", encoding="utf-8")

    assert hf_space.main(["stage", "--out-dir", str(out_dir)]) == 0
    assert not stale.exists()

    expected_files = {
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "requirements.txt",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "scripts/docker-entrypoint.sh",
    }
    for rel in expected_files:
        assert (out_dir / rel).is_file(), f"Missing staged file: {rel}"

    if os.name != "nt":
        mode = stat.S_IMODE((out_dir / "scripts" / "docker-entrypoint.sh").stat().st_mode)
        assert mode & stat.S_IXUSR

    space_readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in space_readme
    assert "app_port: 5000" in space_readme
    assert "license: unlicense" in space_readme
    assert space_readme == (REPO_ROOT / "deploy" / "huggingface" / "README.md").read_text(
        encoding="utf-8"
    )

    staged_rel_paths = [p.relative_to(out_dir) for p in out_dir.rglob("*")]
    assert any(p.parts[:2] == ("src", "zkml_emotion") for p in staged_rel_paths)
    assert not any(
        "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"} for p in staged_rel_paths
    )
    for forbidden in (
        ".env",
        ".git",
        ".github",
        "tests",
        "runtime_artifacts",
        "screenshots",
        "_site",
    ):
        assert not (out_dir / forbidden).exists()

    for bad_dir in (Path("/etc/zkml-escape"), REPO_ROOT):
        with pytest.raises(ValueError):
            hf_space.resolve_safe_dir(bad_dir, REPO_ROOT)
    assert hf_space.main(["stage", "--out-dir", "/etc/zkml-escape"]) == 2


def test_hf_space_url_normalization_and_secret_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate .hf.space URL normalization, HTTPS checks, and HF_TOKEN/ZKML_SECRET_KEY guards."""
    assert (
        hf_space.normalize_space_url("aka-0x4C3DD/zkml-emotion")
        == "https://aka-0x4c3dd-zkml-emotion.hf.space"
    )
    assert (
        hf_space.normalize_space_url("Owner_1/my.space_app")
        == "https://owner-1-my-space-app.hf.space"
    )
    assert (
        hf_space.normalize_space_url("a/b", host="https://custom.hf.space/")
        == "https://custom.hf.space"
    )

    for bad_url_host in (
        "http://insecure.hf.space",
        "https://user@host.hf.space",
        "https://bad host",
    ):
        with pytest.raises(ValueError):
            hf_space.normalize_space_url("a/b", host=bad_url_host)

    with pytest.raises(ValueError, match="Invalid Hugging Face Space ID"):
        hf_space.normalize_space_url("only-one-part")

    with pytest.raises(ValueError, match="non-HTTPS"):
        hf_space._https_get("http://aka-0x4c3dd-zkml-emotion.hf.space/health")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("ZKML_SECRET_KEY", "s" * 32)
    assert hf_space.main(["deploy", "--space-id", "aka-0x4C3DD/zkml-emotion"]) == 2

    monkeypatch.setenv("HF_TOKEN", "hf_dummy_token_for_unit_test")
    monkeypatch.setenv("ZKML_SECRET_KEY", "too-short")
    assert hf_space.main(["deploy", "--space-id", "aka-0x4C3DD/zkml-emotion"]) == 2


def test_hf_space_deploy_configures_space_retries_health_and_writes_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify deploy configures vars/secrets, retries /health 503->200, and writes output."""
    fake_api = _FakeHfApi(
        stages=["BUILDING", "RUNNING"],
        runtime_shas=["rev-old", "revnew123456"],
        upload_oid="revnew123456",
    )
    fake_http = _FakeHTTPSConnectionFactory(
        {
            "/health": [
                (503, json.dumps({"status": "unprepared"}).encode("utf-8")),
                lambda: (
                    200,
                    json.dumps(
                        {"status": "ready", "release": fake_api.last_release_sha}
                    ).encode("utf-8"),
                ),
            ],
            "/": [(200, b"<html>ok</html>")],
        }
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", fake_api)
    monkeypatch.setattr(hf_space.http.client, "HTTPSConnection", fake_http)
    monkeypatch.setattr(hf_space.time, "sleep", lambda _s: None)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setenv("ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)

    gh_output = tmp_path / "github_output.txt"
    space_url = hf_space.deploy_space(
        REPO_ROOT,
        "aka-0x4C3DD/zkml-emotion",
        github_output=gh_output,
        runtime_deadline_sec=30.0,
        health_deadline_sec=30.0,
        poll_interval_sec=0.0,
    )
    assert space_url == "https://aka-0x4c3dd-zkml-emotion.hf.space"
    assert gh_output.read_text(encoding="utf-8") == (
        "space_url=https://aka-0x4c3dd-zkml-emotion.hf.space\n"
    )
    assert fake_api.created_repos == [
        {
            "repo_id": "aka-0x4C3DD/zkml-emotion",
            "repo_type": "space",
            "space_sdk": "docker",
            "exist_ok": True,
        }
    ]
    assert fake_api.secrets == [
        ("aka-0x4C3DD/zkml-emotion", "ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)
    ]
    assert dict((k, v) for _, k, v in fake_api.variables) == hf_space.SPACE_VARIABLES
    assert fake_api.uploads[0]["delete_patterns"] == ["*"]
    assert "README.md" in fake_api.uploads[0]["staged_files"]
    assert [req[3] for req in fake_http.requests] == ["/health", "/health", "/"]


def test_hf_space_deploy_waits_for_new_revision_and_rejects_stale_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ignore stale RUNNING health probes and abort if the new revision fails to build."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setenv("ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)
    monkeypatch.setenv("GITHUB_SHA", "deadbeef1234567890")
    monkeypatch.setattr(hf_space.time, "sleep", lambda _s: None)

    api_stale = _FakeHfApi(
        stages=["RUNNING", "BUILDING", "RUNNING"],
        info_shas=["rev-old", "revnew123456"],
        fail_runtime_once=True,
    )
    http_stale = _FakeHTTPSConnectionFactory(
        {
            "/health": [
                (200, json.dumps({"status": "ready", "release": "000000000000"}).encode("utf-8")),
                lambda: (
                    200,
                    json.dumps(
                        {"status": "ready", "release": api_stale.last_release_sha[:12]}
                    ).encode("utf-8"),
                ),
            ],
            "/": [(200, b"<html>ok</html>")],
        }
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", api_stale)
    monkeypatch.setattr(hf_space.http.client, "HTTPSConnection", http_stale)
    assert (
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            runtime_deadline_sec=30.0,
            poll_interval_sec=0.0,
        )
        == "https://aka-0x4c3dd-zkml-emotion.hf.space"
    )
    assert [req[3] for req in http_stale.requests] == ["/health", "/health", "/"]

    api_fail = _FakeHfApi(stages=["RUNNING", "RUNNING", "BUILD_ERROR"])
    http_fail = _FakeHTTPSConnectionFactory(
        {
            "/health": [
                (200, json.dumps({"status": "ready", "release": "000000000000"}).encode("utf-8")),
            ],
            "/": [(200, b"<html>ok</html>")],
        }
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", api_fail)
    monkeypatch.setattr(hf_space.http.client, "HTTPSConnection", http_fail)
    with pytest.raises(RuntimeError, match="BUILD_ERROR"):
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            runtime_deadline_sec=30.0,
            poll_interval_sec=0.0,
        )

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi(stages=["RUNNING"], upload_oid=""))
    with pytest.raises(RuntimeError, match="commit revision id"):
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            runtime_deadline_sec=30.0,
            poll_interval_sec=0.0,
        )


def test_hf_space_deploy_fails_fast_on_build_error_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abort deploy immediately when Space runtime enters BUILD_ERROR."""
    fake_api = _FakeHfApi(stages=["BUILDING", "BUILD_ERROR"])
    monkeypatch.setattr(huggingface_hub, "HfApi", fake_api)
    monkeypatch.setattr(hf_space.time, "sleep", lambda _s: None)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setenv("ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)

    with pytest.raises(RuntimeError, match="BUILD_ERROR"):
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            runtime_deadline_sec=30.0,
            poll_interval_sec=0.0,
        )


def test_build_pages_renders_assets_escapes_urls_and_rejects_broken_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify build_pages.py outputs clean HTML/assets and fails on missing assets or bad links."""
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
    assert "{{" not in rendered and "}}" not in rendered
    assert "Launch Live Web App" in rendered
    extractor = build_pages._RelativeLinkExtractor()
    extractor.feed(rendered)
    parsed_refs = [urlparse(ref) for ref in extractor.refs]
    assert any(
        p.scheme == "https" and p.netloc == "aka-0x4c3dd-zkml-emotion.hf.space"
        for p in parsed_refs
    )
    assert any(
        p.scheme == "https"
        and p.netloc == "aka-0x4c3dd.github.io"
        and p.path == "/encode-zkML-bootcamp-project/"
        and p.query == "tag=a&b=1"
        for p in parsed_refs
    )

    for rel in (
        ".nojekyll",
        "index.html",
        "styles.css",
        "assets/ui-live-analysis.png",
        "LICENSE.txt",
        "THIRD_PARTY_NOTICES.md",
        "SECURITY.md",
    ):
        assert (out_dir / rel).exists(), f"Missing built Pages artifact: {rel}"

    with pytest.raises(ValueError, match="Unsafe output directory"):
        build_pages.build_pages(REPO_ROOT, Path("/etc/pages-escape"))

    # Clone minimal Pages inputs into a temp repo and remove the screenshot to verify failure.
    mini_repo = tmp_path / "mini_repo"
    (mini_repo / "docs" / "pages").mkdir(parents=True)
    (mini_repo / "screenshots").mkdir()
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", "SECURITY.md"):
        shutil.copy2(REPO_ROOT / name, mini_repo / name)
    shutil.copy2(
        REPO_ROOT / "docs" / "pages" / "index.html", mini_repo / "docs" / "pages" / "index.html"
    )
    shutil.copy2(
        REPO_ROOT / "docs" / "pages" / "styles.css", mini_repo / "docs" / "pages" / "styles.css"
    )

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


def _extract_uses_values(workflow_text: str) -> list[str]:
    """Extract all GitHub Actions `uses:` targets from a workflow YAML file."""
    targets: list[str] = []
    for line in workflow_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("uses:") or stripped.startswith("- uses:"):
            _, rhs = stripped.split("uses:", 1)
            targets.append(rhs.strip())
    return targets


def test_verify_live_deployment_polls_health_checks_headers_and_triggers_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate HTTPS URLs, redacted hook errors, /health release checks, and output guards."""
    assert (
        verify_live_deployment.validate_https_endpoint("https://zkml.leapcell.app/")
        == "https://zkml.leapcell.app"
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

    calls: list[tuple[str, str]] = []
    health_seq: list[tuple[int, dict[str, str], bytes]] = [
        (200, {}, b"[]"),
        (
            200,
            {},
            json.dumps(
                {"status": "ready", "backend_prepared": True, "release": "0000000stale"}
            ).encode("utf-8"),
        ),
        (
            200,
            {},
            json.dumps(
                {"status": "ready", "backend_prepared": True, "release": "abcdef123456"}
            ).encode("utf-8"),
        ),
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
        return (
            200,
            {"content-security-policy": "default-src 'self'", "x-content-type-options": "nosniff"},
            b"<html>ok</html>",
        )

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
    assert calls == [
        ("POST", "https://hooks.leapcell.invalid/trigger"),
        ("GET", "https://zkml.leapcell.app/health"),
        ("GET", "https://zkml.leapcell.app/health"),
        ("GET", "https://zkml.leapcell.app/health"),
        ("GET", "https://zkml.leapcell.app/"),
    ]
    with pytest.raises(ValueError, match="--expected-sha"):
        verify_live_deployment.verify_live_deployment(
            "https://zkml.leapcell.app/",
            raw_hook_url="https://hooks.leapcell.invalid/trigger",
        )
    with pytest.raises(ValueError, match="Unsafe github-output"):
        verify_live_deployment._write_app_url_output("/etc/zkml-escape-out", "https://a.example")
    symlink_out = tmp_path / "sym_out.txt"
    symlink_out.symlink_to(tmp_path / "real_target.txt")
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(symlink_out))
    symlink_dir = tmp_path / "sym_parent"
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(symlink_dir / "out.txt"))
    with pytest.raises(ValueError, match="parent traversal"):
        verify_live_deployment._resolve_safe_output_path(str(real_dir / ".." / "out.txt"))
    sym_outside = tmp_path / "sym_outside"
    sym_outside.symlink_to("/etc")
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_outside / "out.txt"))
    assert verify_live_deployment._release_matches("v1.2.3", "v1.2.3")
    assert verify_live_deployment._release_matches("abcdef123456", "abcdef1234567890")
    assert not verify_live_deployment._release_matches("x", "x")
    assert not verify_live_deployment._release_matches("abcdef1", "abcdef123456")
    assert not verify_live_deployment._release_matches("abcdef123456", "a")
    real_prefix = tmp_path / "real_os"
    real_runner = real_prefix / "runner_temp"
    real_runner.mkdir(parents=True)
    alias_prefix = tmp_path / "alias_os"
    alias_prefix.symlink_to(real_prefix)
    monkeypatch.setenv("RUNNER_TEMP", str(real_runner))
    sym_to_root = real_runner / "sym_to_root"
    sym_to_root.symlink_to(real_runner)
    with pytest.raises(ValueError, match="symlinked"):
        verify_live_deployment._resolve_safe_output_path(str(sym_to_root / "out.txt"))
    alias_out = alias_prefix / "runner_temp" / "nested" / "out.txt"
    assert verify_live_deployment._resolve_safe_output_path(str(alias_out)) == (
        real_runner / "nested" / "out.txt"
    ).resolve()
    assert verify_live_deployment.main(["--app-url", "http://insecure.invalid"]) == 2


@pytest.mark.parametrize(
    ("filename", "env_name", "required_snippets"),
    [
        (
            "deploy-leapcell.yml",
            "leapcell-hobby",
            (
                "persist-credentials: false",
                "name: leapcell-hobby",
                "url: ${{ steps.verify.outputs.app_url }}",
                "scripts/verify_live_deployment.py",
                "contents: read",
            ),
        ),
        (
            "deploy-hf-space.yml",
            "huggingface-spaces",
            (
                "persist-credentials: false",
                "name: huggingface-spaces",
                "url: ${{ steps.deploy.outputs.space_url }}",
                "scripts/hf_space.py deploy",
                "contents: read",
                "workflow_dispatch:",
            ),
        ),
        (
            "deploy-pages.yml",
            "github-pages",
            (
                "persist-credentials: false",
                "name: github-pages",
                "url: ${{ steps.deployment.outputs.page_url }}",
                "scripts/build_pages.py",
                "--app-url",
                "pages: write",
                "id-token: write",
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
    wf_path = WORKFLOW_DIR / filename
    content = wf_path.read_text(encoding="utf-8")
    uses_targets = _extract_uses_values(content)
    assert uses_targets, f"No uses: directives found in {filename}"
    for target in uses_targets:
        assert SHA_PIN_RE.match(target), f"Unpinned action in {filename}: {target}"

    assert f"name: {env_name}" in content
    for snippet in required_snippets:
        assert snippet in content, f"Missing {snippet!r} in {filename}"
