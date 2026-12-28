"""Unit tests for Space bundle staging, URL validation, and deploy readiness gating."""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import hf_space

REPO_ROOT = Path(__file__).resolve().parents[2]
_ScriptEntry = tuple[int, bytes] | Callable[[], tuple[int, bytes]]


class _FakeResponse:
    """Minimal HTTPResponse stand-in for mocked HTTPSConnection probes."""

    def __init__(self, status: int, body: bytes) -> None:
        """Store HTTP status code and raw response body."""
        self.status = status
        self._body = body

    def read(self) -> bytes:
        """Return buffered response bytes."""
        return self._body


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


class _FakeHubApi:
    """In-memory Hub API double with zero network calls."""

    def __init__(
        self,
        stages: list[str],
        host: str | None = None,
        *,
        info_shas: list[str] | None = None,
        fail_runtime_once: bool = False,
        upload_oid: str = "revnew123456",
    ) -> None:
        """Initialize scripted runtime stages, revisions, and optional Space host override."""
        self.stages = list(stages)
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

    def __call__(self, *, token: str) -> _FakeHubApi:
        """Accept api_factory(token=...) instantiation and return self."""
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
        sha = (
            self.info_shas.pop(0)
            if len(self.info_shas) > 1
            else (self.info_shas[0] if self.info_shas else self.upload_oid)
        )
        return type("SpaceInfo", (), {"host": self.host, "sha": sha, "runtime": None})()

    def get_space_runtime(self, space_id: str) -> Any:
        """Pop the next scripted runtime stage."""
        del space_id
        if self.fail_runtime_once:
            self.fail_runtime_once = False
            raise OSError("Transient Space runtime poll error")
        stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
        return type("SpaceRuntime", (), {"stage": stage})()


def _assert_staged_contents(out_dir: Path) -> None:
    """Assert staged allowlisted files exist and forbidden paths are excluded."""
    for rel in (
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "requirements.txt",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "scripts/docker-entrypoint.sh",
    ):
        assert (out_dir / rel).is_file(), f"Missing staged file: {rel}"

    if os.name != "nt":
        mode = stat.S_IMODE((out_dir / "scripts" / "docker-entrypoint.sh").stat().st_mode)
        assert mode & stat.S_IXUSR

    space_readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in space_readme and "app_port: 5000" in space_readme
    assert space_readme == (REPO_ROOT / "deploy" / "huggingface" / "README.md").read_text(
        encoding="utf-8"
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


def test_hf_space_stage_copies_allowlist_and_blocks_escapes(tmp_path: Path) -> None:
    """Verify stage copies allowlisted inputs, omits forbidden files, and guards paths."""
    out_dir = tmp_path / "hf_stage"
    stale = out_dir / "stale.txt"
    out_dir.mkdir()
    stale.write_text("remove-me", encoding="utf-8")

    assert hf_space.main(["stage", "--out-dir", str(out_dir)]) == 0
    assert not stale.exists()
    _assert_staged_contents(out_dir)

    staged_rel_paths = [p.relative_to(out_dir) for p in out_dir.rglob("*")]
    assert any(p.parts[:2] == ("src", "zkml_emotion") for p in staged_rel_paths)
    has_pyc = any(
        "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"} for p in staged_rel_paths
    )
    assert not has_pyc

    for bad_dir in (Path("/etc/zkml-escape"), REPO_ROOT):
        with pytest.raises(ValueError):
            hf_space.resolve_safe_dir(bad_dir, REPO_ROOT)
    assert hf_space.main(["stage", "--out-dir", "/etc/zkml-escape"]) == 2


def test_hf_space_url_normalization_and_secret_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate Space URL normalization, HTTPS checks, and token/secret guards."""
    assert hf_space.normalize_space_url("aka-0x4C3DD/zkml-emotion") == (
        "https://aka-0x4c3dd-zkml-emotion.hf.space"
    )
    assert hf_space.normalize_space_url("a/b", host="https://custom.hf.space/") == (
        "https://custom.hf.space"
    )
    for bad in ("http://insecure.hf.space", "https://user@host.hf.space", "https://bad host"):
        with pytest.raises(ValueError):
            hf_space.normalize_space_url("a/b", host=bad)
    with pytest.raises(ValueError, match="Invalid"):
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
    fake_api = _FakeHubApi(stages=["BUILDING", "RUNNING"], upload_oid="revnew123456")
    def _ready_health() -> tuple[int, bytes]:
        payload = {"status": "ready", "release": fake_api.last_release_sha}
        return (200, json.dumps(payload).encode("utf-8"))

    fake_http = _FakeHTTPSConnectionFactory(
        {
            "/health": [
                (503, json.dumps({"status": "unprepared"}).encode("utf-8")),
                _ready_health,
            ],
            "/": [(200, b"<html>ok</html>")],
        }
    )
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
        api_factory=fake_api,
    )
    assert space_url == "https://aka-0x4c3dd-zkml-emotion.hf.space"
    assert gh_output.read_text(encoding="utf-8") == "space_url=https://aka-0x4c3dd-zkml-emotion.hf.space\n"
    assert dict((k, v) for _, k, v in fake_api.variables) == hf_space.SPACE_VARIABLES
    assert fake_api.uploads[0]["delete_patterns"] == ["*"]
    assert [req[3] for req in fake_http.requests] == ["/health", "/health", "/"]


def test_hf_space_deploy_waits_for_new_revision_and_rejects_stale_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ignore stale RUNNING probes, retry runtime errors, and fail on missing commit OID."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setenv("ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)
    monkeypatch.setenv("GITHUB_SHA", "deadbeef1234567890")
    monkeypatch.setattr(hf_space.time, "sleep", lambda _s: None)

    api_stale = _FakeHubApi(
        stages=["RUNNING", "BUILDING", "RUNNING"],
        info_shas=["rev-old", "revnew123456"],
        fail_runtime_once=True,
    )
    def _ready_health() -> tuple[int, bytes]:
        payload = {"status": "ready", "release": api_stale.last_release_sha[:12]}
        return (200, json.dumps(payload).encode("utf-8"))

    http_stale = _FakeHTTPSConnectionFactory(
        {
            "/health": [
                (200, json.dumps({"status": "ready", "release": "000000000000"}).encode("utf-8")),
                _ready_health,
            ],
            "/": [(200, b"<html>ok</html>")],
        }
    )
    monkeypatch.setattr(hf_space.http.client, "HTTPSConnection", http_stale)
    space_url = hf_space.deploy_space(
        REPO_ROOT,
        "aka-0x4C3DD/zkml-emotion",
        runtime_deadline_sec=30.0,
        poll_interval_sec=0.0,
        api_factory=api_stale,
    )
    assert space_url == "https://aka-0x4c3dd-zkml-emotion.hf.space"
    assert [req[3] for req in http_stale.requests] == ["/health", "/health", "/"]

    with pytest.raises(RuntimeError, match="commit revision id"):
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            poll_interval_sec=0.0,
            api_factory=_FakeHubApi(stages=["RUNNING"], upload_oid=""),
        )


def test_hf_space_deploy_fails_fast_on_build_error_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abort deploy immediately when Space runtime enters BUILD_ERROR."""
    monkeypatch.setattr(hf_space.time, "sleep", lambda _s: None)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setenv("ZKML_SECRET_KEY", "prod-secret-" + "k" * 32)
    with pytest.raises(RuntimeError, match="BUILD_ERROR"):
        hf_space.deploy_space(
            REPO_ROOT,
            "aka-0x4C3DD/zkml-emotion",
            runtime_deadline_sec=30.0,
            poll_interval_sec=0.0,
            api_factory=_FakeHubApi(stages=["BUILDING", "BUILD_ERROR"]),
        )
