"""Unit tests for container runtime invariants, entrypoint contract, proxy, and embed headers."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - invokes bash entrypoint with controlled PATH shims
from pathlib import Path

import pytest
from flask import Flask, jsonify, request
from pydantic import ValidationError as PydanticValidationError
from werkzeug.middleware.proxy_fix import ProxyFix

from tests.conftest import (
    FakeEmotionClassifier,
    FakePostFetcher,
    extract_csrf_token,
    make_synthetic_head_spec,
)
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ConfigurationError
from zkml_emotion.services.pipeline import AnalysisService
from zkml_emotion.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
ENTRYPOINT_SH_PATH = REPO_ROOT / "scripts" / "docker-entrypoint.sh"


def _make_offline_service(tmp_path: Path, cfg: Settings) -> AnalysisService:
    """Create a deterministic offline AnalysisService for Flask app factory tests."""
    spec = make_synthetic_head_spec(tmp_path)
    svc = AnalysisService(
        settings=cfg,
        classifier=FakeEmotionClassifier(spec),
        fetcher=FakePostFetcher(),
    )
    svc.prepare_backend("plaintext")
    return svc


def _write_executable_shim(path: Path, script_body: str) -> None:
    """Write a UTF-8 script and mark it executable."""
    path.write_text(script_body, encoding="utf-8")
    path.chmod(0o755)


def _zkml_shim_source(
    log_path: Path,
    state_dir: Path,
    fail_primary_prepare: bool,
    fail_prewarm_csv: str,
) -> str:
    """Render minimal Python shim source simulating zkml-emotion CLI commands."""
    return f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args, log_path, state_dir = sys.argv[1:], Path({str(log_path)!r}), Path({str(state_dir)!r})
fail_primary = {fail_primary_prepare!r}
fail_prewarm = {{b for b in {fail_prewarm_csv!r}.split(",") if b}}
runtime_dir = Path(os.environ["ZKML_RUNTIME_DIR"])
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "cmd": "zkml-emotion", "args": args, "runtime_dir": str(runtime_dir),
        "hf_home": os.environ.get("HF_HOME"), "xdg_cache_home": os.environ.get("XDG_CACHE_HOME"),
    }}) + "\\n")
subcmd = args[0] if args else ""
primary = os.environ.get("ZKML_PRIVACY_BACKEND", "fhe")
backend = args[args.index("--backend") + 1] if "--backend" in args else primary
marker = state_dir / f"prepared_{{backend}}"
if subcmd == "export-model":
    (runtime_dir / "models").mkdir(parents=True, exist_ok=True)
    (runtime_dir / "models" / "emotion_head.onnx").write_bytes(b"onnx")
elif subcmd == "prepare-backend":
    if "--check" in args:
        primary_ok = backend == primary and (state_dir / "prepared_primary").exists()
        sys.exit(0 if (primary_ok or marker.exists()) else 1)
    if backend == primary and fail_primary:
        sys.stderr.write("simulated primary prepare failure\\n"); sys.exit(3)
    if backend in fail_prewarm:
        sys.stderr.write(f"simulated transient CDN error for {{backend}}\\n"); sys.exit(4)
    marker.write_text("1", encoding="utf-8")
    if backend == primary:
        (state_dir / "prepared_primary").write_text("1", encoding="utf-8")
"""


def _gunicorn_shim_source(log_path: Path) -> str:
    """Render minimal Python shim source recording gunicorn invocations."""
    return f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with Path({str(log_path)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "cmd": "gunicorn", "args": sys.argv[1:], "runtime_dir": os.environ.get("ZKML_RUNTIME_DIR"),
        "hf_home": os.environ.get("HF_HOME"), "xdg_cache_home": os.environ.get("XDG_CACHE_HOME"),
    }}) + "\\n")
"""


def _install_entrypoint_shims(
    tmp_path: Path,
    *,
    initially_prepared: bool = True,
    fail_primary_prepare: bool = False,
    fail_prewarm_backends: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    """Create executable zkml-emotion and gunicorn shims in tmp_path/bin."""
    bin_dir = tmp_path / "bin"
    state_dir = tmp_path / "shim_state"
    log_path = tmp_path / "shim_calls.jsonl"
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    if initially_prepared:
        (state_dir / "prepared_primary").write_text("1", encoding="utf-8")
    zkml_src = _zkml_shim_source(
        log_path, state_dir, fail_primary_prepare, ",".join(fail_prewarm_backends)
    )
    _write_executable_shim(bin_dir / "zkml-emotion", zkml_src)
    _write_executable_shim(bin_dir / "gunicorn", _gunicorn_shim_source(log_path))
    return bin_dir, log_path


def _run_entrypoint(
    bin_dir: Path,
    env_overrides: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    """Execute scripts/docker-entrypoint.sh with controlled PATH and environment."""
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        **env_overrides,
    }
    return subprocess.run(  # noqa: S603  # nosec B603, B607
        ["bash", str(ENTRYPOINT_SH_PATH)],  # noqa: S607
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def _read_shim_log(log_path: Path) -> list[dict[str, object]]:
    """Load JSON lines recorded by entrypoint command shims."""
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_settings_proxy_and_embed_origin_defaults_and_validation(tmp_path: Path) -> None:
    """Validate Settings defaults, HTTPS origin normalization, and cookie security guards."""
    defaults = Settings(env="testing", base_dir=tmp_path)
    assert defaults.trust_proxy_headers is False
    assert defaults.allow_embed_origin is None

    for blank in ("", "   ", "\t\n"):
        cfg = Settings(env="testing", base_dir=tmp_path, allow_embed_origin=blank)
        assert cfg.allow_embed_origin is None

    trimmed = Settings(
        env="testing",
        base_dir=tmp_path,
        session_cookie_secure=True,
        allow_embed_origin="  https://huggingface.co  ",
    )
    assert trimmed.allow_embed_origin == "https://huggingface.co"

    with_port = Settings(
        env="testing",
        base_dir=tmp_path,
        session_cookie_secure=True,
        allow_embed_origin="https://sub-1.example.org:8443",
    )
    assert with_port.allow_embed_origin == "https://sub-1.example.org:8443"

    for invalid in (
        "http://huggingface.co",
        "https://huggingface.co/",
        "https://huggingface.co/spaces/foo",
        "https://huggingface.co?embed=1",
        "https://user:pass@huggingface.co",
        "not-a-url",
        12345,
    ):
        with pytest.raises((ValueError, PydanticValidationError)):
            Settings(env="testing", base_dir=tmp_path, allow_embed_origin=invalid)  # type: ignore[arg-type]

    insecure_embed = Settings(
        env="development",
        base_dir=tmp_path,
        session_cookie_secure=False,
        allow_embed_origin="https://huggingface.co",
    )
    with pytest.raises(ConfigurationError, match="secure session cookies"):
        insecure_embed.validate_security()

    secure_nonprod = Settings(
        env="testing",
        base_dir=tmp_path,
        session_cookie_secure=True,
        allow_embed_origin="https://huggingface.co",
    )
    assert len(secure_nonprod.validate_security()) >= 32


def test_create_app_default_security_and_proxy_headers_disabled(tmp_path: Path) -> None:
    """Verify default create_app keeps ProxyFix off, Lax cookies, DENY framing, and CSP."""
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        privacy_backend="plaintext",
        rate_limit_enabled=False,
    )
    app = create_app(settings=cfg, service=_make_offline_service(tmp_path, cfg))
    assert not isinstance(app.wsgi_app, ProxyFix)
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert app.config["SESSION_COOKIE_SECURE"] is False

    @app.route("/_test_proxy_probe")
    def _probe():
        return jsonify(
            {
                "remote_addr": request.remote_addr,
                "is_secure": request.is_secure,
            }
        )

    client = app.test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert home.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in home.headers["Content-Security-Policy"]

    probe = client.get(
        "/_test_proxy_probe",
        headers={
            "X-Forwarded-For": "203.0.113.42",
            "X-Forwarded-Proto": "https",
        },
        environ_base={"REMOTE_ADDR": "10.0.0.2"},
    )
    assert probe.status_code == 200
    assert probe.get_json() == {"remote_addr": "10.0.0.2", "is_secure": False}


def _attach_proxy_probe_route(app: Flask) -> None:
    """Register temporary route echoing ProxyFix-derived request attributes."""

    @app.route("/_test_proxy_probe")
    def _probe():
        return jsonify({
            "remote_addr": request.remote_addr,
            "is_secure": request.is_secure,
            "scheme": request.scheme,
            "host": request.host,
        })


def test_create_app_with_proxy_fix_and_production_embed_origin(tmp_path: Path) -> None:
    """Verify ProxyFix extraction and SameSite=None/frame-ancestors when embed origin is set."""
    cfg = Settings(
        env="production",
        secret_key="prod-secret-key-" + "x" * 32,
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        privacy_backend="plaintext",
        rate_limit_enabled=False,
        trust_proxy_headers=True,
        allow_embed_origin="https://huggingface.co",
    )
    app = create_app(settings=cfg, service=_make_offline_service(tmp_path, cfg))
    assert isinstance(app.wsgi_app, ProxyFix)
    assert app.config["SESSION_COOKIE_SAMESITE"] == "None" and app.config["SESSION_COOKIE_SECURE"]
    _attach_proxy_probe_route(app)

    client = app.test_client()
    hdrs = {
        "X-Forwarded-For": "203.0.113.42",
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "aka-0x4c3dd-zkml-emotion.hf.space",
    }
    probe = client.get("/_test_proxy_probe", headers=hdrs, environ_base={"REMOTE_ADDR": "10.0.0.2"})
    assert probe.status_code == 200 and probe.get_json() == {
        "remote_addr": "203.0.113.42",
        "is_secure": True,
        "scheme": "https",
        "host": "aka-0x4c3dd-zkml-emotion.hf.space",
    }
    home = client.get("/", base_url="https://aka-0x4c3dd-zkml-emotion.hf.space")
    csp = home.headers["Content-Security-Policy"]
    assert home.status_code == 200 and "X-Frame-Options" not in home.headers
    assert "frame-ancestors 'self' https://huggingface.co" in csp and "frame-ancestors" in csp
    assert "frame-ancestors 'none'" not in csp
    assert any("SameSite=None" in c and "Secure" in c for c in home.headers.getlist("Set-Cookie"))
    csrf = extract_csrf_token(home.get_data(as_text=True))
    auth_hdrs = {"X-CSRFToken": csrf, "Referer": "https://aka-0x4c3dd-zkml-emotion.hf.space/"}
    auth_resp = client.post(
        "/api/v1/auth/test",
        base_url="https://aka-0x4c3dd-zkml-emotion.hf.space",
        json={"username": "alice.bsky.social", "password": "app-password-demo"},
        headers=auth_hdrs,
    )
    assert auth_resp.status_code == 200, auth_resp.get_json()


def test_dockerfile_security_uid_and_entrypoint_invariants() -> None:
    """Assert Dockerfile preserves UID 10001, HOME=/tmp, 1777 runtime dirs, CMD, and HEALTHCHECK."""
    dockerfile = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "USER 10001:10001" in dockerfile
    assert "HOME=/tmp" in dockerfile
    assert (
        "chmod 0775 /app/runtime_artifacts /app/runtime_artifacts/.cache "
        "/app/runtime_artifacts/.cache/huggingface" in dockerfile
    )
    assert 'CMD ["/usr/local/bin/zkml-entrypoint.sh"]' in dockerfile
    assert "\nENTRYPOINT " not in dockerfile

    healthcheck_lines = [
        line for line in dockerfile.splitlines() if "HEALTHCHECK" in line or "127.0.0.1" in line
    ]
    joined_hc = " ".join(healthcheck_lines)
    assert "os.environ.get('PORT')" in joined_hc
    assert "os.environ.get('ZKML_FLASK_PORT')" in joined_hc
    assert "/health" in joined_hc


def test_docker_entrypoint_honors_port_and_skips_prepared_backend(tmp_path: Path) -> None:
    """Verify entrypoint skips export/prepare when already ready and binds PORT."""
    runtime_dir = tmp_path / "writable_runtime"
    bin_dir, log_path = _install_entrypoint_shims(tmp_path, initially_prepared=True)

    proc = _run_entrypoint(
        bin_dir,
        {
            "PORT": "7860",
            "ZKML_FLASK_PORT": "5000",
            "ZKML_RUNTIME_DIR": str(runtime_dir),
            "ZKML_PRIVACY_BACKEND": "fhe",
        },
    )
    assert proc.returncode == 0, proc.stderr
    calls = _read_shim_log(log_path)
    assert [c["cmd"] for c in calls] == ["zkml-emotion", "gunicorn"]
    assert calls[0]["args"] == ["prepare-backend", "--check"]
    assert calls[1]["args"] == [
        "--workers",
        "1",
        "--threads",
        "4",
        "--bind",
        "0.0.0.0:7860",
        "--timeout",
        "120",
        "zkml_emotion.web:create_app()",
    ]


def test_docker_entrypoint_tmpdir_fallback_primary_init_and_prewarm(tmp_path: Path) -> None:
    """Verify unwritable runtime_dir falls back to TMPDIR, initializes primary, and prewarms."""
    blocked_runtime = tmp_path / "unwritable_runtime_file"
    blocked_runtime.write_text("occupied", encoding="utf-8")
    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()

    bin_dir, log_path = _install_entrypoint_shims(
        tmp_path,
        initially_prepared=False,
        fail_prewarm_backends=("zkp",),
    )

    proc = _run_entrypoint(
        bin_dir,
        {
            "TMPDIR": str(fallback_tmp),
            "ZKML_RUNTIME_DIR": str(blocked_runtime),
            "HF_HOME": str(blocked_runtime / ".cache" / "huggingface"),
            "XDG_CACHE_HOME": str(blocked_runtime / ".cache"),
            "ZKML_PRIVACY_BACKEND": "fhe",
            "ZKML_PREWARM_BACKENDS": "fhe, zkp , plaintext",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "Warning: failed to prewarm backend 'zkp'; continuing startup." in proc.stderr

    expected_runtime = str(fallback_tmp / "zkml_runtime_artifacts")
    assert (Path(expected_runtime) / "models" / "emotion_head.onnx").is_file()

    calls = _read_shim_log(log_path)
    zkml_args = [c["args"] for c in calls if c["cmd"] == "zkml-emotion"]
    assert zkml_args == [
        ["prepare-backend", "--check"],
        ["export-model"],
        ["prepare-backend"],
        ["prepare-backend", "--check"],
        ["prepare-backend", "--backend", "zkp", "--check"],
        ["prepare-backend", "--backend", "zkp"],
        ["prepare-backend", "--backend", "plaintext", "--check"],
        ["prepare-backend", "--backend", "plaintext"],
    ]
    gunicorn_call = next(c for c in calls if c["cmd"] == "gunicorn")
    assert gunicorn_call["runtime_dir"] == expected_runtime
    assert gunicorn_call["hf_home"] == f"{expected_runtime}/.cache/huggingface"
    assert gunicorn_call["xdg_cache_home"] == f"{expected_runtime}/.cache"


def test_docker_entrypoint_fails_fast_when_primary_backend_prepare_fails(tmp_path: Path) -> None:
    """Abort startup without launching gunicorn when primary backend preparation fails."""
    runtime_dir = tmp_path / "rt"
    bin_dir, log_path = _install_entrypoint_shims(
        tmp_path,
        initially_prepared=False,
        fail_primary_prepare=True,
    )

    proc = _run_entrypoint(
        bin_dir,
        {
            "ZKML_RUNTIME_DIR": str(runtime_dir),
            "ZKML_PRIVACY_BACKEND": "fhe",
        },
    )
    assert proc.returncode != 0
    calls = _read_shim_log(log_path)
    assert not any(c["cmd"] == "gunicorn" for c in calls)


def test_settings_sync_ui_and_secret_repr_redaction(tmp_path: Path) -> None:
    """Keep secret_key and bluesky_app_password out of Settings repr() and default sync_ui off."""
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        secret_key="super-secret-value-" + "z" * 24,
        bluesky_username="alice.bsky.social",
        bluesky_app_password="app-password-secret-xyz",
        sync_ui=True,
    )
    assert cfg.sync_ui is True
    assert cfg.bluesky_username == "alice.bsky.social"
    rendered = repr(cfg)
    assert "super-secret-value" not in rendered
    assert "app-password-secret-xyz" not in rendered


def test_docker_entrypoint_seeds_prebuilt_public_artifacts(tmp_path: Path) -> None:
    """Copy prebaked models, ezkl, and HF cache files into writable runtime_dir cleanly."""
    prebuilt = tmp_path / "prebuilt_artifacts"
    (prebuilt / "models").mkdir(parents=True)
    (prebuilt / "ezkl").mkdir(parents=True)
    (prebuilt / ".cache" / "huggingface").mkdir(parents=True)
    (prebuilt / "models" / "emotion_head.onnx").write_bytes(b"prebuilt-onnx")
    (prebuilt / "ezkl" / "ezkl.prepared.json").write_text("{}", encoding="utf-8")
    (prebuilt / ".cache" / "huggingface" / "model.safetensors").write_bytes(b"weights")

    runtime_dir = tmp_path / "ephemeral_tmp_rt"
    hf_home = runtime_dir / ".cache" / "huggingface"
    bin_dir, log_path = _install_entrypoint_shims(tmp_path, initially_prepared=True)

    proc = _run_entrypoint(
        bin_dir,
        {
            "ZKML_RUNTIME_DIR": str(runtime_dir),
            "ZKML_PREBUILT_DIR": str(prebuilt),
            "HF_HOME": str(hf_home),
            "XDG_CACHE_HOME": str(runtime_dir / ".cache"),
            "ZKML_PRIVACY_BACKEND": "zkp",
        },
    )
    assert proc.returncode == 0, proc.stderr
    seeded_onnx = runtime_dir / "models" / "emotion_head.onnx"
    seeded_ezkl = runtime_dir / "ezkl" / "ezkl.prepared.json"
    seeded_hf = hf_home / "model.safetensors"
    assert seeded_onnx.is_file() and not seeded_onnx.is_symlink()
    assert seeded_onnx.read_bytes() == b"prebuilt-onnx"
    assert seeded_ezkl.is_file() and seeded_ezkl.read_text(encoding="utf-8") == "{}"
    assert seeded_hf.is_file() and seeded_hf.read_bytes() == b"weights"
    calls = _read_shim_log(log_path)
    assert [c["cmd"] for c in calls] == ["zkml-emotion", "gunicorn"]


def test_docker_entrypoint_writable_dir_assigns_hf_home_with_prebuilt_dir(tmp_path: Path) -> None:
    """Assign HF_HOME and XDG_CACHE_HOME under set -u when runtime_dir is already writable."""
    prebuilt = tmp_path / "prebuilt"
    (prebuilt / ".cache" / "huggingface").mkdir(parents=True)
    (prebuilt / ".cache" / "huggingface" / "weights.bin").write_bytes(b"ok")
    runtime_dir = tmp_path / "writable_rt"
    runtime_dir.mkdir()
    bin_dir, log_path = _install_entrypoint_shims(tmp_path, initially_prepared=True)
    proc = _run_entrypoint(
        bin_dir,
        {"ZKML_RUNTIME_DIR": str(runtime_dir), "ZKML_PREBUILT_DIR": str(prebuilt)},
    )
    assert proc.returncode == 0, proc.stderr
    assert (runtime_dir / ".cache" / "huggingface" / "weights.bin").read_bytes() == b"ok"
    calls = _read_shim_log(log_path)
    assert calls[1]["hf_home"] == str(runtime_dir / ".cache" / "huggingface")
