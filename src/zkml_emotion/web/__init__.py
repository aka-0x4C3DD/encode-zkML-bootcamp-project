"""Hardened Flask application factory with lazy initialization and CSRF/CSP."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from flask import Flask, Response, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix

from zkml_emotion.config import Settings
from zkml_emotion.logging_config import configure_logging
from zkml_emotion.services.jobs import JobRunner
from zkml_emotion.services.pipeline import AnalysisService

logger = logging.getLogger(__name__)

def _build_csp_policy(allow_embed_origin: str | None) -> str:
    """Build Content-Security-Policy header value with optional HTTPS frame ancestor."""
    frame_ancestors = (
        f"frame-ancestors 'self' {allow_embed_origin}; "
        if allow_embed_origin
        else "frame-ancestors 'none'; "
    )
    return (
        "default-src 'self'; "
        "script-src 'self' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
        "font-src 'self' https://cdnjs.cloudflare.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        f"{frame_ancestors}"
        "base-uri 'self'; "
        "form-action 'self'"
    )


@dataclass(slots=True)
class WebRuntimeState:
    """Thread-safe container holding lazily initialized services and job runner."""

    settings: Settings
    init_lock: threading.Lock
    service: AnalysisService | None = None
    job_runner: JobRunner | None = None
    last_error: str | None = None

    def get_service(self) -> AnalysisService:
        """Lazily construct and cache AnalysisService inside a lock."""
        if self.service is not None:
            return self.service
        with self.init_lock:
            if self.service is None:
                try:
                    self.service = AnalysisService(settings=self.settings)
                    self.last_error = None
                except Exception as exc:
                    self.last_error = type(exc).__name__
                    raise
            return self.service

    def get_job_runner(self) -> JobRunner:
        """Lazily construct and cache bounded JobRunner inside a lock."""
        if self.job_runner is not None:
            return self.job_runner
        with self.init_lock:
            if self.job_runner is None:
                self.job_runner = JobRunner(
                    max_workers=self.settings.job_workers,
                    max_queued=self.settings.max_queued_jobs,
                    ttl_sec=self.settings.job_ttl_sec,
                )
            return self.job_runner


def create_app(
    settings: Settings | None = None,
    service: AnalysisService | None = None,
    job_runner: JobRunner | None = None,
) -> Flask:
    """Create and configure the hardened Flask web application without import side effects."""
    active_settings = settings or Settings()
    configure_logging()
    secret_key = active_settings.validate_security()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        static_url_path="/static",
    )
    app.config["SECRET_KEY"] = secret_key
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = (
        "None" if active_settings.allow_embed_origin else "Lax"
    )
    app.config["SESSION_COOKIE_SECURE"] = bool(
        active_settings.session_cookie_secure or active_settings.env == "production"
    )
    if active_settings.trust_proxy_headers:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]
    app.config["WTF_CSRF_TIME_LIMIT"] = 3600
    app.config["RATELIMIT_ENABLED"] = active_settings.rate_limit_enabled
    app.config["MAX_CONTENT_LENGTH"] = 140 * 1024 * 1024
    app.debug = bool(active_settings.flask_debug and active_settings.env != "production")

    csrf = CSRFProtect()
    csrf.init_app(app)

    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=["120 per minute"],
        storage_uri="memory://",
    )

    state = WebRuntimeState(
        settings=active_settings,
        init_lock=threading.Lock(),
        service=service,
        job_runner=job_runner,
    )
    app.extensions["zkml_state"] = state
    app.extensions["zkml_limiter"] = limiter

    from zkml_emotion.web.routes import register_routes

    register_routes(app, limiter)
    _register_security_hooks(
        app,
        csp_policy=_build_csp_policy(active_settings.allow_embed_origin),
        allow_frame_embed=active_settings.allow_embed_origin is not None,
    )
    return app


def _register_security_hooks(
    app: Flask,
    *,
    csp_policy: str,
    allow_frame_embed: bool,
) -> None:
    """Attach security headers and sanitized error handlers."""

    @app.after_request
    def _apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("Content-Security-Policy", csp_policy)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if not allow_frame_embed:
            response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "geolocation=(), microphone=(), camera=()",
        )
        return response

    @app.errorhandler(CSRFError)
    def _handle_csrf_error(_exc: CSRFError) -> tuple[Response, int]:
        return jsonify({"error": "Invalid or missing CSRF token."}), 400

    @app.errorhandler(429)
    def _handle_rate_limit(_exc: Any) -> tuple[Response, int]:
        return jsonify({"error": "Rate limit exceeded. Please retry later."}), 429

    @app.errorhandler(500)
    def _handle_internal_error(_exc: Any) -> tuple[Response, int]:
        error_id = uuid.uuid4().hex[:12]
        logger.error("Unhandled HTTP 500 (error_id=%s)", error_id)
        return jsonify({"error": "Internal server error.", "error_id": error_id}), 500
