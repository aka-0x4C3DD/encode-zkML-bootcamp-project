"""HTTP routes for web UI, readiness probes, async jobs, and Split-Client FHE."""

from __future__ import annotations

import base64
import logging
from typing import Any, cast

from flask import (
    Blueprint,
    Flask,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    session,
)
from flask_limiter import Limiter
from pydantic import ValidationError as PydanticValidationError

from zkml_emotion.domain.exceptions import (
    AuthenticationError,
    ExternalServiceError,
    JobQueueFullError,
    PrivacyBackendError,
    ValidationError,
)
from zkml_emotion.services.pipeline import result_to_dict
from zkml_emotion.web import WebRuntimeState
from zkml_emotion.web.schemas import (
    AnalyzeRequest,
    AuthTestRequest,
    JobStatusRequest,
    SplitClientFHERequest,
    decode_strict_b64,
)

logger = logging.getLogger(__name__)

web_bp = Blueprint("zkml_web", __name__)


def _state() -> WebRuntimeState:
    """Return the active WebRuntimeState from Flask app extensions."""
    return cast(WebRuntimeState, current_app.extensions["zkml_state"])


def _extract_payload() -> dict[str, Any]:
    """Read JSON body if provided, falling back to form parameters."""
    if request.is_json:
        raw = request.get_json(silent=True)
        return raw if isinstance(raw, dict) else {}
    return dict(request.form.items())


def register_routes(app: Flask, limiter: Limiter) -> None:
    """Register blueprint routes and per-endpoint rate limits."""
    limiter.limit("20 per minute")(analyze_v1)
    limiter.limit("20 per minute")(analyze_legacy)
    limiter.limit("20 per minute")(fhe_classify)
    limiter.limit("10 per minute")(auth_test_v1)
    limiter.limit("10 per minute")(auth_test_legacy)
    app.register_blueprint(web_bp)


@web_bp.route("/", methods=["GET"])
def index() -> str:
    """Render the main emotion analysis UI."""
    settings = _state().settings
    return render_template(
        "index.html",
        default_backend=settings.privacy_backend,
        classifier_profile=settings.classifier_profile,
        max_zkp_posts=settings.max_zkp_posts,
        sync_ui=settings.sync_ui,
    )


@web_bp.route("/health", methods=["GET"])
def health() -> tuple[Response, int]:
    """Report service initialization and cryptographic backend readiness."""
    state = _state()
    if state.service is None:
        try:
            service = state.get_service()
        except Exception:
            return (
                jsonify(
                    {
                        "status": "degraded",
                        "error": state.last_error or "initialization_failed",
                        "privacy_backend": state.settings.privacy_backend,
                        "classifier_profile": state.settings.classifier_profile,
                    }
                ),
                503,
            )
    else:
        service = state.service

    prepared = service.is_backend_prepared()
    status_code = 200 if prepared else 503
    body: dict[str, Any] = {
        "status": "ready" if prepared else "unprepared",
        "privacy_backend": state.settings.privacy_backend,
        "classifier_profile": service.classifier.profile_name,
        "backend_prepared": prepared,
    }
    release_id = state.settings.resolve_release_id()
    if release_id:
        body["release"] = release_id[:12]
    return jsonify(body), status_code


def _resolve_analyze_credentials(
    req: AnalyzeRequest,
    settings: Any,
) -> tuple[str, str] | None:
    """Resolve user-supplied Bluesky credentials with explicit opt-in operator fallback."""
    if req.username and req.password:
        return (req.username, req.password)
    if req.username or req.password:
        return None
    if not getattr(settings, "allow_operator_bluesky_fallback", False):
        return None
    cfg_user = str(getattr(settings, "bluesky_username", "") or "").strip()
    cfg_pass = str(getattr(settings, "bluesky_app_password", "") or "")
    if cfg_user and cfg_pass:
        return (cfg_user, cfg_pass)
    return None


@web_bp.route("/api/v1/analyze", methods=["POST"])
def analyze_v1() -> tuple[Response, int]:
    """Validate request and submit bounded async or synchronous emotion-analysis job."""
    try:
        req = AnalyzeRequest.model_validate(_extract_payload())
    except PydanticValidationError:
        return jsonify({"error": "Invalid analysis request payload."}), 400

    state = _state()
    service = state.get_service()
    creds = _resolve_analyze_credentials(req, state.settings)

    if request.args.get("wait") == "true" or state.settings.sync_ui:
        return _execute_sync_analysis(service, req, creds)

    runner = state.get_job_runner()
    try:
        job = runner.submit(
            lambda cb: result_to_dict(
                service.analyze_question(
                    question=req.question,
                    limit=req.limit,
                    backend_mode=req.privacy_backend,
                    credentials=creds,
                    progress_cb=cb,
                )
            )
        )
    except JobQueueFullError:
        logger.warning("Async analysis submission rejected: queue full")
        return jsonify({"error": "Analysis queue is full. Please retry shortly."}), 429

    session["last_job_id"] = job.job_id
    return (
        jsonify(
            {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "poll_url": f"/api/v1/jobs/{job.job_id}",
            }
        ),
        202,
    )


def _render_job_status(job_id: str) -> tuple[Response, int]:
    """Build the JSON status response for an async analysis job."""
    runner = _state().get_job_runner()
    record = runner.get(job_id)
    if record is None:
        return jsonify({"error": "Job not found or expired."}), 404

    payload: dict[str, Any] = {
        "job_id": record.job_id,
        "status": record.status,
        "progress": record.progress,
        "message": record.message,
    }
    if record.status == "completed":
        payload["result"] = record.result
        _store_last_privacy((record.result or {}).get("privacy"))
    elif record.status == "failed":
        payload["error"] = record.error or "Analysis failed."
    return jsonify(payload), 200


@web_bp.route("/api/v1/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str) -> tuple[Response, int]:
    """Return status, progress, and completed result for an async analysis job."""
    return _render_job_status(job_id)


@web_bp.route("/api/v1/jobs/status", methods=["POST"])
def get_job_status() -> tuple[Response, int]:
    """Return async job status via constant URL and validated JSON body."""
    try:
        req = JobStatusRequest.model_validate(_extract_payload())
    except PydanticValidationError:
        return jsonify({"error": "Invalid job identifier."}), 400
    return _render_job_status(req.job_id)


@web_bp.route("/api/v1/fhe/public-info", methods=["GET"])
def fhe_public_info() -> tuple[Response, int]:
    """Expose classification head metadata for Split-Client FHE clients."""
    service = _state().get_service()
    spec = service.classifier.head_spec()
    return (
        jsonify(
            {
                "mode": "split_client_fhe_evaluator",
                "classifier_profile": service.classifier.profile_name,
                "head_architecture": spec.architecture,
                "input_dim": spec.input_dim,
                "output_dim": spec.output_dim,
                "labels": list(spec.labels),
                "poly_coeffs": list(spec.poly_coeffs),
                "head_manifest_sha256": spec.manifest_sha256,
            }
        ),
        200,
    )


@web_bp.route("/api/v1/fhe/classify", methods=["POST"])
def fhe_classify() -> tuple[Response, int]:
    """Evaluate client-encrypted feature ciphertexts using only a public CKKS context."""
    try:
        req = SplitClientFHERequest.model_validate(_extract_payload())
        pub_ctx = decode_strict_b64(req.public_context_b64, "public_context_b64")
        enc_features = decode_strict_b64(req.encrypted_features_b64, "encrypted_features_b64")
    except PydanticValidationError:
        return jsonify({"error": "Invalid split-client FHE request payload."}), 400
    except ValidationError:
        return jsonify({"error": "Invalid base64 payload encoding."}), 400

    service = _state().get_service()
    try:
        enc_logits = service.evaluate_split_client_fhe(pub_ctx, enc_features)
    except PrivacyBackendError as exc:
        logger.warning("Split-client FHE request rejected: %s", type(exc).__name__)
        return jsonify({"error": "Split-client FHE evaluation rejected."}), 400

    return (
        jsonify(
            {
                "success": True,
                "encrypted_logits_b64": base64.b64encode(enc_logits).decode("ascii"),
                "evaluator_context_is_private": False,
                "framing_format": "ZKF1",
            }
        ),
        200,
    )


@web_bp.route("/api/v1/auth/test", methods=["POST"])
def auth_test_v1() -> tuple[Response, int]:
    """Test optional Bluesky credentials without logging secrets."""
    try:
        req = AuthTestRequest.model_validate(_extract_payload())
    except PydanticValidationError:
        return jsonify({"error": "Both username and password are required."}), 400

    service = _state().get_service()
    if service.verify_credentials(req.username, req.password):
        return jsonify({"success": True, "message": "Authentication successful."}), 200
    return jsonify({"error": "Authentication failed. Invalid credentials."}), 401


@web_bp.route("/analyze", methods=["POST"])
def analyze_legacy() -> tuple[Response, int]:
    """Backward-compatible synchronous /analyze endpoint backed by AnalysisService."""
    try:
        req = AnalyzeRequest.model_validate(_extract_payload())
    except PydanticValidationError:
        return jsonify({"error": "Invalid analysis request payload."}), 400

    service = _state().get_service()
    creds = (req.username, req.password) if req.username and req.password else None
    return _execute_sync_analysis(service, req, creds)


@web_bp.route("/generate_proof", methods=["POST"])
def generate_proof_legacy() -> tuple[Response, int]:
    """Backward-compatible proof status endpoint reflecting real last verification state."""
    privacy_info = session.get("last_privacy")
    if not isinstance(privacy_info, dict):
        return jsonify({"error": "No verified analysis found in current session."}), 400
    verified = bool(privacy_info.get("verified"))
    is_mock = bool(privacy_info.get("is_mock"))
    return (
        jsonify(
            {
                "success": verified,
                "is_verified": verified,
                "is_mock": is_mock,
                "mode": privacy_info.get("mode"),
                "privacy_boundary": privacy_info.get("privacy_boundary"),
                "message": (
                    "Cryptographic evaluation verified."
                    if verified
                    else "Execution was unverified or mock-only."
                ),
            }
        ),
        200,
    )


@web_bp.route("/test_auth", methods=["POST"])
def auth_test_legacy() -> tuple[Response, int]:
    """Backward-compatible Bluesky credential test route."""
    return auth_test_v1()


def _execute_sync_analysis(
    service: Any,
    req: AnalyzeRequest,
    creds: tuple[str, str] | None,
) -> tuple[Response, int]:
    """Execute synchronous analysis and map domain errors cleanly."""
    try:
        result = service.analyze_question(
            question=req.question,
            limit=req.limit,
            backend_mode=req.privacy_backend,
            credentials=creds,
        )
    except ValidationError:
        return jsonify({"error": "Invalid analysis request."}), 400
    except AuthenticationError:
        return jsonify({"error": "Failed to authenticate with Bluesky."}), 401
    except ExternalServiceError:
        return jsonify({"error": "Unable to retrieve posts from Bluesky right now."}), 502
    except PrivacyBackendError as exc:
        logger.warning("Sync analysis privacy backend failure: %s", type(exc).__name__)
        return jsonify({"error": "Privacy backend execution failed."}), 422

    if result.post_count == 0:
        return jsonify({"error": "No posts found for the given question."}), 404

    payload = result_to_dict(result)
    _store_last_privacy(result.privacy)
    return jsonify(payload), 200


def _store_last_privacy(privacy: dict[str, Any] | None) -> None:
    """Persist verified/mock privacy summary flags in the current Flask session."""
    priv = privacy or {}
    session["last_privacy"] = {
        "mode": priv.get("mode"),
        "verified": bool(priv.get("verified")),
        "is_mock": bool(priv.get("is_mock")),
        "privacy_boundary": priv.get("privacy_boundary"),
    }
