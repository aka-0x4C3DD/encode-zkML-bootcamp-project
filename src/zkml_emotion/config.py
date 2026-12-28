"""Runtime settings and configuration validation."""

from __future__ import annotations

import logging
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Literal

from packaging.version import InvalidVersion, Version
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from zkml_emotion.domain.exceptions import ConfigurationError
from zkml_emotion.domain.models import ClassifierProfile, PrivacyMode

logger = logging.getLogger(__name__)

_PACKAGE_REPO_ROOT = Path(__file__).resolve().parents[2]
_EMBED_ORIGIN_RE = re.compile(r"^https://[A-Za-z0-9.-]+(?::\d{1,5})?$")


def _resolve_default_base_dir() -> Path:
    """Return repository root in source checkouts, or cwd for installed wheels."""
    if (_PACKAGE_REPO_ROOT / "pyproject.toml").is_file():
        return _PACKAGE_REPO_ROOT
    return Path.cwd()


class Settings(BaseSettings):
    """Application settings loaded from environment variables with ZKML_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="ZKML_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "testing", "production"] = "development"
    secret_key: str | None = Field(default=None, repr=False)
    base_dir: Path = Field(default_factory=_resolve_default_base_dir)
    runtime_dir: Path | None = None

    privacy_backend: PrivacyMode = "fhe"
    classifier_profile: ClassifierProfile = "potion_8m"

    potion_model_id: str = "minishlab/potion-base-8M"
    potion_revision: str = "bf8b056651a2c21b8d2565580b8569da283cab23"
    hartmann_model_id: str = "j-hartmann/emotion-english-distilroberta-base"
    hartmann_revision: str = "0e1cd914e3d46199ed785853e12b57304e04178b"
    twitter_model_id: str = "cardiffnlp/twitter-roberta-base-emotion-multilabel-latest"
    twitter_revision: str = "30a56d88e47e493f08f93c786d49c526550b55b9"

    max_question_length: int = Field(default=500, ge=10, le=2000)
    default_post_limit: int = Field(default=20, ge=1, le=50)
    max_post_limit: int = Field(default=50, ge=1, le=100)
    max_zkp_posts: int = Field(default=8, ge=1, le=10)
    zkp_timeout_sec: float = Field(default=60.0, ge=5.0, le=600.0)
    min_similarity: float = Field(default=0.12, ge=-1.0, le=1.0)

    bluesky_public_appview: str = "https://public.api.bsky.app"
    bluesky_timeout_sec: float = Field(default=10.0, ge=1.0, le=60.0)
    bluesky_username: str = ""
    bluesky_app_password: str = Field(default="", repr=False)
    allow_operator_bluesky_fallback: bool = False
    release_sha: str = ""

    flask_host: str = "127.0.0.1"
    flask_port: int = Field(default=5000, ge=1, le=65535)
    flask_debug: bool = False
    session_cookie_secure: bool = False
    trust_proxy_headers: bool = False
    allow_embed_origin: str | None = None
    sync_ui: bool = False
    rate_limit_enabled: bool = True

    @field_validator("allow_embed_origin", mode="before")
    @classmethod
    def _validate_allow_embed_origin(cls, value: object) -> str | None:
        """Normalize and validate an optional HTTPS iframe embed origin."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("allow_embed_origin must be an HTTPS origin string.")
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _EMBED_ORIGIN_RE.fullmatch(cleaned):
            raise ValueError(
                "allow_embed_origin must match ^https://[A-Za-z0-9.-]+(?::\\d{1,5})?$ "
                "without path, query, or trailing slash."
            )
        return cleaned

    job_workers: int = Field(default=2, ge=1, le=8)
    max_queued_jobs: int = Field(default=16, ge=1, le=128)
    job_ttl_sec: int = Field(default=900, ge=30, le=86400)

    def resolve_runtime_dir(self) -> Path:
        """Return the resolved runtime artifacts directory."""
        if self.runtime_dir is not None:
            return Path(self.runtime_dir).resolve()
        return self.base_dir.resolve() / "runtime_artifacts"

    def resolve_models_dir(self) -> Path:
        """Return directory for exported ONNX artifacts."""
        return self.resolve_runtime_dir() / "models"

    def resolve_fhe_dir(self) -> Path:
        """Return directory for TenSEAL FHE public/client artifacts."""
        return self.resolve_runtime_dir() / "fhe"

    def resolve_ezkl_dir(self) -> Path:
        """Return directory for EZKL circuit, VK, PK, and SRS artifacts."""
        return self.resolve_runtime_dir() / "ezkl"

    def resolve_results_dir(self) -> Path:
        """Return directory for CLI visualization outputs."""
        return self.resolve_runtime_dir() / "results"

    def resolve_release_id(self) -> str | None:
        """Return configured or CI-injected revision identifier, or None if unset."""
        for candidate in (
            self.release_sha,
            os.environ.get("COMMIT_SHA", ""),
            os.environ.get("GIT_COMMIT_SHA", ""),
            os.environ.get("SOURCE_COMMIT", ""),
        ):
            cleaned = candidate.strip()
            if cleaned:
                return cleaned
        return None

    def validate_security(self) -> str:
        """Validate environment security invariants and return the active Flask secret key."""
        if self.allow_embed_origin and not (
            self.session_cookie_secure or self.env == "production"
        ):
            raise ConfigurationError(
                "ZKML_ALLOW_EMBED_ORIGIN requires secure session cookies "
                "(ZKML_ENV=production or ZKML_SESSION_COOKIE_SECURE=true)."
            )
        if self.env == "production":
            if self.flask_debug:
                raise ConfigurationError("ZKML_FLASK_DEBUG cannot be enabled in production.")
            if not self.secret_key or len(self.secret_key.strip()) < 32:
                raise ConfigurationError(
                    "ZKML_SECRET_KEY must be set (>= 32 chars) when ZKML_ENV=production."
                )
            return self.secret_key
        if self.secret_key:
            return self.secret_key
        env_fallback = os.environ.get("FLASK_SECRET_KEY")
        if env_fallback:
            return env_fallback
        if self.env == "development":
            logger.warning(
                "Using ephemeral secret key in development mode; set ZKML_SECRET_KEY to persist."
            )
        return secrets.token_hex(32)


def _parse_numpy_version(version_str: str) -> tuple[int, int, int]:
    """Parse and validate NumPy PEP 440 version against the 2.5.5 security floor."""
    try:
        parsed = Version(version_str)
    except InvalidVersion as exc:
        raise RuntimeError(f"Invalid NumPy version {version_str!r}.") from exc
    if parsed < Version("2.5.5"):
        raise RuntimeError(f"Unsupported NumPy version {version_str!r}; requires NumPy >= 2.5.5.")
    return (parsed.major, parsed.minor, parsed.micro)


def verify_runtime_compatibility() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Verify supported Python (>=3.12) and NumPy (>=2.5.5) runtime versions."""
    py_ver = (int(sys.version_info[0]), int(sys.version_info[1]), int(sys.version_info[2]))
    if py_ver < (3, 12, 0):
        raise RuntimeError(f"Unsupported Python runtime {py_ver}; requires Python >= (3, 12, 0).")
    import numpy as np

    np_ver = _parse_numpy_version(str(np.__version__))
    return py_ver, np_ver
