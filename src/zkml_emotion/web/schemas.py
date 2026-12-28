"""Pydantic request validation and clamping schemas for the Flask API."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from zkml_emotion.domain.exceptions import ValidationError
from zkml_emotion.domain.models import PrivacyMode

MAX_FHE_B64_CHARS = 128 * 1024 * 1024


class AnalyzeRequest(BaseModel):
    """Validated input schema for emotion analysis endpoints."""

    question: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=20, ge=1, le=50)
    privacy_backend: PrivacyMode | None = None
    username: str | None = Field(default=None, max_length=256)
    password: str | None = Field(default=None, max_length=256)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned

    @field_validator("username")
    @classmethod
    def _clean_username(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("privacy_backend", mode="before")
    @classmethod
    def _blank_backend_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_credential_pair(self) -> AnalyzeRequest:
        if bool(self.username) != bool(self.password):
            raise ValueError("Both username and password must be supplied together.")
        return self


class AuthTestRequest(BaseModel):
    """Validated schema for optional Bluesky credential verification."""

    username: str = Field(min_length=1, max_length=256)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def _strip_username(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Username must not be blank.")
        return stripped


class SplitClientFHERequest(BaseModel):
    """Validated schema for client-encrypted Split-Client FHE classification."""

    public_context_b64: str = Field(min_length=8, max_length=MAX_FHE_B64_CHARS)
    encrypted_features_b64: str = Field(min_length=8, max_length=MAX_FHE_B64_CHARS)


class JobStatusRequest(BaseModel):
    """Validated schema for constant-URL async job status polling."""

    job_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


def decode_strict_b64(encoded: str, field_name: str) -> bytes:
    """Decode base64 strictly without ignoring invalid characters."""
    try:
        return base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValidationError(f"Malformed base64 payload in {field_name}.") from exc
