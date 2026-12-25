"""Typed domain exceptions for zkML emotion analysis."""


class ZkmlError(Exception):
    """Base exception for all application domain errors."""


class ConfigurationError(ZkmlError):
    """Raised when required configuration or secrets are invalid or missing."""


class ValidationError(ZkmlError):
    """Raised when request inputs or domain payloads fail validation."""


class ExternalServiceError(ZkmlError):
    """Raised when upstream Bluesky or model-hub operations fail."""


class AuthenticationError(ZkmlError):
    """Raised when Bluesky credentials are rejected."""


class ModelLoadError(ZkmlError):
    """Raised when an encoder, classification head, or ONNX artifact fails to load."""


class PrivacyBackendError(ZkmlError):
    """Raised when FHE or ZKP preparation, execution, or verification fails."""


class JobQueueFullError(ZkmlError):
    """Raised when the background analysis queue reaches capacity."""
