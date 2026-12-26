"""Structured logging configuration with credential and token redaction."""

from __future__ import annotations

import logging
import re

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)(password|passwd|secret_key|token|api_key)\s*[:=]\s*\S+"),
        r"\1=[REDACTED]",
    ),
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(cookie\s*[:=]\s*)\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(https?://)[^/:@\s]+:[^/@\s]+@"),
        r"\1[REDACTED]@",
    ),
)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials, tokens, and cookies from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact sensitive values from formatted log record messages."""
        rendered = record.getMessage()
        scrubbed = redact_text(rendered)
        if scrubbed != rendered:
            record.msg = scrubbed
            record.args = ()
        return True


def redact_text(text: str) -> str:
    """Return text with common secret/credential patterns replaced by [REDACTED]."""
    result = text
    for pattern, replacement in _REDACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once with SecretRedactingFilter attached."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    else:
        root.setLevel(getattr(logging, level.upper(), logging.INFO))

    for handler in root.handlers:
        if not any(isinstance(flt, SecretRedactingFilter) for flt in handler.filters):
            handler.addFilter(SecretRedactingFilter())
