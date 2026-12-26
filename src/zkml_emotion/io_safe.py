"""Path-traversal-safe artifact serialization helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def resolve_contained_path(
    base_dir: Path,
    filename: str,
    *,
    create_base: bool = True,
) -> Path:
    """Resolve a single-segment filename strictly contained inside base_dir."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError(f"Unsafe artifact filename: {filename!r}")

    base_real = os.path.realpath(base_dir)
    if create_base:
        os.makedirs(base_real, exist_ok=True)
    target_real = os.path.realpath(os.path.join(base_real, filename))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ValueError(f"Path traversal blocked for artifact {filename!r}.")
    if not target_real.startswith(base_real + os.sep):
        raise ValueError(f"Artifact path escaped base directory: {filename!r}.")
    return Path(target_real)


def resolve_contained_dir(
    base_dir: Path,
    dirname: str,
    *,
    create: bool = True,
) -> Path:
    """Resolve a single-segment subdirectory strictly contained inside base_dir."""
    target = resolve_contained_path(base_dir, dirname, create_base=create)
    if create:
        os.makedirs(target, exist_ok=True)
    return target


def write_bytes_artifact(
    base_dir: Path,
    filename: str,
    content: bytes,
    *,
    mode: int | None = None,
) -> Path:
    """Safely write binary bytes to a single filename strictly inside base_dir."""
    target = resolve_contained_path(base_dir, filename, create_base=True)
    if mode is not None:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, mode)
            else:
                os.chmod(target, mode)
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(content)
        finally:
            if fd != -1:
                os.close(fd)
        return target

    with open(target, "wb") as handle:
        handle.write(content)
    return target


def write_text_artifact(base_dir: Path, filename: str, content: str) -> Path:
    """Safely write text to a single filename strictly contained inside base_dir."""
    target = resolve_contained_path(base_dir, filename, create_base=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(content)
    return target


def write_json_artifact(base_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    """Safely serialize JSON dictionary inside base_dir."""
    return write_text_artifact(base_dir, filename, json.dumps(payload, indent=2) + "\n")
