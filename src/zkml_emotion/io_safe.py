"""Path-traversal-safe artifact serialization helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def write_text_artifact(base_dir: Path, filename: str, content: str) -> Path:
    """Safely write text to a single filename strictly contained inside base_dir."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError(f"Unsafe artifact filename: {filename!r}")

    base_real = os.path.realpath(base_dir)
    os.makedirs(base_real, exist_ok=True)
    target_real = os.path.realpath(os.path.join(base_real, filename))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ValueError(f"Path traversal blocked for artifact {filename!r}.")
    if not target_real.startswith(base_real + os.sep):
        raise ValueError(f"Artifact path escaped base directory: {filename!r}.")

    with open(target_real, "w", encoding="utf-8") as handle:
        handle.write(content)
    return Path(target_real)


def write_json_artifact(base_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    """Safely serialize JSON dictionary inside base_dir."""
    return write_text_artifact(base_dir, filename, json.dumps(payload, indent=2) + "\n")
