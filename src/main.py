"""Backward-compatible CLI shim delegating to zkml_emotion.cli."""

from __future__ import annotations

import sys

from zkml_emotion.cli import main, visualize_emotions

__all__ = ["main", "visualize_emotions"]

if __name__ == "__main__":
    sys.exit(main())
