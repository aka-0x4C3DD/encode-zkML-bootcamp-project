"""Subprocess worker stub that deliberately exceeds EZKL proof timeout."""

import threading
from pathlib import Path


def slow_spawn_prove_worker(paths: dict[str, str]) -> None:
    """Write a start flag, pause beyond the timeout budget, then write a sentinel."""
    witness = Path(paths["witness_path"])
    witness.with_name("started.flag").write_text("started", encoding="utf-8")
    threading.Event().wait(15.0)
    witness.with_name("late_sentinel.txt").write_text("late", encoding="utf-8")
