import time
from pathlib import Path


def slow_spawn_prove_worker(paths: dict[str, str]) -> None:
    witness = Path(paths["witness_path"])
    witness.with_name("started.flag").write_text("started", encoding="utf-8")
    time.sleep(15.0)
    witness.with_name("late_sentinel.txt").write_text("late", encoding="utf-8")
