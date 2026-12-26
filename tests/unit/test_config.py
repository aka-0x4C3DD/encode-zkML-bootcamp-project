import os
import stat
from pathlib import Path

import pytest

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ConfigurationError
from zkml_emotion.io_safe import (
    resolve_contained_dir,
    resolve_contained_path,
    write_bytes_artifact,
    write_text_artifact,
)


def test_production_requires_strong_secret_key(tmp_path: Path) -> None:
    cfg = Settings(env="production", base_dir=tmp_path, secret_key="short")
    with pytest.raises(ConfigurationError):
        cfg.validate_security()


def test_production_forbids_flask_debug(tmp_path: Path) -> None:
    cfg = Settings(
        env="production",
        base_dir=tmp_path,
        secret_key="a" * 40,
        flask_debug=True,
    )
    with pytest.raises(ConfigurationError):
        cfg.validate_security()


def test_runtime_paths_resolve_under_configured_runtime_dir(tmp_path: Path) -> None:
    cfg = Settings(env="testing", base_dir=tmp_path, runtime_dir=tmp_path / "rt")
    assert cfg.resolve_models_dir() == (tmp_path / "rt" / "models").resolve()
    assert cfg.resolve_fhe_dir() == (tmp_path / "rt" / "fhe").resolve()
    assert cfg.resolve_ezkl_dir() == (tmp_path / "rt" / "ezkl").resolve()
    assert cfg.resolve_results_dir() == (tmp_path / "rt" / "results").resolve()
    assert len(cfg.validate_security()) == 64


def test_io_safe_containment_and_private_mode_enforcement(tmp_path: Path) -> None:
    for bad_name in ("", ".", "..", "../escape.bin", "sub/file.bin", "sub\\file.bin"):
        with pytest.raises(ValueError):
            resolve_contained_path(tmp_path, bad_name)

    sub = resolve_contained_dir(tmp_path, "sample_0")
    assert sub == (tmp_path / "sample_0").resolve() and sub.is_dir()

    txt_path = write_text_artifact(tmp_path, "note.txt", "ok")
    assert txt_path.read_text(encoding="utf-8") == "ok"

    secret_path = tmp_path / "secret.bin"
    secret_path.write_bytes(b"stale")
    secret_path.chmod(0o644)
    written = write_bytes_artifact(tmp_path, "secret.bin", b"new-secret", mode=0o600)
    assert written.read_bytes() == b"new-secret"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600


def test_io_safe_private_mode_fallback_without_fchmod(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(os, "fchmod", raising=False)
    target = write_bytes_artifact(tmp_path, "win_secret.bin", b"win-data", mode=0o600)
    assert target.read_bytes() == b"win-data"
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
