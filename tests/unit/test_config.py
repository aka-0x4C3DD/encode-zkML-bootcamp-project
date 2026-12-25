from pathlib import Path

import pytest

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ConfigurationError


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
