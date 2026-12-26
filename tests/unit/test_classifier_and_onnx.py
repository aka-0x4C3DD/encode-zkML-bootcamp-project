from pathlib import Path

import numpy as np
import pytest
from tests.conftest import make_synthetic_head_spec

from zkml_emotion.domain.exceptions import ModelLoadError
from zkml_emotion.domain.models import EMOTION_LABELS, ClassificationHeadSpec, PostRecord
from zkml_emotion.ml.classifier import (
    DEFAULT_HEAD_MANIFEST,
    DEFAULT_HEAD_NPZ,
    _twitter_to_canonical_projection,
    aggregate_predictions,
)
from zkml_emotion.ml.head import forward_head, load_head_spec_from_npz
from zkml_emotion.ml.onnx_exporter import export_head_to_onnx, verify_head_onnx


def test_head_tamper_fails_sha256_check(tmp_path: Path) -> None:
    make_synthetic_head_spec(tmp_path)
    npz_path = tmp_path / "head.npz"
    manifest_path = tmp_path / "head.json"
    loaded = load_head_spec_from_npz(npz_path, manifest_path)
    assert loaded.architecture == "poly_mlp_2layer"

    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace(loaded.manifest_sha256, "0" * 64),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="SHA-256 mismatch"):
        load_head_spec_from_npz(npz_path, manifest_path)


def test_onnx_export_parity_for_poly_mlp_and_linear(tmp_path: Path) -> None:
    poly_spec = make_synthetic_head_spec(tmp_path)
    exported_poly = export_head_to_onnx(poly_spec, tmp_path / "poly.onnx")
    assert exported_poly.max_abs_diff < 1e-4
    assert verify_head_onnx(poly_spec, exported_poly.onnx_path) < 1e-4

    rng = np.random.default_rng(seed=99)
    lin_spec = ClassificationHeadSpec(
        architecture="linear",
        input_dim=768,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=rng.normal(0.0, 0.05, size=(7, 768)).astype(np.float32),
        b1=rng.normal(0.0, 0.01, size=(7,)).astype(np.float32),
        profile_name="distilroberta_hartmann",
    )
    exported_lin = export_head_to_onnx(lin_spec, tmp_path / "lin.onnx")
    assert exported_lin.max_abs_diff < 1e-4


def test_aggregate_predictions_handles_duplicate_posts_by_index() -> None:
    posts = [
        PostRecord(text="Duplicate post", similarity_score=0.9),
        PostRecord(text="Duplicate post", similarity_score=0.4),
        PostRecord(text="Happy celebration!", similarity_score=0.8),
    ]
    logits = np.array(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    agg = aggregate_predictions(posts, logits)
    assert agg.overall_emotion == "anger"
    assert agg.emotion_counts["anger"] == 2
    assert agg.emotion_counts["joy"] == 1
    assert [b.post_index for b in agg.emotions_data] == [0, 1, 2]
    assert agg.emotions_data[0].similarity_score == 0.9
    assert agg.emotions_data[1].similarity_score == 0.4


def test_bundled_distilled_potion_head_integrity_and_onnx(tmp_path: Path) -> None:
    spec = load_head_spec_from_npz(DEFAULT_HEAD_NPZ, DEFAULT_HEAD_MANIFEST)
    assert spec.architecture == "poly_mlp_2layer"
    assert spec.input_dim == 256
    assert spec.output_dim == 7
    sample = np.full((1, 256), 0.05, dtype=np.float32)
    logits = forward_head(spec, sample)
    assert logits.shape == (1, 7)
    exported = export_head_to_onnx(spec, tmp_path / "bundled.onnx")
    assert exported.max_abs_diff < 1e-4


def test_twitter_projection_matrix_maps_11_labels_to_canonical_7() -> None:
    proj = _twitter_to_canonical_projection()
    assert proj.shape == (7, 11)
    assert proj[0, 0] == 1.0
    assert proj[4, 4] < 0.0


def test_linear_head_fingerprint_changes_with_profile_or_weights() -> None:
    from zkml_emotion.ml.head import compute_head_fingerprint

    base = ClassificationHeadSpec(
        architecture="linear",
        input_dim=8,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=np.zeros((7, 8), dtype=np.float32),
        b1=np.zeros((7,), dtype=np.float32),
        profile_name="distilroberta_hartmann",
    )
    other_profile = ClassificationHeadSpec(
        architecture="linear",
        input_dim=8,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=np.zeros((7, 8), dtype=np.float32),
        b1=np.zeros((7,), dtype=np.float32),
        profile_name="twitter_roberta",
    )
    modified_w = np.zeros((7, 8), dtype=np.float32)
    modified_w[0, 0] = 1.0
    other_weights = ClassificationHeadSpec(
        architecture="linear",
        input_dim=8,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=modified_w,
        b1=np.zeros((7,), dtype=np.float32),
        profile_name="distilroberta_hartmann",
    )
    assert compute_head_fingerprint(base) != compute_head_fingerprint(other_profile)
    assert compute_head_fingerprint(base) != compute_head_fingerprint(other_weights)


def test_potion_classifier_with_mocked_encoder_and_factories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from zkml_emotion.config import Settings
    from zkml_emotion.logging_config import redact_text
    from zkml_emotion.ml import classifier as clf_mod
    from zkml_emotion.privacy.factory import create_privacy_backend

    class _FakeStatic:
        def encode(self, sentences, normalize=True):
            return np.full((len(sentences), 256), 0.05, dtype=np.float32)

    monkeypatch.setattr(clf_mod, "snapshot_download", lambda **_: str(tmp_path))
    monkeypatch.setattr(
        clf_mod,
        "StaticModel",
        SimpleNamespace(from_pretrained=lambda *a, **k: _FakeStatic()),
    )

    cfg = Settings(env="testing", base_dir=tmp_path, runtime_dir=tmp_path / "rt")
    potion_clf = clf_mod.create_classifier(cfg)
    assert potion_clf.profile_name == "potion_8m"
    assert potion_clf.encode([]).shape == (0, 256)
    feats = potion_clf.extract_features(["great release!", "terrible bug"])
    assert feats.shape == (2, 256)
    logits = forward_head(potion_clf.head_spec(), feats)
    agg = potion_clf.aggregate_from_logits(
        [PostRecord(text="great release!"), PostRecord(text="terrible bug")],
        logits,
    )
    assert agg.overall_emotion in EMOTION_LABELS

    for mode in ("plaintext", "mock_zk", "fhe", "zkp"):
        backend = create_privacy_backend(cfg, mode_override=mode)  # type: ignore[arg-type]
        assert backend.mode == mode

    scrubbed = redact_text("https://user:superpass@example.org Authorization: Bearer tok123")
    assert "superpass" not in scrubbed
    assert "tok123" not in scrubbed
