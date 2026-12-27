"""Unit tests for classifier profiles, head SHA-256 verification, and ONNX export."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from tests.conftest import make_synthetic_head_spec
from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ModelLoadError
from zkml_emotion.domain.models import (
    EMOTION_LABELS,
    ClassificationHeadSpec,
    PostRecord,
    PrivacyMode,
)
from zkml_emotion.logging_config import redact_text
from zkml_emotion.ml import classifier as clf_mod
from zkml_emotion.ml.classifier import (
    _POTION_ALLOW_PATTERNS,
    DEFAULT_HEAD_MANIFEST,
    DEFAULT_HEAD_NPZ,
    PotionEmotionClassifier,
    TransformerEmotionClassifier,
    _twitter_to_canonical_projection,
    aggregate_predictions,
    create_classifier,
)
from zkml_emotion.ml.head import compute_head_fingerprint, forward_head, load_head_spec_from_npz
from zkml_emotion.ml.onnx_exporter import export_head_to_onnx, verify_head_onnx
from zkml_emotion.privacy.factory import create_privacy_backend


def test_head_tamper_fails_sha256_check(tmp_path: Path) -> None:
    """Reject head NPZ manifests whose SHA-256 digest does not match."""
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
    """Verify ONNX export matches NumPy forward pass for polynomial MLP and linear heads."""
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
    """Preserve per-post similarity scores and counts even when post texts collide."""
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
    """Load the bundled potion-8M head artifact, verify integrity, and export ONNX."""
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
    """Verify the Twitter RoBERTa projection matrix shape and expected polarity signs."""
    proj = _twitter_to_canonical_projection()
    assert proj.shape == (7, 11)
    assert proj[0, 0] == 1.0
    assert proj[4, 4] < 0.0


def test_linear_head_fingerprint_changes_with_profile_or_weights() -> None:
    """Change head fingerprint whenever profile name or weight tensor changes."""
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


class _FakeStaticModel:
    """Minimal Model2Vec static encoder stub returning constant 256-dim embeddings."""

    def encode(self, sentences: list[str], normalize: bool = True) -> np.ndarray:
        """Return deterministic 256-dim embeddings matching sentence batch size."""
        del normalize
        return np.full((len(sentences), 256), 0.05, dtype=np.float32)


def test_potion_classifier_with_mocked_encoder_and_factories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test Potion classifier pipeline, privacy backend factory, and log redaction."""
    monkeypatch.setattr(clf_mod, "snapshot_download", lambda **_: str(tmp_path))
    monkeypatch.setattr(
        clf_mod,
        "StaticModel",
        SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeStaticModel()),
    )

    cfg = Settings(env="testing", base_dir=tmp_path, runtime_dir=tmp_path / "rt")
    potion_clf = create_classifier(cfg)
    assert potion_clf.profile_name == "potion_8m"
    assert potion_clf.encode([]).shape == (0, 256)
    feats = potion_clf.extract_features(["great release!", "terrible bug"])
    assert feats.shape == (2, 256)
    agg = potion_clf.aggregate_from_logits(
        [PostRecord(text="great release!"), PostRecord(text="terrible bug")],
        forward_head(potion_clf.head_spec(), feats),
    )
    assert agg.overall_emotion in EMOTION_LABELS

    modes: tuple[PrivacyMode, ...] = ("plaintext", "mock_zk", "fhe", "zkp")
    for mode in modes:
        assert create_privacy_backend(cfg, mode_override=mode).mode == mode

    scrubbed = redact_text("https://user:superpass@example.org Authorization: Bearer tok123")
    assert "superpass" not in scrubbed
    assert "tok123" not in scrubbed


class _FakeBatchEncoding(dict[str, Any]):
    """Dictionary-backed fake HuggingFace BatchEncoding supporting ``.to(device)``."""

    def to(self, _device: object) -> _FakeBatchEncoding:
        """Return self unchanged for offline CPU test execution."""
        return self


class _FakeTensor:
    """Lightweight NumPy-backed tensor double supporting slice/detach/cpu/numpy."""

    def __init__(self, arr: np.ndarray) -> None:
        """Wrap array as float32 ndarray."""
        self.arr = np.asarray(arr, dtype=np.float32)

    def detach(self) -> _FakeTensor:
        """No-op detach returning self."""
        return self

    def cpu(self) -> _FakeTensor:
        """No-op cpu transfer returning self."""
        return self

    def numpy(self) -> np.ndarray:
        """Return underlying NumPy array."""
        return self.arr

    def __getitem__(self, item: Any) -> _FakeTensor:
        """Slice underlying NumPy array and wrap in a new _FakeTensor."""
        return _FakeTensor(self.arr[item])


class _FakeLinear:
    """Minimal linear layer double matching PyTorch ``weight`` and ``bias`` attributes."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray) -> None:
        """Store weight and bias tensors."""
        self.weight = _FakeTensor(weight)
        self.bias = _FakeTensor(bias)

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        """Compute affine projection ``x @ W^T + b``."""
        return _FakeTensor(x.arr @ self.weight.arr.T + self.bias.arr)


def _build_fake_transformer_weights(num_labels: int) -> dict[str, np.ndarray]:
    """Generate deterministic dense and output-projection weights for fake transformers."""
    hidden_dim = 768
    rng = np.random.default_rng(seed=99 + num_labels)
    return {
        "dense_w": rng.normal(0.0, 0.05, size=(hidden_dim, hidden_dim)).astype(np.float32),
        "dense_b": rng.normal(0.0, 0.02, size=(hidden_dim,)).astype(np.float32),
        "out_w": rng.normal(0.0, 0.05, size=(num_labels, hidden_dim)).astype(np.float32),
        "out_b": rng.normal(0.0, 0.05, size=(num_labels,)).astype(np.float32),
    }


def _install_fake_transformer_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_labels: int,
    valid_head: bool = True,
) -> dict[str, Any]:
    """Install deterministic fake torch/transformers modules and record load kwargs."""
    weights = _build_fake_transformer_weights(num_labels)
    records: dict[str, Any] = {"tokenizer_calls": [], "model_calls": [], **weights}

    def fake_roberta(input_ids: list[list[int]] | None = None, **_kw: object) -> SimpleNamespace:
        """Return deterministic CLS hidden states matching input batch size."""
        batch = len(input_ids or [])
        cls_vectors = np.stack(
            [np.linspace(0.1, 1.0, 768, dtype=np.float32) + idx for idx in range(batch)]
        )
        return SimpleNamespace(last_hidden_state=_FakeTensor(cls_vectors[:, None, :]))

    classifier_head = (
        SimpleNamespace(
            dense=_FakeLinear(weights["dense_w"], weights["dense_b"]),
            out_proj=_FakeLinear(weights["out_w"], weights["out_b"]),
        )
        if valid_head
        else SimpleNamespace()
    )
    fake_model = SimpleNamespace(
        to=lambda _dev: None,
        eval=lambda: None,
        roberta=fake_roberta,
        classifier=classifier_head,
    )

    def load_tokenizer(model_id: str, **kwargs: object) -> object:
        """Record tokenizer load arguments and return a fake tokenizer callable."""
        records["tokenizer_calls"].append((model_id, kwargs))
        return lambda texts, **_kw: _FakeBatchEncoding({"input_ids": [[1, 2, 3] for _ in texts]})

    def load_model(model_id: str, **kwargs: object) -> object:
        """Record model load arguments and return the fake RoBERTa model."""
        records["model_calls"].append((model_id, kwargs))
        return fake_model

    fake_torch = SimpleNamespace(
        device=lambda name: name,
        no_grad=contextlib.nullcontext,
        tanh=lambda tensor: _FakeTensor(np.tanh(tensor.arr)),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return records


def test_potion_classifier_passes_pinned_revision_and_safetensors_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin 40-char commit revision and safetensors-only allowlist when downloading Potion."""
    seen_downloads: list[dict[str, Any]] = []

    def fake_snapshot_download(**kwargs: Any) -> str:
        """Record snapshot_download kwargs and return temporary model dir."""
        seen_downloads.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(clf_mod, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        clf_mod,
        "StaticModel",
        SimpleNamespace(from_pretrained=lambda *_a, **_k: object()),
    )

    cfg = Settings(env="testing", base_dir=tmp_path, runtime_dir=tmp_path / "rt")
    clf = PotionEmotionClassifier(model_id=cfg.potion_model_id, revision=cfg.potion_revision)
    assert clf.profile_name == "potion_8m"
    assert len(seen_downloads) == 1
    call = seen_downloads[0]
    assert len(call["revision"]) == 40
    assert call["revision"] == cfg.potion_revision
    assert call["allow_patterns"] == _POTION_ALLOW_PATTERNS
    assert not any(pat.endswith((".bin", ".pkl", ".pt")) for pat in call["allow_patterns"])


def test_transformer_classifier_hartmann_and_trust_remote_code_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Hartmann RoBERTa loads with trust_remote_code=False and linear parity."""
    records = _install_fake_transformer_modules(monkeypatch, num_labels=7)
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        classifier_profile="distilroberta_hartmann",
    )
    clf = create_classifier(cfg)
    assert isinstance(clf, TransformerEmotionClassifier)
    assert clf.profile_name == "distilroberta_hartmann"

    assert records["tokenizer_calls"][0][1] == {
        "revision": cfg.hartmann_revision,
        "trust_remote_code": False,
    }
    assert records["model_calls"][0][1] == {
        "revision": cfg.hartmann_revision,
        "trust_remote_code": False,
    }
    assert len(cfg.hartmann_revision) == 40

    assert clf.encode([]).shape == (0, 768)
    assert clf.extract_features([]).shape == (0, 768)

    texts = ["happy release", "nervous audit"]
    embs = clf.encode(texts)
    assert embs.shape == (2, 768)
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-5)

    feats = clf.extract_features(texts)
    assert feats.shape == (2, 768)
    spec = clf.head_spec()
    assert spec.architecture == "linear"
    logits = forward_head(spec, feats)
    expected = feats @ records["out_w"].T + records["out_b"]
    assert np.allclose(logits, expected, atol=1e-5)
    agg = clf.aggregate_from_logits([PostRecord(text=t) for t in texts], logits)
    assert agg.overall_emotion in EMOTION_LABELS


def test_transformer_classifier_twitter_roberta_projection_and_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Twitter RoBERTa projects 11 logits into canonical 7 with matching fingerprint."""
    records = _install_fake_transformer_modules(monkeypatch, num_labels=11)
    cfg = Settings(
        env="testing",
        base_dir=tmp_path,
        runtime_dir=tmp_path / "rt",
        classifier_profile="twitter_roberta",
    )
    clf = create_classifier(cfg)
    assert isinstance(clf, TransformerEmotionClassifier)
    assert clf.profile_name == "twitter_roberta"
    assert records["tokenizer_calls"][0][1]["trust_remote_code"] is False
    assert records["model_calls"][0][1]["revision"] == cfg.twitter_revision
    assert len(cfg.twitter_revision) == 40

    spec = clf.head_spec()
    proj = _twitter_to_canonical_projection()
    expected_w = (proj @ records["out_w"]).astype(np.float32)
    expected_b = (proj @ records["out_b"]).astype(np.float32)
    expected_b[EMOTION_LABELS.index("neutral")] += 0.85

    assert spec.architecture == "linear"
    assert spec.output_dim == 7
    assert np.allclose(spec.w1, expected_w, atol=1e-6)
    assert np.allclose(spec.b1, expected_b, atol=1e-6)

    base = ClassificationHeadSpec(
        architecture="linear",
        input_dim=spec.input_dim,
        output_dim=7,
        labels=EMOTION_LABELS,
        w1=expected_w,
        b1=expected_b,
        manifest_sha256=f"{cfg.twitter_model_id}@{cfg.twitter_revision}",
        profile_name="twitter_roberta",
    )
    assert spec.manifest_sha256 == compute_head_fingerprint(base)


def test_transformer_classifier_rejects_invalid_profile_and_malformed_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unknown profiles, malformed classifier heads, and missing transformers extra."""
    with pytest.raises(ModelLoadError, match="Unsupported transformer profile"):
        TransformerEmotionClassifier(cast(Any, "invalid_profile"), "org/model", "a" * 40)

    _install_fake_transformer_modules(monkeypatch, num_labels=7, valid_head=False)
    with pytest.raises(ModelLoadError, match="Failed to load transformer model"):
        TransformerEmotionClassifier("distilroberta_hartmann", "org/model", "a" * 40)

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ModelLoadError, match="optional dependency extra"):
        TransformerEmotionClassifier("distilroberta_hartmann", "org/model", "a" * 40)
