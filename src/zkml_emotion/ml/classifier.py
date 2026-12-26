"""Emotion classifiers: Model2Vec potion-base-8M default and optional Transformers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from huggingface_hub import snapshot_download
from model2vec import StaticModel

from zkml_emotion.config import Settings
from zkml_emotion.domain.exceptions import ModelLoadError
from zkml_emotion.domain.models import (
    EMOTION_COLORS,
    EMOTION_LABELS,
    ClassificationHeadSpec,
    ClassifierProfile,
    PostEmotionBreakdown,
    PostRecord,
)
from zkml_emotion.ml.head import (
    compute_head_fingerprint,
    load_head_spec_from_npz,
    softmax,
)

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_HEAD_NPZ = _ASSETS_DIR / "potion_emotion_head_v1.npz"
DEFAULT_HEAD_MANIFEST = _ASSETS_DIR / "potion_emotion_head_v1.json"

_POTION_ALLOW_PATTERNS: list[str] = [
    "config.json",
    "model.safetensors",
    "modules.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]


@dataclass(frozen=True, slots=True)
class AggregatePredictions:
    """Aggregated per-post and corpus-wide emotion predictions."""

    overall_emotion: str
    emotion_counts: dict[str, int]
    emotion_scores: dict[str, float]
    colors: list[str]
    emotions_data: list[PostEmotionBreakdown]


class EmotionClassifier(Protocol):
    """Protocol implemented by all pluggable emotion classifier profiles."""

    @property
    def profile_name(self) -> ClassifierProfile:
        """Return active classifier profile identifier."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized embedding vectors for semantic reranking."""

    def extract_features(self, texts: Sequence[str]) -> np.ndarray:
        """Extract fixed-width float32 feature vectors expected by head_spec()."""

    def head_spec(self) -> ClassificationHeadSpec:
        """Return the active linear or polynomial classification head specification."""

    def aggregate_from_logits(
        self,
        posts: Sequence[PostRecord],
        logits: np.ndarray,
    ) -> AggregatePredictions:
        """Convert (N, 7) logits into canonical emotion counts, scores, and breakdowns."""


def _build_post_breakdown(
    idx: int,
    post: PostRecord,
    row: np.ndarray,
    labels: tuple[str, ...],
) -> tuple[str, dict[str, float], PostEmotionBreakdown]:
    """Convert one logit probability row into canonical scores and breakdown."""
    row_scores = {label: float(row[col]) for col, label in enumerate(labels)}
    canonical_scores = {label: row_scores.get(label, 0.0) for label in EMOTION_LABELS}
    dominant = max(EMOTION_LABELS, key=lambda name: canonical_scores[name])
    breakdown = PostEmotionBreakdown(
        post_index=idx,
        dominant_emotion=dominant,
        dominant_score=round(canonical_scores[dominant], 6),
        emotions={k: round(v, 6) for k, v in canonical_scores.items()},
        similarity_score=post.similarity_score,
    )
    return dominant, canonical_scores, breakdown


def _empty_aggregate_predictions() -> AggregatePredictions:
    """Return an empty AggregatePredictions payload when zero posts are provided."""
    empty_counts = dict.fromkeys(EMOTION_LABELS, 0)
    return AggregatePredictions(
        overall_emotion="neutral",
        emotion_counts=empty_counts,
        emotion_scores=dict.fromkeys(EMOTION_LABELS, 0.0),
        colors=[EMOTION_COLORS[label] for label in empty_counts],
        emotions_data=[],
    )


def _accumulate_post_breakdowns(
    posts: Sequence[PostRecord],
    probs: np.ndarray,
    labels: tuple[str, ...],
) -> tuple[dict[str, int], dict[str, float], list[PostEmotionBreakdown]]:
    """Aggregate per-post breakdowns, dominant counts, and summed probabilities."""
    counts = dict.fromkeys(EMOTION_LABELS, 0)
    totals = dict.fromkeys(EMOTION_LABELS, 0.0)
    breakdowns: list[PostEmotionBreakdown] = []
    for idx, (post, row) in enumerate(zip(posts, probs, strict=True)):
        dominant, canonical_scores, breakdown = _build_post_breakdown(idx, post, row, labels)
        counts[dominant] += 1
        for label in EMOTION_LABELS:
            totals[label] += canonical_scores[label]
        breakdowns.append(breakdown)
    return counts, totals, breakdowns


def aggregate_predictions(
    posts: Sequence[PostRecord],
    logits: np.ndarray,
    labels: tuple[str, ...] = EMOTION_LABELS,
) -> AggregatePredictions:
    """Aggregate (N, 7) logits into deterministic emotion distributions without index bugs."""
    if len(posts) == 0:
        return _empty_aggregate_predictions()

    probs = softmax(np.asarray(logits, dtype=np.float32))
    if probs.shape != (len(posts), len(labels)):
        raise ModelLoadError(
            f"Logits shape {probs.shape} does not match ({len(posts)}, {len(labels)})."
        )

    counts, totals, breakdowns = _accumulate_post_breakdowns(posts, probs, labels)
    post_total = float(len(posts))
    mean_scores = {}
    for label in EMOTION_LABELS:
        mean_scores[label] = round(totals[label] / post_total, 6)
    overall = max(EMOTION_LABELS, key=lambda label: (counts[label], mean_scores[label]))
    return AggregatePredictions(
        overall_emotion=overall,
        emotion_counts=counts,
        emotion_scores=mean_scores,
        colors=[EMOTION_COLORS[label] for label in counts],
        emotions_data=breakdowns,
    )


class PotionEmotionClassifier:
    """Default lightweight classifier using minishlab/potion-base-8M + distilled poly MLP."""

    profile_name: ClassifierProfile = "potion_8m"

    def __init__(
        self,
        model_id: str = "minishlab/potion-base-8M",
        revision: str = "bf8b056651a2c21b8d2565580b8569da283cab23",
        head_npz_path: Path | None = None,
        head_manifest_path: Path | None = None,
        local_model_dir: Path | None = None,
    ) -> None:
        """Load pinned potion-base-8M encoder and SHA-256 verified polynomial MLP head."""
        npz_path = head_npz_path or DEFAULT_HEAD_NPZ
        manifest_path = head_manifest_path or DEFAULT_HEAD_MANIFEST
        self._head_spec = load_head_spec_from_npz(npz_path, manifest_path)

        try:
            resolved_dir = (
                str(local_model_dir)
                if local_model_dir is not None
                else snapshot_download(
                    repo_id=model_id,
                    revision=revision,
                    allow_patterns=_POTION_ALLOW_PATTERNS,
                )
            )
            self._encoder = StaticModel.from_pretrained(
                resolved_dir,
                normalize=True,
                force_download=False,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load Model2Vec encoder {model_id}@{revision}."
            ) from exc

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized 256-dim float32 embeddings."""
        if not texts:
            return np.empty((0, self._head_spec.input_dim), dtype=np.float32)
        vectors = self._encoder.encode(list(texts), normalize=True)
        return np.asarray(vectors, dtype=np.float32)

    def extract_features(self, texts: Sequence[str]) -> np.ndarray:
        """Return 256-dim normalized embeddings consumed by the polynomial MLP head."""
        return self.encode(texts)

    def head_spec(self) -> ClassificationHeadSpec:
        """Return the SHA-256 verified 2-layer polynomial MLP head spec."""
        return self._head_spec

    def aggregate_from_logits(
        self,
        posts: Sequence[PostRecord],
        logits: np.ndarray,
    ) -> AggregatePredictions:
        """Aggregate 7-class logits into canonical emotion distributions."""
        return aggregate_predictions(posts, logits, labels=self._head_spec.labels)


class TransformerEmotionClassifier:
    """Optional Transformer classifier supporting Hartmann and Cardiff Twitter RoBERTa."""

    def __init__(
        self,
        profile_name: ClassifierProfile,
        model_id: str,
        revision: str,
    ) -> None:
        """Load pinned HuggingFace RoBERTa model and construct exact linear head_spec."""
        if profile_name not in ("distilroberta_hartmann", "twitter_roberta"):
            raise ModelLoadError(f"Unsupported transformer profile: {profile_name}")
        self.profile_name: ClassifierProfile = profile_name

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ModelLoadError(
                "Transformer profiles require the [transformers] optional dependency extra."
            ) from exc

        try:
            self._model_id = model_id
            self._revision = revision
            self._torch = torch
            self._device = torch.device("cpu")
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=False,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=False,
            )
            self._model.to(self._device)
            self._model.eval()
            self._head_spec = self._build_linear_head_spec()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load transformer model {model_id}@{revision}."
            ) from exc

    def _build_linear_head_spec(self) -> ClassificationHeadSpec:
        """Extract exact out_proj matrix (and project 11->7 for twitter_roberta)."""
        classifier = getattr(self._model, "classifier", None)
        out_proj = getattr(classifier, "out_proj", None)
        if out_proj is None or not hasattr(classifier, "dense"):
            raise ModelLoadError("Expected RobertaClassificationHead with dense and out_proj.")

        raw_w = out_proj.weight.detach().cpu().numpy().astype(np.float32)
        raw_b = out_proj.bias.detach().cpu().numpy().astype(np.float32)

        if self.profile_name == "distilroberta_hartmann":
            w1, b1 = raw_w, raw_b
        else:
            proj = _twitter_to_canonical_projection()
            w1 = (proj @ raw_w).astype(np.float32)
            b1 = (proj @ raw_b).astype(np.float32)
            b1[EMOTION_LABELS.index("neutral")] += 0.85

        base_spec = ClassificationHeadSpec(
            architecture="linear",
            input_dim=int(w1.shape[1]),
            output_dim=len(EMOTION_LABELS),
            labels=EMOTION_LABELS,
            w1=w1,
            b1=b1,
            manifest_sha256=f"{getattr(self, '_model_id', '')}@{getattr(self, '_revision', '')}",
            profile_name=self.profile_name,
        )
        return ClassificationHeadSpec(
            architecture=base_spec.architecture,
            input_dim=base_spec.input_dim,
            output_dim=base_spec.output_dim,
            labels=base_spec.labels,
            w1=base_spec.w1,
            b1=base_spec.b1,
            manifest_sha256=compute_head_fingerprint(base_spec),
            profile_name=base_spec.profile_name,
        )

    def _forward_roberta_cls(self, texts: Sequence[str]) -> Any:
        """Tokenize texts and return frozen [CLS] hidden states inside no_grad."""
        tokens = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self._device)
        with self._torch.no_grad():
            outputs = self._model.roberta(**tokens)
            return outputs.last_hidden_state[:, 0, :]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into normalized 768-dim CLS embeddings for semantic reranking."""
        if not texts:
            return np.empty((0, self._head_spec.input_dim), dtype=np.float32)
        cls = self._forward_roberta_cls(texts).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        return cls / np.where(norms > 1e-12, norms, 1.0)

    def extract_features(self, texts: Sequence[str]) -> np.ndarray:
        """Extract 768-dim post-dense/tanh hidden states matching out_proj input."""
        if not texts:
            return np.empty((0, self._head_spec.input_dim), dtype=np.float32)
        with self._torch.no_grad():
            cls = self._forward_roberta_cls(texts)
            projected = self._torch.tanh(self._model.classifier.dense(cls))
        return projected.cpu().numpy().astype(np.float32)

    def head_spec(self) -> ClassificationHeadSpec:
        """Return the extracted linear classification head spec."""
        return self._head_spec

    def aggregate_from_logits(
        self,
        posts: Sequence[PostRecord],
        logits: np.ndarray,
    ) -> AggregatePredictions:
        """Aggregate 7-class logits into canonical emotion distributions."""
        return aggregate_predictions(posts, logits, labels=self._head_spec.labels)


def _twitter_to_canonical_projection() -> np.ndarray:
    """Build deterministic (7, 11) linear map from Cardiff Twitter emotions to canonical 7."""
    # Source order: 0:anger, 1:anticipation, 2:disgust, 3:fear, 4:joy, 5:love,
    # 6:optimism, 7:pessimism, 8:sadness, 9:surprise, 10:trust
    proj = np.zeros((7, 11), dtype=np.float32)
    proj[0, 0] = 1.0  # anger
    proj[1, 2] = 1.0  # disgust
    proj[2, 3] = 1.0  # fear
    proj[3, [4, 5, 6]] = [0.75, 0.15, 0.10]  # joy
    # neutral suppresses when strong emotional signals fire
    proj[4, [0, 2, 3, 4, 8, 9]] = -0.25
    proj[5, [8, 7]] = [0.85, 0.15]  # sadness
    proj[6, [9, 1]] = [0.85, 0.15]  # surprise
    return proj


def create_classifier(settings: Settings) -> EmotionClassifier:
    """Instantiate the configured EmotionClassifier profile from Settings."""
    if settings.classifier_profile == "potion_8m":
        return PotionEmotionClassifier(
            model_id=settings.potion_model_id,
            revision=settings.potion_revision,
        )
    if settings.classifier_profile == "distilroberta_hartmann":
        return TransformerEmotionClassifier(
            profile_name="distilroberta_hartmann",
            model_id=settings.hartmann_model_id,
            revision=settings.hartmann_revision,
        )
    return TransformerEmotionClassifier(
        profile_name="twitter_roberta",
        model_id=settings.twitter_model_id,
        revision=settings.twitter_revision,
    )
