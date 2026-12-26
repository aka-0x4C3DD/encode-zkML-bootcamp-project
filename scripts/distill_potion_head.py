"""Distill a 2-layer CKKS/EZKL-friendly polynomial MLP head for minishlab/potion-base-8M."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from model2vec import StaticModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from zkml_emotion.config import Settings
from zkml_emotion.domain.models import EMOTION_LABELS, ClassificationHeadSpec
from zkml_emotion.ml.head import save_head_spec_to_npz

_EKMAN_MAP: dict[str, tuple[str, ...]] = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "joy": ("joy", "amusement", "excitement", "gratitude", "love", "optimism", "pride"),
    "neutral": ("neutral",),
    "sadness": ("sadness", "disappointment", "grief", "remorse"),
    "surprise": ("surprise", "realization"),
}

_CURATED_SOCIAL_EXAMPLES: dict[str, list[str]] = {
    "anger": [
        "This update completely broke production and nobody is answering!",
        "I am furious about how slow and buggy this release turned out.",
        "Stop shipping broken code without basic security checks!",
    ],
    "disgust": [
        "Ugh, this toxic spam feed makes me sick to read.",
        "Watching scams exploit users on social media is disgusting.",
        "That deceptive dark-pattern UI is genuinely repulsive.",
    ],
    "fear": [
        "I'm terrified that leaking secret keys could drain user wallets.",
        "Worried this unpatched vulnerability puts everyone's data at risk.",
        "Scared of what happens if privacy guarantees are silently bypassed.",
    ],
    "joy": [
        "So excited that our zero-knowledge proof verified in under a second!",
        "Thrilled to ship clean, modular, privacy-preserving AI today!",
        "What a wonderful community demo—everything works seamlessly!",
    ],
    "neutral": [
        "Bluesky search indexes public posts using full-text BM25 matching.",
        "The model maps 256-dimensional embeddings to seven emotion logits.",
        "TenSEAL CKKS evaluates polynomials over encrypted floating-point vectors.",
    ],
    "sadness": [
        "Disappointed that the old demo discarded the encrypted predictions.",
        "It makes me sad when promising open-source projects stall unmaintained.",
        "Feeling down after losing hours debugging a broken dependency pin.",
    ],
    "surprise": [
        "Whoa, potion-base-8M runs over 100x faster on CPU than RoBERTa!",
        "I can't believe a 17K-parameter polynomial MLP matched the transformer!",
        "Unexpectedly clean FHE numerical precision on the first test run!",
    ],
}


class PolyMLPStudent(nn.Module):
    """Two-layer polynomial MLP student matching ClassificationHeadSpec."""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 64, output_dim: int = 7) -> None:
        """Initialize linear layers and CKKS-friendly quadratic activation."""
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward_with_preact(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return output logits and first-layer pre-activations for stability regularization."""
        z1 = self.fc1(x)
        h1 = 0.125 * (z1 * z1) + 0.5 * z1
        logits = self.fc2(h1)
        return logits, z1


def _extract_valid_corpus_text(row: dict[str, Any]) -> str | None:
    """Return normalized GoEmotions text if clear and within length bounds, else None."""
    if row.get("example_very_unclear", "False") == "True":
        return None
    text = " ".join((row.get("text") or "").split())
    if 12 <= len(text) <= 280:
        return text
    return None


def _collect_corpus_buckets(csv_path: str, samples_per_class: int) -> dict[str, list[str]]:
    """Read deduplicated GoEmotions sentences into per-emotion buckets."""
    buckets: dict[str, list[str]] = defaultdict(list)
    seen_texts: set[str] = set()
    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = _extract_valid_corpus_text(row)
            if text is None or text in seen_texts:
                continue
            label = _pick_canonical_label(row)
            if label is not None and len(buckets[label]) < samples_per_class * 3:
                seen_texts.add(text)
                buckets[label].append(text)
    return buckets


def _sample_balanced_examples(
    buckets: dict[str, list[str]],
    samples_per_class: int,
    rng: np.random.Generator,
) -> tuple[list[str], list[int]]:
    """Combine curated examples with balanced random samples and shuffle the dataset."""
    texts: list[str] = []
    labels: list[int] = []
    for idx, emotion in enumerate(EMOTION_LABELS):
        pool = list(buckets[emotion])
        shuffled_pool = [pool[int(i)] for i in rng.permutation(len(pool))]
        curated = _CURATED_SOCIAL_EXAMPLES[emotion]
        selected = curated + shuffled_pool[: max(0, samples_per_class - len(curated))]
        texts.extend(selected)
        labels.extend([idx] * len(selected))

    order = rng.permutation(len(texts))
    return [texts[int(i)] for i in order], [labels[int(i)] for i in order]


def load_balanced_corpus(samples_per_class: int, seed: int) -> tuple[list[str], list[int]]:
    """Load balanced 7-emotion examples from GoEmotions plus curated social samples."""
    csv_path = hf_hub_download(
        repo_id="mrm8488/goemotions",
        filename="goemotions.csv",
        repo_type="dataset",
        revision="bd3ed9a7817b7a9f0742593ac893ab7b2dc2b996",
    )
    rng = np.random.default_rng(seed)
    buckets = _collect_corpus_buckets(csv_path, samples_per_class)
    return _sample_balanced_examples(buckets, samples_per_class, rng)


def _pick_canonical_label(row: dict[str, Any]) -> str | None:
    """Assign a single canonical emotion label prioritizing exact column matches."""
    for canonical in EMOTION_LABELS:
        if row.get(canonical) == "1":
            return canonical
    for canonical, candidates in _EKMAN_MAP.items():
        if any(row.get(col) == "1" for col in candidates):
            return canonical
    return None


def compute_teacher_logits(
    texts: list[str],
    settings: Settings,
    batch_size: int = 64,
) -> np.ndarray:
    """Generate teacher soft logits using pinned j-hartmann DistilRoBERTa."""
    tokenizer = AutoTokenizer.from_pretrained(
        settings.hartmann_model_id,
        revision=settings.hartmann_revision,
        trust_remote_code=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.hartmann_model_id,
        revision=settings.hartmann_revision,
        trust_remote_code=False,
    )
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            out = model(**enc).logits.cpu().numpy().astype(np.float32)
            chunks.append(out)
    return np.vstack(chunks)


def encode_potion_embeddings(texts: list[str], settings: Settings) -> np.ndarray:
    """Encode training corpus using pinned minishlab/potion-base-8M."""
    local_dir = snapshot_download(
        repo_id=settings.potion_model_id,
        revision=settings.potion_revision,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "modules.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    )
    encoder = StaticModel.from_pretrained(local_dir, normalize=True, force_download=False)
    return np.asarray(encoder.encode(texts, normalize=True), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _DistillationSplit:
    """Train/validation split tensors and arrays for polynomial head distillation."""

    x_train: torch.Tensor
    t_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    t_val: np.ndarray
    y_val: np.ndarray


def _split_distillation_data(
    embeddings: np.ndarray,
    teacher_logits: np.ndarray,
    hard_labels: np.ndarray,
    seed: int,
) -> _DistillationSplit:
    """Deterministically split distillation tensors into 85% train and 15% validation."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(embeddings))
    rng.shuffle(indices)
    split = int(0.85 * len(indices))
    train_idx, val_idx = indices[:split], indices[split:]
    return _DistillationSplit(
        x_train=torch.from_numpy(embeddings[train_idx]),
        t_train=torch.from_numpy(teacher_logits[train_idx]),
        y_train=torch.from_numpy(hard_labels[train_idx]).long(),
        x_val=torch.from_numpy(embeddings[val_idx]),
        t_val=teacher_logits[val_idx],
        y_val=hard_labels[val_idx],
    )


def train_student_head(
    embeddings: np.ndarray,
    teacher_logits: np.ndarray,
    hard_labels: np.ndarray,
    seed: int,
    epochs: int = 450,
    hidden_dim: int = 64,
) -> tuple[PolyMLPStudent, float, float]:
    """Train polynomial MLP student with KL distillation + CE + pre-activation bound."""
    torch.manual_seed(seed)
    split = _split_distillation_data(embeddings, teacher_logits, hard_labels, seed)
    student = PolyMLPStudent(
        input_dim=int(embeddings.shape[1]),
        hidden_dim=hidden_dim,
        output_dim=len(EMOTION_LABELS),
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=4e-3, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    temperature = 2.0

    for _ in range(epochs):
        student.train()
        optimizer.zero_grad()
        logits, z1 = student.forward_with_preact(split.x_train)
        kd_loss = F.kl_div(
            F.log_softmax(logits / temperature, dim=1),
            F.softmax(split.t_train / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature**2)
        ce_loss = F.cross_entropy(logits, split.y_train)
        bound_loss = torch.mean(torch.relu(torch.abs(z1) - 3.0) ** 2)
        (0.7 * kd_loss + 0.3 * ce_loss + 0.05 * bound_loss).backward()
        optimizer.step()
        scheduler.step()

    student.eval()
    with torch.no_grad():
        val_logits, _ = student.forward_with_preact(split.x_val)
        preds = torch.argmax(val_logits, dim=1).numpy()
    val_acc = float(np.mean(preds == split.y_val))
    teacher_agree = float(np.mean(preds == np.argmax(split.t_val, axis=1)))
    return student, val_acc, teacher_agree


def _parse_distill_args() -> argparse.Namespace:
    """Parse CLI arguments for the teacher distillation script."""
    parser = argparse.ArgumentParser(description="Distill polynomial MLP head for potion-base-8M.")
    parser.add_argument("--samples-per-class", type=int, default=350)
    parser.add_argument("--epochs", type=int, default=450)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _build_distilled_head_spec(student: PolyMLPStudent) -> ClassificationHeadSpec:
    """Convert trained PolyMLPStudent PyTorch weights into ClassificationHeadSpec."""
    return ClassificationHeadSpec(
        architecture="poly_mlp_2layer",
        input_dim=256,
        output_dim=len(EMOTION_LABELS),
        labels=EMOTION_LABELS,
        w1=student.fc1.weight.detach().cpu().numpy().astype(np.float32),
        b1=student.fc1.bias.detach().cpu().numpy().astype(np.float32),
        w2=student.fc2.weight.detach().cpu().numpy().astype(np.float32),
        b2=student.fc2.bias.detach().cpu().numpy().astype(np.float32),
        poly_coeffs=(0.125, 0.5, 0.0),
        profile_name="potion_8m",
    )


def main() -> None:
    """Run teacher distillation and persist SHA-256 verified potion-base-8M head assets."""
    args = _parse_distill_args()
    settings = Settings()
    print(f"Loading GoEmotions corpus (target {args.samples_per_class}/class)...")
    texts, labels = load_balanced_corpus(args.samples_per_class, args.seed)
    print(f"Loaded {len(texts)} deduplicated examples across {len(EMOTION_LABELS)} classes.")

    print("Encoding embeddings with minishlab/potion-base-8M...")
    embeddings = encode_potion_embeddings(texts, settings)
    print("Computing teacher logits with j-hartmann/emotion-english-distilroberta-base...")
    teacher_logits = compute_teacher_logits(texts, settings)

    print("Training 2-layer polynomial MLP student head (256 -> 64 -> poly -> 7)...")
    student, val_acc, teacher_agree = train_student_head(
        embeddings=embeddings,
        teacher_logits=teacher_logits,
        hard_labels=np.asarray(labels, dtype=np.int64),
        seed=args.seed,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
    )
    assets_dir = Path(__file__).resolve().parents[1] / "src" / "zkml_emotion" / "ml" / "assets"
    npz_path = assets_dir / "potion_emotion_head_v1.npz"
    digest = save_head_spec_to_npz(
        _build_distilled_head_spec(student),
        npz_path,
        assets_dir / "potion_emotion_head_v1.json",
        extra_metadata={
            "encoder_model": settings.potion_model_id,
            "encoder_revision": settings.potion_revision,
            "teacher_model": settings.hartmann_model_id,
            "teacher_revision": settings.hartmann_revision,
            "corpus_size": len(texts),
            "val_accuracy": round(val_acc, 4),
            "teacher_agreement": round(teacher_agree, 4),
        },
    )
    print(
        f"Saved distilled head to {npz_path} (sha256={digest[:12]}...) "
        f"val_acc={val_acc:.3f} teacher_agree={teacher_agree:.3f}"
    )


if __name__ == "__main__":
    main()
