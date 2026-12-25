"""Emotion classification profiles, polynomial/linear heads, and ONNX export."""

from zkml_emotion.ml.classifier import (
    AggregatePredictions,
    EmotionClassifier,
    PotionEmotionClassifier,
    TransformerEmotionClassifier,
    aggregate_predictions,
    create_classifier,
)
from zkml_emotion.ml.head import (
    forward_head,
    load_head_spec_from_npz,
    save_head_spec_to_npz,
    softmax,
)
from zkml_emotion.ml.onnx_exporter import export_head_to_onnx, verify_head_onnx

__all__ = [
    "AggregatePredictions",
    "EmotionClassifier",
    "PotionEmotionClassifier",
    "TransformerEmotionClassifier",
    "aggregate_predictions",
    "create_classifier",
    "export_head_to_onnx",
    "forward_head",
    "load_head_spec_from_npz",
    "save_head_spec_to_npz",
    "softmax",
    "verify_head_onnx",
]
