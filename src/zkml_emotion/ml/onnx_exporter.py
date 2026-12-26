"""Deterministic fixed-shape ONNX export and ORT parity verification for heads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from zkml_emotion.domain.exceptions import ModelLoadError
from zkml_emotion.domain.models import ClassificationHeadSpec
from zkml_emotion.io_safe import resolve_contained_path, write_bytes_artifact, write_json_artifact
from zkml_emotion.ml.head import compute_file_sha256, forward_head


@dataclass(frozen=True, slots=True)
class ExportedHeadOnnx:
    """Metadata for an exported fixed-shape classification head ONNX graph."""

    onnx_path: Path
    manifest_path: Path
    onnx_sha256: str
    input_name: str
    output_name: str
    input_shape: tuple[int, int]
    output_shape: tuple[int, int]
    max_abs_diff: float


def _append_poly_mlp_layer(
    spec: ClassificationHeadSpec,
    output_name: str,
    initializers: list[onnx.TensorProto],
    nodes: list[onnx.NodeProto],
) -> None:
    """Append polynomial activation and second linear layer to ONNX graph components."""
    if spec.w2 is None or spec.b2 is None:
        raise ModelLoadError("poly_mlp_2layer head requires w2 and b2 for ONNX export.")
    c2, c1, c0 = spec.poly_coeffs
    initializers.extend(
        [
            numpy_helper.from_array(np.array([c2], dtype=np.float32), name="c2"),
            numpy_helper.from_array(np.array([c1], dtype=np.float32), name="c1"),
            numpy_helper.from_array(np.array([c0], dtype=np.float32), name="c0"),
            numpy_helper.from_array(spec.w2.astype(np.float32).T.copy(), name="w2_t"),
            numpy_helper.from_array(spec.b2.astype(np.float32).copy(), name="b2"),
        ]
    )
    nodes.extend(
        [
            helper.make_node("Mul", ["z1", "z1"], ["z1_sq"]),
            helper.make_node("Mul", ["z1_sq", "c2"], ["poly_quad"]),
            helper.make_node("Mul", ["z1", "c1"], ["poly_lin"]),
            helper.make_node("Add", ["poly_quad", "poly_lin"], ["h1_no_bias"]),
            helper.make_node("Add", ["h1_no_bias", "c0"], ["h1"]),
            helper.make_node("MatMul", ["h1", "w2_t"], ["z2_mm"]),
            helper.make_node("Add", ["z2_mm", "b2"], [output_name]),
        ]
    )


def _build_head_onnx_model(
    spec: ClassificationHeadSpec,
    input_name: str,
    output_name: str,
    opset_version: int,
) -> onnx.ModelProto:
    """Construct and validate a fixed-shape ONNX ModelProto for ClassificationHeadSpec."""
    initializers = [
        numpy_helper.from_array(spec.w1.astype(np.float32).T.copy(), name="w1_t"),
        numpy_helper.from_array(spec.b1.astype(np.float32).copy(), name="b1"),
    ]
    nodes = [helper.make_node("MatMul", [input_name, "w1_t"], ["z1_mm"])]

    if spec.architecture == "linear":
        nodes.append(helper.make_node("Add", ["z1_mm", "b1"], [output_name]))
    else:
        nodes.append(helper.make_node("Add", ["z1_mm", "b1"], ["z1"]))
        _append_poly_mlp_layer(spec, output_name, initializers, nodes)

    graph = helper.make_graph(
        nodes=nodes,
        name="emotion_head_graph",
        inputs=[helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [1, spec.input_dim])],
        outputs=[
            helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [1, spec.output_dim])
        ],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="zkml-emotion",
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def export_head_to_onnx(
    spec: ClassificationHeadSpec,
    onnx_path: Path,
    opset_version: int = 14,
) -> ExportedHeadOnnx:
    """Export ClassificationHeadSpec as fixed [1, input_dim] -> [1, output_dim] ONNX."""
    onnx_path = resolve_contained_path(onnx_path.parent, onnx_path.name, create_base=True)
    manifest_name = onnx_path.with_suffix(".onnx.json").name
    manifest_path = resolve_contained_path(onnx_path.parent, manifest_name, create_base=True)

    input_name = "input_0"
    output_name = "logits"
    model = _build_head_onnx_model(spec, input_name, output_name, opset_version)
    onnx_path = write_bytes_artifact(onnx_path.parent, onnx_path.name, model.SerializeToString())

    max_abs_diff = verify_head_onnx(spec, onnx_path, input_name=input_name, output_name=output_name)
    onnx_sha = compute_file_sha256(onnx_path)
    manifest: dict[str, Any] = {
        "profile_name": spec.profile_name,
        "architecture": spec.architecture,
        "input_name": input_name,
        "output_name": output_name,
        "input_shape": [1, spec.input_dim],
        "output_shape": [1, spec.output_dim],
        "head_manifest_sha256": spec.manifest_sha256,
        "onnx_sha256": onnx_sha,
        "max_abs_diff": max_abs_diff,
    }
    write_json_artifact(manifest_path.parent, manifest_path.name, manifest)
    return ExportedHeadOnnx(
        onnx_path=onnx_path,
        manifest_path=manifest_path,
        onnx_sha256=onnx_sha,
        input_name=input_name,
        output_name=output_name,
        input_shape=(1, spec.input_dim),
        output_shape=(1, spec.output_dim),
        max_abs_diff=max_abs_diff,
    )


def verify_head_onnx(
    spec: ClassificationHeadSpec,
    onnx_path: Path,
    input_name: str = "input_0",
    output_name: str = "logits",
    atol: float = 1e-4,
) -> float:
    """Verify ONNX Runtime CPU output parity against forward_head."""
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed=42)
    sample = rng.normal(0.0, 0.25, size=(1, spec.input_dim)).astype(np.float32)

    expected = forward_head(spec, sample)
    ort_out = session.run([output_name], {input_name: sample})[0]
    diff = float(np.max(np.abs(expected - ort_out)))
    if diff > atol:
        raise ModelLoadError(
            f"ONNX Runtime parity check failed: max_abs_diff={diff:.6e} > atol={atol:.6e}"
        )
    return diff
