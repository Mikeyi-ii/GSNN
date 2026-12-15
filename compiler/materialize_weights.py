from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any

from compiler.frontend_onnx import ParsedModel
from compiler.gsnn_ir import ConvBlock, NetworkIR
from compiler.weight_folding import fold_conv_bn_python


def _to_float(value: Any, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, (float, int)):
        return float(value)
    return default


def _shape_numel(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _flatten_values(tensor: Any) -> list[float]:
    if hasattr(tensor, "values"):
        return [float(value) for value in tensor.values]
    if hasattr(tensor, "reshape") and hasattr(tensor, "tolist"):
        return [float(value) for value in tensor.reshape(-1).tolist()]
    if isinstance(tensor, list):
        flat: list[float] = []
        for value in tensor:
            flat.extend(_flatten_values(value))
        return flat
    return [float(tensor)]


def _write_f32le(path: Path, values: list[float]) -> None:
    with path.open("wb") as handle:
        for value in values:
            handle.write(struct.pack("<f", float(value)))


def _artifact_stem(name: str) -> str:
    chars = []
    for char in name:
        chars.append(char if char.isalnum() or char in {"_", "-", "."} else "_")
    return "".join(chars)


def _disable_weight_pack_for_mlir() -> bool:
    """Return whether raw ONNX source order should bypass packing.

    The legacy GSNN runtime consumes input-channel-striped weight blobs, not
    ONNX's contiguous ``[out][in]`` order.  Packing therefore has to be the
    default for every real-runtime lowering.  Keep an explicit escape hatch
    for bring-up experiments that deliberately inspect the raw source order.
    """

    flag = os.getenv("GSNN_MLIR_WEIGHT_PACK", "").strip().lower()
    return flag in {"0", "false", "no", "off", "none", "raw"}


def materialize_conv_parameters(
    parsed: ParsedModel,
    network: NetworkIR,
    artifacts_dir: str,
) -> NetworkIR:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    node_map = {node.name: node for node in parsed.nodes}
    for block in network.blocks:
        if not isinstance(block, ConvBlock):
            continue

        weight = parsed.initializer_values[block.weight_name]
        bias = parsed.initializer_values[block.bias_name] if block.bias_name else None
        weight_values = _flatten_values(weight)
        out_channels = int(block.weight_shape[0]) if block.weight_shape else 0
        kernel_volume = _shape_numel([int(dim) for dim in block.weight_shape]) // max(out_channels, 1)
        bias_values = _flatten_values(bias) if bias is not None else None

        if block.fused_bn:
            bn_name = None
            for source in block.source_nodes:
                if source != block.name and source in node_map and node_map[source].op_type == "BatchNormalization":
                    bn_name = source
                    break
            if bn_name is None:
                raise ValueError(f"Missing BatchNormalization source for fused block {block.name}")
            bn_node = node_map[bn_name]
            gamma = parsed.initializer_values[bn_node.inputs[1]]
            beta = parsed.initializer_values[bn_node.inputs[2]]
            mean = parsed.initializer_values[bn_node.inputs[3]]
            var = parsed.initializer_values[bn_node.inputs[4]]
            epsilon = _to_float(bn_node.attributes.get("epsilon"), 1e-5)
            weight_values, bias_values = fold_conv_bn_python(
                weight=weight_values,
                out_channels=out_channels,
                kernel_volume=kernel_volume,
                gamma=_flatten_values(gamma),
                beta=_flatten_values(beta),
                mean=_flatten_values(mean),
                var=_flatten_values(var),
                epsilon=epsilon,
                bias=bias_values,
            )
            block.bn_epsilon = epsilon
        elif bias_values is not None:
            bias_values = [float(value) for value in bias_values]

        artifact_stem = _artifact_stem(block.name)
        weight_path = out_dir / f"{artifact_stem}.weight.f32bin"
        _write_f32le(weight_path, weight_values)
        block.materialized_weight_path = str(weight_path)

        if bias_values is not None:
            bias_path = out_dir / f"{artifact_stem}.bias.f32bin"
            _write_f32le(bias_path, bias_values)
            block.materialized_bias_path = str(bias_path)

        disable_weight_pack = _disable_weight_pack_for_mlir()

        if block.fused_bn:
            block.notes.append("materialized=folded_conv_bn")
        else:
            block.notes.append("materialized=conv")
        if disable_weight_pack:
            block.notes.append("weight_pack=none")

    network.metadata["artifacts_dir"] = str(out_dir)
    return network
