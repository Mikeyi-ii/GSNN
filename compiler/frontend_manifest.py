from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from compiler.gsnn_ir import ConcatBlock, ConvBlock, EltwiseBlock, NetworkIR, PoolBlock, TensorSpec, UpsampleBlock


IGNORED_LAYER_TYPES = {
    "Input",
    "BatchNorm",
    "Scale",
    "ReLU",
    "Softmax",
    "Yolov3DetectionOutput",
    "DetectionOutput",
}


def _tensor(name: str, shape: list[int | str]) -> TensorSpec:
    return TensorSpec(name=name, shape=shape)


def _network_tensor_from_dict(payload: dict[str, Any]) -> TensorSpec:
    return TensorSpec(
        name=payload["name"],
        shape=list(payload["shape"]),
        elem_type=payload.get("elem_type", "fp16"),
        address=payload.get("address"),
        bank=payload.get("bank"),
    )


def _network_block_from_dict(payload: dict[str, Any]):
    common = {
        "kind": payload["kind"],
        "name": payload["name"],
        "inputs": [_network_tensor_from_dict(item) for item in payload.get("inputs", [])],
        "outputs": [_network_tensor_from_dict(item) for item in payload.get("outputs", [])],
        "source_nodes": list(payload.get("source_nodes", [])),
        "notes": list(payload.get("notes", [])),
    }
    kind = payload["kind"]
    if kind == "conv":
        return ConvBlock(
            **common,
            weight_name=payload.get("weight_name", ""),
            weight_shape=list(payload.get("weight_shape", [])),
            bias_name=payload.get("bias_name"),
            bias_shape=payload.get("bias_shape"),
            materialized_weight_path=payload.get("materialized_weight_path"),
            materialized_bias_path=payload.get("materialized_bias_path"),
            kernel_shape=list(payload.get("kernel_shape", [])),
            strides=list(payload.get("strides", [])),
            pads=list(payload.get("pads", [])),
            dilations=list(payload.get("dilations", [])),
            groups=int(payload.get("groups", 1)),
            fused_bn=bool(payload.get("fused_bn", False)),
            bn_epsilon=payload.get("bn_epsilon"),
            activation=payload.get("activation"),
            fused_pool=payload.get("fused_pool"),
            pool_kernel_shape=list(payload.get("pool_kernel_shape", [])),
            pool_strides=list(payload.get("pool_strides", [])),
            pool_pads=list(payload.get("pool_pads", [])),
        )
    if kind == "pool":
        return PoolBlock(
            **common,
            pool_mode=payload.get("pool_mode", "max"),
            kernel_shape=list(payload.get("kernel_shape", [])),
            strides=list(payload.get("strides", [])),
            pads=list(payload.get("pads", [])),
            ceil_mode=int(payload.get("ceil_mode", 0)),
            fused_pad=bool(payload.get("fused_pad", False)),
            global_pooling=bool(payload.get("global_pooling", False)),
        )
    if kind == "upsample":
        return UpsampleBlock(
            **common,
            mode=payload.get("mode", "nearest"),
            coordinate_transformation_mode=payload.get("coordinate_transformation_mode", ""),
            nearest_mode=payload.get("nearest_mode", ""),
            scales=list(payload.get("scales", [])),
        )
    if kind == "concat":
        return ConcatBlock(**common, axis=int(payload.get("axis", 1)))
    if kind == "eltwise":
        return EltwiseBlock(**common, operation=payload.get("operation", "sum"))
    raise ValueError(f"Unsupported NetworkIR block kind: {kind!r}")


def load_network_ir_json(network_path: str) -> NetworkIR:
    payload = json.loads(Path(network_path).read_text(encoding="utf-8"))
    if "blocks" not in payload:
        raise ValueError(
            f"NetworkIR JSON {network_path!r} is missing the top-level 'blocks' array"
        )
    return NetworkIR(
        model_name=payload["model_name"],
        input_tensor=_network_tensor_from_dict(payload["input_tensor"]),
        output_tensors=[
            _network_tensor_from_dict(item) for item in payload.get("output_tensors", [])
        ],
        blocks=[_network_block_from_dict(item) for item in payload["blocks"]],
        metadata=dict(payload.get("metadata", {})),
    )


def _shape_of(tensor_name: str, tensor_shapes: dict[str, list[int]]) -> list[int]:
    shape = tensor_shapes.get(tensor_name)
    if not shape:
        raise KeyError(f"Missing inferred shape for tensor {tensor_name!r}")
    return shape


def _conv_out_dim(size: int, kernel: int, stride: int, pad: int) -> int:
    return ((size + 2 * pad - kernel) // stride) + 1


def _pool_out_dim(size: int, kernel: int, stride: int, pad: int) -> int:
    return math.ceil((size + 2 * pad - kernel) / stride) + 1


def _slice_shapes(input_shape: list[int], axis: int, slice_points: list[int]) -> list[list[int]]:
    bounds = [0, *slice_points, int(input_shape[axis])]
    shapes: list[list[int]] = []
    for start, end in zip(bounds, bounds[1:]):
        shape = list(input_shape)
        shape[axis] = end - start
        shapes.append(shape)
    return shapes


def _disable_conv0_pool_fusion() -> bool:
    value = os.getenv("GSNN_DISABLE_CONV0_POOL_FUSION", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _default_batch_norm_eps() -> float:
    value = os.getenv("GSNN_CAFFE_BN_EPSILON", "").strip()
    if value:
        return float(value)
    return 1e-5


def load_manifest_model(manifest_path: str) -> NetworkIR:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    layers = manifest["layers"]
    tensor_shapes: dict[str, list[int]] = {manifest["input_name"]: list(manifest["input_shape"])}
    for name, shape in manifest.get("input_shapes", {}).items():
        tensor_shapes[name] = list(shape)
    blocks: list[ConvBlock | PoolBlock | UpsampleBlock | ConcatBlock | EltwiseBlock] = []

    cursor = 0
    while cursor < len(layers):
        layer = layers[cursor]
        layer_type = layer["type"]

        if layer_type == "Convolution":
            conv = layer["conv"]
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            out_channels = int(conv["num_output"])
            kernel = int(conv["kernel_size"])
            stride = int(conv.get("stride", 1) or 1)
            pad = int(conv.get("pad", 0) or 0)
            groups = int(conv.get("group", 1) or 1)
            input_channels = int(input_shape[1])
            if input_channels % groups != 0:
                raise ValueError(
                    f"Invalid grouped convolution {layer['name']!r}: input_channels={input_channels}, groups={groups}"
                )
            output_name = layer["tops"][0]
            current_tensor_name = output_name
            output_shape = [
                input_shape[0],
                out_channels,
                _conv_out_dim(input_shape[2], kernel, stride, pad),
                _conv_out_dim(input_shape[3], kernel, stride, pad),
            ]

            source_layers = [layer["name"]]
            notes: list[str] = []
            fused_bn = False
            bn_epsilon = _default_batch_norm_eps()
            activation = None
            fused_pool = None
            pool_kernel_shape: list[int] = []
            pool_strides: list[int] = []
            pool_pads: list[int] = []
            lookahead = cursor + 1

            if lookahead < len(layers) and layers[lookahead]["type"] == "BatchNorm" and layers[lookahead]["bottoms"] == [current_tensor_name]:
                fused_bn = True
                bn_epsilon = float(
                    layers[lookahead].get("batch_norm", {}).get("eps", _default_batch_norm_eps())
                )
                source_layers.append(layers[lookahead]["name"])
                notes.append(f"fuse_bn={layers[lookahead]['name']}")
                if layers[lookahead]["tops"]:
                    current_tensor_name = layers[lookahead]["tops"][0]
                lookahead += 1
                if lookahead < len(layers) and layers[lookahead]["type"] == "Scale" and layers[lookahead]["bottoms"] == [current_tensor_name]:
                    source_layers.append(layers[lookahead]["name"])
                    notes.append(f"fuse_scale={layers[lookahead]['name']}")
                    if layers[lookahead]["tops"]:
                        current_tensor_name = layers[lookahead]["tops"][0]
                    lookahead += 1

            if lookahead < len(layers) and layers[lookahead]["type"] == "ReLU" and layers[lookahead]["bottoms"] == [current_tensor_name]:
                activation = "relu"
                source_layers.append(layers[lookahead]["name"])
                notes.append(f"activation={layers[lookahead]['name']}")
                if layers[lookahead]["tops"]:
                    current_tensor_name = layers[lookahead]["tops"][0]
                lookahead += 1

            if (
                lookahead < len(layers)
                and not _disable_conv0_pool_fusion()
                and layers[lookahead]["type"] == "Pooling"
                and input_shape == [1, 3, 256, 256]
                and kernel == 3
                and layers[lookahead]["bottoms"] == [current_tensor_name]
                and layers[lookahead]["pool"]["kernel_size"] == 2
                and layers[lookahead]["pool"]["stride"] == 2
            ):
                pool = layers[lookahead]["pool"]
                fused_pool = layers[lookahead]["name"]
                pool_kernel_shape = [int(pool["kernel_size"]), int(pool["kernel_size"])]
                pool_strides = [int(pool["stride"]), int(pool["stride"])]
                pool_pads = [int(pool.get("pad", 0) or 0)] * 4
                current_tensor_name = layers[lookahead]["tops"][0]
                output_shape = [
                    output_shape[0],
                    output_shape[1],
                    _pool_out_dim(output_shape[2], pool_kernel_shape[0], pool_strides[0], pool_pads[0]),
                    _pool_out_dim(output_shape[3], pool_kernel_shape[1], pool_strides[1], pool_pads[1]),
                ]
                source_layers.append(layers[lookahead]["name"])
                notes.append(f"fused_pool={layers[lookahead]['name']}")
                lookahead += 1

            output_name = current_tensor_name

            # BN folding materializes a bias tensor even when the original conv had none.
            has_effective_bias = bool(conv.get("bias_term")) or fused_bn

            block = ConvBlock(
                kind="conv",
                name=layer["name"],
                inputs=[_tensor(input_name, input_shape)],
                outputs=[_tensor(output_name, output_shape)],
                source_nodes=source_layers,
                notes=notes,
                weight_name=f"{layer['name']}_weight",
                weight_shape=[out_channels, input_channels // groups, kernel, kernel],
                bias_name=f"{layer['name']}_bias" if has_effective_bias else None,
                bias_shape=[out_channels] if has_effective_bias else None,
                kernel_shape=[kernel, kernel],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                dilations=[1, 1],
                groups=groups,
                fused_bn=fused_bn,
                bn_epsilon=bn_epsilon if fused_bn else None,
                activation=activation,
                fused_pool=fused_pool,
                pool_kernel_shape=pool_kernel_shape,
                pool_strides=pool_strides,
                pool_pads=pool_pads,
            )
            blocks.append(block)
            tensor_shapes[output_name] = output_shape
            cursor = lookahead
            continue

        if layer_type == "Pooling":
            pool = layer["pool"]
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            pool_mode = str(pool.get("mode", "MAX") or "MAX").upper()
            global_pooling = bool(pool.get("global_pooling"))
            if global_pooling:
                kernel = int(input_shape[2])
                stride = 1
                pad = 0
            else:
                kernel = int(pool["kernel_size"])
                stride = int(pool.get("stride", 1) or 1)
                pad = int(pool.get("pad", 0) or 0)
            output_name = layer["tops"][0]
            if global_pooling:
                output_shape = [input_shape[0], input_shape[1], 1, 1]
            else:
                output_shape = [
                    input_shape[0],
                    input_shape[1],
                    _pool_out_dim(input_shape[2], kernel, stride, pad),
                    _pool_out_dim(input_shape[3], kernel, stride, pad),
                ]
            block = PoolBlock(
                kind="pool",
                name=layer["name"],
                inputs=[_tensor(input_name, input_shape)],
                outputs=[_tensor(output_name, output_shape)],
                source_nodes=[layer["name"]],
                notes=[f"mode={pool_mode.lower()}"] if pool_mode else [],
                pool_mode=pool_mode.lower(),
                kernel_shape=[kernel, kernel],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                ceil_mode=0,
                fused_pad=False,
                global_pooling=global_pooling,
            )
            blocks.append(block)
            tensor_shapes[output_name] = output_shape
            cursor += 1
            continue

        if layer_type == "Upsample":
            upsample = layer["upsample"]
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            scale = int(upsample["scale"])
            output_name = layer["tops"][0]
            output_shape = [input_shape[0], input_shape[1], input_shape[2] * scale, input_shape[3] * scale]
            block = UpsampleBlock(
                kind="upsample",
                name=layer["name"],
                inputs=[_tensor(input_name, input_shape)],
                outputs=[_tensor(output_name, output_shape)],
                source_nodes=[layer["name"]],
                notes=[],
                mode="nearest",
                coordinate_transformation_mode="",
                nearest_mode="",
                scales=[1.0, 1.0, float(scale), float(scale)],
            )
            blocks.append(block)
            tensor_shapes[output_name] = output_shape
            cursor += 1
            continue

        if layer_type == "Concat" and layer["name"] != "yolo-output":
            input_names = list(layer["bottoms"])
            input_shapes = [_shape_of(name, tensor_shapes) for name in input_names]
            axis = int(layer.get("concat", {}).get("axis", 1) or 1)
            output_shape = list(input_shapes[0])
            output_shape[axis] = sum(int(shape[axis]) for shape in input_shapes)
            output_name = layer["tops"][0]
            block = ConcatBlock(
                kind="concat",
                name=layer["name"],
                inputs=[_tensor(name, shape) for name, shape in zip(input_names, input_shapes)],
                outputs=[_tensor(output_name, output_shape)],
                source_nodes=[layer["name"]],
                notes=[f"axis={axis}"],
                axis=axis,
            )
            blocks.append(block)
            tensor_shapes[output_name] = output_shape
            cursor += 1
            continue

        if layer_type == "Eltwise":
            input_names = list(layer["bottoms"])
            input_shapes = [_shape_of(name, tensor_shapes) for name in input_names]
            output_name = layer["tops"][0]
            output_shape = list(input_shapes[0])
            block = EltwiseBlock(
                kind="eltwise",
                name=layer["name"],
                inputs=[_tensor(name, shape) for name, shape in zip(input_names, input_shapes)],
                outputs=[_tensor(output_name, output_shape)],
                source_nodes=[layer["name"]],
                notes=[f"operation={str(layer.get('eltwise', {}).get('operation', 'SUM')).lower()}"],
                operation=str(layer.get("eltwise", {}).get("operation", "SUM")).lower(),
            )
            blocks.append(block)
            tensor_shapes[output_name] = output_shape
            cursor += 1
            continue

        if layer_type == "Dropout":
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            for output_name in layer["tops"]:
                tensor_shapes[output_name] = list(input_shape)
            cursor += 1
            continue

        if layer_type == "Crop":
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            reference_shape = _shape_of(layer["bottoms"][1], tensor_shapes) if len(layer["bottoms"]) > 1 else input_shape
            axis = int(layer.get("crop", {}).get("axis", 2) or 2)
            output_shape = list(input_shape)
            for dim_index in range(axis, len(output_shape)):
                output_shape[dim_index] = reference_shape[dim_index]
            tensor_shapes[layer["tops"][0]] = output_shape
            cursor += 1
            continue

        if layer_type == "Slice":
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            axis = int(layer.get("slice", {}).get("axis", 1) or 1)
            slice_points = [int(point) for point in layer.get("slice", {}).get("slice_point", [])]
            output_shapes = _slice_shapes(input_shape, axis, slice_points)
            if len(output_shapes) != len(layer["tops"]):
                raise ValueError(
                    f"Slice layer {layer['name']!r} produced {len(output_shapes)} shapes "
                    f"for {len(layer['tops'])} outputs"
                )
            for output_name, output_shape in zip(layer["tops"], output_shapes):
                tensor_shapes[output_name] = output_shape
            cursor += 1
            continue

        if layer_type == "ReLU":
            input_name = layer["bottoms"][0]
            input_shape = _shape_of(input_name, tensor_shapes)
            for output_name in layer["tops"]:
                tensor_shapes[output_name] = list(input_shape)
            cursor += 1
            continue

        if layer_type in IGNORED_LAYER_TYPES:
            cursor += 1
            continue

        raise NotImplementedError(
            f"Unsupported manifest layer type {layer_type!r} at layer {layer['name']!r}. "
            "Add parser/lowering support before compiling this model through the manifest path."
        )

    output_names: list[str] = []
    logical_outputs: list[dict[str, Any]] = []
    slice_source_output: str | None = None
    for layer in layers:
        if layer["type"] == "Yolov3DetectionOutput":
            output_names = list(layer["bottoms"])
            break
    if not output_names:
        for layer in reversed(layers):
            if layer["type"] == "Slice":
                slice_source_output = layer["bottoms"][0]
                output_names = [slice_source_output]
                logical_outputs = [
                    {"name": name, "shape": _shape_of(name, tensor_shapes)}
                    for name in layer["tops"]
                ]
                break
    if not output_names:
        for layer in reversed(layers):
            if layer["type"] == "Concat" and layer["name"] == "yolo-output":
                output_names = list(layer["bottoms"])
                break
    if not output_names and blocks:
        output_names = [blocks[-1].outputs[0].name]

    output_tensors = [_tensor(name, _shape_of(name, tensor_shapes)) for name in output_names]
    metadata = {
        "source_model": manifest["model_name"],
        "source_manifest": str(Path(manifest_path).resolve()),
        "source_type": "caffe_manifest",
        "note": "Manifest path provides structural lowering on Windows without ONNX/MLIR or folded numeric weights.",
    }
    if logical_outputs:
        metadata["logical_output_tensors"] = logical_outputs
    if slice_source_output:
        metadata["slice_source_output"] = slice_source_output
    return NetworkIR(
        model_name=manifest["model_name"],
        input_tensor=_tensor(manifest["input_name"], list(manifest["input_shape"])),
        output_tensors=output_tensors,
        blocks=blocks,
        metadata=metadata,
    )
