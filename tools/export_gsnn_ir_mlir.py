from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler.frontend_manifest import load_manifest_model, load_network_ir_json
from compiler.gsnn_ir import (
    ConcatBlock,
    ConvBlock,
    NetworkIR,
    PoolBlock,
    TensorSpec,
    UpsampleBlock,
)


def load_export_network(model_path: str) -> NetworkIR:
    payload = json.loads(Path(model_path).read_text(encoding="utf-8"))
    if "blocks" in payload:
        return load_network_ir_json(model_path)
    if "layers" in payload:
        return load_manifest_model(model_path)
    raise ValueError(
        f"model JSON {model_path!r} must contain either a top-level 'blocks' or 'layers' array"
    )


def _tensor_type(tensor: TensorSpec) -> str:
    shape = "x".join(str(int(dim)) for dim in tensor.shape)
    return f"tensor<{shape}xf32>"


def _ssa_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_$]", "_", name).strip("_") or "value"
    if base[0].isdigit():
        base = "_" + base
    candidate = base
    suffix = 1
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return f"%{candidate}"


def _int_attr(name: str, value: int) -> str:
    return f"{name} = {int(value)} : i64"


def _symbol_name(name: str) -> str:
    return "".join(char if char.isalnum() or char == "_" else "_" for char in name)


def emit_network_ir_gsnn_mlir(network: NetworkIR) -> str:
    if not network.output_tensors:
        raise ValueError("network must declare at least one output tensor")

    used_names: set[str] = set()
    function_args = [f"%arg0: {_tensor_type(network.input_tensor)}"]
    value_by_tensor = {network.input_tensor.name: "%arg0"}
    argument_types: list[str] = [_tensor_type(network.input_tensor)]
    next_argument = 1

    lines = ["module {"]
    body: list[str] = []
    for block in network.blocks:
        if isinstance(block, ConvBlock):
            if len(block.inputs) != 1 or len(block.outputs) != 1:
                raise ValueError(f"conv block {block.name!r} must have one input and one output")
            if len(block.weight_shape) != 4:
                raise ValueError(f"conv block {block.name!r} has invalid weight shape")
            if not block.bias_shape:
                raise ValueError(f"conv block {block.name!r} must have a bias shape")
            if len(block.kernel_shape) != 2 or len(block.strides) != 2 or len(block.pads) < 2:
                raise ValueError(f"conv block {block.name!r} has incomplete geometry")

            input_value = value_by_tensor.get(block.inputs[0].name)
            if input_value is None:
                raise KeyError(f"missing SSA value for tensor {block.inputs[0].name!r}")
            weight_type = _tensor_type(TensorSpec("weight", block.weight_shape))
            bias_type = _tensor_type(TensorSpec("bias", block.bias_shape))
            weight_arg = f"%arg{next_argument}"
            next_argument += 1
            bias_arg = f"%arg{next_argument}"
            next_argument += 1
            function_args.extend([f"{weight_arg}: {weight_type}", f"{bias_arg}: {bias_type}"])
            argument_types.extend([weight_type, bias_type])

            conv_output_tensor = block.outputs[0]
            if block.fused_pool:
                if (
                    block.pool_kernel_shape != [2, 2]
                    or block.pool_strides != [2, 2]
                    or len(block.pool_pads) < 2
                    or block.pool_pads[0] != 0
                    or block.pool_pads[1] != 0
                ):
                    raise ValueError(
                        f"conv block {block.name!r} has unsupported fused pool geometry "
                        f"kernel={block.pool_kernel_shape} stride={block.pool_strides} "
                        f"pads={block.pool_pads}"
                    )
                input_shape = [int(dim) for dim in block.inputs[0].shape]
                if len(input_shape) != 4:
                    raise ValueError(
                        f"conv block {block.name!r} fused pool requires static NCHW input"
                    )
                conv_h = (
                    input_shape[2] + 2 * block.pads[0] - block.kernel_shape[0]
                ) // block.strides[0] + 1
                conv_w = (
                    input_shape[3] + 2 * block.pads[1] - block.kernel_shape[1]
                ) // block.strides[1] + 1
                conv_output_tensor = TensorSpec(
                    f"{block.fused_pool}__prepool",
                    [input_shape[0], int(block.weight_shape[0]), conv_h, conv_w],
                    elem_type=block.outputs[0].elem_type,
                )

            output_value = _ssa_name(conv_output_tensor.name, used_names)
            symbol = _symbol_name(block.name)
            attrs = [
                f'gsnn.block_name = "{block.name}"',
                f'gsnn.original_block_name = "{block.name}"',
                f'gsnn.weight_symbol = "G.{symbol}_weight"',
                f'gsnn.bias_symbol = "G.{symbol}_bias"',
                _int_attr("kernel_h", block.kernel_shape[0]),
                _int_attr("kernel_w", block.kernel_shape[1]),
                _int_attr("pad_h", block.pads[0]),
                _int_attr("pad_w", block.pads[1]),
                _int_attr("stride_h", block.strides[0]),
                _int_attr("stride_w", block.strides[1]),
                _int_attr("groups", block.groups),
            ]
            if block.activation == "relu":
                attrs.append("relu")
            body.append(
                f"    {output_value} = gsnn.conv2d {input_value}, {weight_arg}, {bias_arg} "
                f"{{{', '.join(attrs)}}} : {_tensor_type(block.inputs[0])}, "
                f"{weight_type}, {bias_type} -> {_tensor_type(conv_output_tensor)}"
            )
            value_by_tensor[conv_output_tensor.name] = output_value

            if block.fused_pool:
                pool_output_value = _ssa_name(block.outputs[0].name, used_names)
                pool_attrs = [
                    f'gsnn.block_name = "{block.fused_pool}"',
                    f'gsnn.original_block_name = "{block.fused_pool}"',
                    _int_attr("kernel_h", block.pool_kernel_shape[0]),
                    _int_attr("kernel_w", block.pool_kernel_shape[1]),
                    _int_attr("pad_h", block.pool_pads[0]),
                    _int_attr("pad_w", block.pool_pads[1]),
                    _int_attr("stride_h", block.pool_strides[0]),
                    _int_attr("stride_w", block.pool_strides[1]),
                ]
                body.append(
                    f"    {pool_output_value} = gsnn.maxpool2d {output_value} "
                    f"{{{', '.join(pool_attrs)}}} : {_tensor_type(conv_output_tensor)} -> "
                    f"{_tensor_type(block.outputs[0])}"
                )
                output_value = pool_output_value

            value_by_tensor[block.outputs[0].name] = output_value
            continue

        if isinstance(block, PoolBlock):
            if len(block.inputs) != 1 or len(block.outputs) != 1:
                raise ValueError(f"pool block {block.name!r} must have one input and one output")
            if block.pool_mode != "max":
                raise ValueError(
                    f"pool block {block.name!r} uses unsupported mode {block.pool_mode!r}; "
                    "GSNN maxpool2d only supports max"
                )
            if len(block.kernel_shape) != 2 or len(block.strides) != 2 or len(block.pads) < 2:
                raise ValueError(f"pool block {block.name!r} has incomplete geometry")
            input_value = value_by_tensor.get(block.inputs[0].name)
            if input_value is None:
                raise KeyError(f"missing SSA value for tensor {block.inputs[0].name!r}")
            output_value = _ssa_name(block.outputs[0].name, used_names)
            attrs = [
                f'gsnn.block_name = "{block.name}"',
                f'gsnn.original_block_name = "{block.name}"',
                _int_attr("kernel_h", block.kernel_shape[0]),
                _int_attr("kernel_w", block.kernel_shape[1]),
                _int_attr("pad_h", block.pads[0]),
                _int_attr("pad_w", block.pads[1]),
                _int_attr("stride_h", block.strides[0]),
                _int_attr("stride_w", block.strides[1]),
            ]
            body.append(
                f"    {output_value} = gsnn.maxpool2d {input_value} "
                f"{{{', '.join(attrs)}}} : {_tensor_type(block.inputs[0])} -> "
                f"{_tensor_type(block.outputs[0])}"
            )
            value_by_tensor[block.outputs[0].name] = output_value
            continue

        if isinstance(block, UpsampleBlock):
            if len(block.inputs) != 1 or len(block.outputs) != 1:
                raise ValueError(f"upsample block {block.name!r} must have one input and one output")
            if block.mode != "nearest":
                raise ValueError(
                    f"upsample block {block.name!r} uses unsupported mode {block.mode!r}; "
                    "GSNN resize_nearest_2x only supports nearest"
                )
            input_shape = [int(dim) for dim in block.inputs[0].shape]
            output_shape = [int(dim) for dim in block.outputs[0].shape]
            if (
                len(input_shape) != 4
                or len(output_shape) != 4
                or output_shape[0] != input_shape[0]
                or output_shape[1] != input_shape[1]
                or output_shape[2] != input_shape[2] * 2
                or output_shape[3] != input_shape[3] * 2
            ):
                raise ValueError(
                    f"upsample block {block.name!r} must map NCHW shape "
                    f"{input_shape} to {output_shape} by nearest 2x"
                )
            input_value = value_by_tensor.get(block.inputs[0].name)
            if input_value is None:
                raise KeyError(f"missing SSA value for tensor {block.inputs[0].name!r}")
            output_value = _ssa_name(block.outputs[0].name, used_names)
            body.append(
                f"    {output_value} = gsnn.resize_nearest_2x {input_value} "
                f'{{gsnn.block_name = "{block.name}", gsnn.original_block_name = "{block.name}", '
                f"gsnn.scale_h = 2 : i64, gsnn.scale_w = 2 : i64}} : "
                f"{_tensor_type(block.inputs[0])} -> {_tensor_type(block.outputs[0])}"
            )
            value_by_tensor[block.outputs[0].name] = output_value
            continue

        if isinstance(block, ConcatBlock):
            if len(block.outputs) != 1:
                raise ValueError(f"concat block {block.name!r} must have one output")
            input_values = []
            for tensor in block.inputs:
                value = value_by_tensor.get(tensor.name)
                if value is None:
                    raise KeyError(f"missing SSA value for tensor {tensor.name!r}")
                input_values.append(value)
            output_value = _ssa_name(block.outputs[0].name, used_names)
            body.append(
                f"    {output_value} = gsnn.concat {', '.join(input_values)} "
                f'{{axis = {int(block.axis)} : i64, gsnn.block_name = "{block.name}", '
                f'gsnn.original_block_name = "{block.name}"}} : '
                f"{', '.join(_tensor_type(tensor) for tensor in block.inputs)} -> "
                f"{_tensor_type(block.outputs[0])}"
            )
            value_by_tensor[block.outputs[0].name] = output_value
            continue

        raise ValueError(f"unsupported block kind for GSNN MLIR export: {type(block).__name__}")

    results: list[str] = []
    output_types: list[str] = []
    for tensor in network.output_tensors:
        result = value_by_tensor.get(tensor.name)
        if result is None:
            raise KeyError(f"missing SSA value for network output {tensor.name!r}")
        results.append(result)
        output_types.append(_tensor_type(tensor))

    signature = ", ".join(function_args)
    return_type = (
        output_types[0]
        if len(output_types) == 1
        else f"({', '.join(output_types)})"
    )
    lines.append(
        f"  func.func @main_graph({signature}) -> {return_type} {{"
    )
    lines.extend(body)
    lines.append(f"    return {', '.join(results)} : {', '.join(output_types)}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a manifest NetworkIR to GSNN MLIR without ONNX")
    parser.add_argument("--manifest", required=True, help="Caffe-derived manifest JSON")
    parser.add_argument("--out", required=True, help="Output GSNN MLIR path")
    args = parser.parse_args()

    network = load_export_network(args.manifest)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(emit_network_ir_gsnn_mlir(network), encoding="utf-8")
    print(f"Wrote GSNN MLIR: {output}")
    print(f"Blocks: {len(network.blocks)}")
    print("Output:", ", ".join(tensor.name for tensor in network.output_tensors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())