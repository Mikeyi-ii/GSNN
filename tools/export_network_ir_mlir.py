from __future__ import annotations

import re
from pathlib import Path

from compiler.gsnn_ir import ConcatBlock, ConvBlock, NetworkIR, TensorSpec


def _tensor_type(tensor: TensorSpec) -> str:
    shape = "x".join(str(int(dim)) for dim in tensor.shape)
    return f"tensor<{shape}xf32>"


def _ssa_name(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_$]", "_", name).strip("_")
    if not sanitized:
        sanitized = "tensor"
    if sanitized[0].isdigit():
        sanitized = "_" + sanitized
    return "%" + sanitized


def _dense_hex(path: str) -> str:
    payload = Path(path).read_bytes().hex()
    if not payload:
        raise ValueError(f"empty parameter file: {path}")
    return f'dense<"{payload}">'


def _int_list(values: list[int]) -> str:
    return "[" + ", ".join(str(int(value)) for value in values) + "]"


def _emit_conv(
    lines: list[str],
    block: ConvBlock,
    index: int,
    value_by_tensor: dict[str, str],
) -> str:
    weight_path = block.materialized_weight_path
    bias_path = block.materialized_bias_path
    if not weight_path or not bias_path:
        raise ValueError(f"conv block {block.name!r} has no materialized parameters")
    weight_type = f"tensor<{'x'.join(str(int(dim)) for dim in block.weight_shape)}xf32>"
    bias_type = f"tensor<{'x'.join(str(int(dim)) for dim in (block.bias_shape or []))}xf32>"
    weight_var = f"%w{index}"
    bias_var = f"%b{index}"
    conv_var = f"%conv{index}"
    lines.append(f"    {weight_var} = onnx.Constant {_dense_hex(weight_path)} : {weight_type}")
    lines.append(f"    {bias_var} = onnx.Constant {_dense_hex(bias_path)} : {bias_type}")
    input_value = value_by_tensor[block.inputs[0].name]
    conv_type = _tensor_type(block.outputs[0])
    lines.append(
        f'    {conv_var} = "onnx.Conv"({input_value}, {weight_var}, {bias_var}) '
        f'{{onnx_node_name = "{block.name}", kernel_shape = {_int_list(block.kernel_shape)}, '
        f"strides = {_int_list(block.strides)}, pads = {_int_list(block.pads)}, "
        f"dilations = {_int_list(block.dilations)}}} : "
        f"({_tensor_type(block.inputs[0])}, {weight_type}, {bias_type}) -> {conv_type}"
    )
    output_var = conv_var
    if block.activation == "relu":
        output_var = _ssa_name(block.outputs[0].name)
        lines.append(
            f'    {output_var} = "onnx.Relu"({conv_var}) '
            f'{{onnx_node_name = "{block.name}_relu"}} : ({conv_type}) -> {conv_type}'
        )
    value_by_tensor[block.outputs[0].name] = output_var
    return output_var


def _emit_concat(
    lines: list[str],
    block: ConcatBlock,
    index: int,
    value_by_tensor: dict[str, str],
) -> str:
    inputs = ", ".join(value_by_tensor[tensor.name] for tensor in block.inputs)
    input_types = ", ".join(_tensor_type(tensor) for tensor in block.inputs)
    output_type = _tensor_type(block.outputs[0])
    output_var = _ssa_name(block.outputs[0].name)
    lines.append(
        f'    {output_var} = "onnx.Concat"({inputs}) '
        f'{{onnx_node_name = "{block.name}", axis = {int(block.axis)} : si64}} : '
        f"({input_types}) -> {output_type}"
    )
    value_by_tensor[block.outputs[0].name] = output_var
    return output_var


def emit_network_ir_mlir(network: NetworkIR) -> str:
    lines = ["module {"]
    outputs = ", ".join(f'"{tensor.name}"' for tensor in network.output_tensors)
    lines.append(
        '  "onnx.EntryPoint"() '
        f'{{input_names = ["{network.input_tensor.name}"], output_names = [{outputs}]}} '
        ": () -> ()"
    )
    lines.append(
        f"  func.func @main_graph(%arg0: {_tensor_type(network.input_tensor)} "
        f'{{onnx.name = "{network.input_tensor.name}"}}) -> {_tensor_type(network.output_tensors[0])} {{'
    )

    value_by_tensor: dict[str, str] = {network.input_tensor.name: "%arg0"}
    final_value = ""
    for index, block in enumerate(network.blocks):
        if isinstance(block, ConvBlock):
            final_value = _emit_conv(lines, block, index, value_by_tensor)
        elif isinstance(block, ConcatBlock):
            final_value = _emit_concat(lines, block, index, value_by_tensor)
        else:
            raise ValueError(f"unsupported block kind for MLIR export: {block.kind}")

    lines.append(f"    return {final_value} : {_tensor_type(network.output_tensors[0])}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"
