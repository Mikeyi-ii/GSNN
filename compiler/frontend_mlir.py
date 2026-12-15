from __future__ import annotations

import ast
import re
import struct
from pathlib import Path
from typing import Any

from compiler.frontend_onnx import ParsedModel, ParsedNode
from compiler.tensor_data import TensorData


_ARG_RE = re.compile(r"(?P<name>%[\w\d]+)\s*:\s*(?P<type>tensor<[^>]+>)")
_RETURN_RE = re.compile(r"return\s+(?P<values>.+?)\s*:\s*(?P<types>.+)")
_GENERIC_OP_RE = re.compile(
    r"^(?P<outputs>%[\w\d]+(?:\s*,\s*%[\w\d]+)*)\s*=\s*"
    r'(?P<op>"onnx\.[^"]+"|onnx\.[A-Za-z0-9_]+)'
    r"\((?P<inputs>.*?)\)"
    r"(?:\s*<\{(?P<attrs1>.*)\}>)?"
    r"(?:\s*\{(?P<attrs2>.*)\})?"
    r"\s*:\s*(?P<input_types>\(.*\)|none|tensor<[^>]+>)\s*->\s*(?P<output_types>\(.*\)|none|tensor<[^>]+>)$"
)
_CONST_RE = re.compile(
    r"^(?P<output>%[\w\d]+)\s*=\s*"
    r'(?:"onnx\.Constant"|onnx\.Constant)\s+'
    r"(?P<value>dense<.*>|dense_resource<.*>)\s*:\s*(?P<type>tensor<[^>]+>)$"
)
_ENTRY_INPUT_RE = re.compile(r"input_names\s*=\s*\[(?P<names>[^\]]*)\]")
_ENTRY_OUTPUT_RE = re.compile(r"output_names\s*=\s*\[(?P<names>[^\]]*)\]")


def _extract_balanced_region(text: str, start_index: int, open_char: str, close_char: str) -> tuple[str, int] | None:
    if start_index < 0 or start_index >= len(text) or text[start_index] != open_char:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start_index, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return text[start_index + 1 : index], index + 1
    return None


def _parse_func_header(header_text: str) -> tuple[list[str], str] | None:
    normalized = " ".join(header_text.split())
    if not normalized.startswith("func.func "):
        return None

    name_pos = normalized.find("@")
    if name_pos < 0:
        return None
    args_pos = normalized.find("(", name_pos)
    if args_pos < 0:
        return None

    args_region = _extract_balanced_region(normalized, args_pos, "(", ")")
    if not args_region:
        return None
    args_text, next_pos = args_region
    args = _split_top_level(args_text) if args_text.strip() else []

    returns = ""
    arrow_pos = normalized.find("->", next_pos)
    if arrow_pos >= 0:
        returns = normalized[arrow_pos + 2 :].strip()
        attr_pos = returns.find(" attributes ")
        if attr_pos >= 0:
            returns = returns[:attr_pos].strip()
        if returns.endswith("{"):
            returns = returns[:-1].strip()
    return args, returns


def _signature_names(values: list[str] | str) -> list[str]:
    entries: list[str]
    if isinstance(values, str):
        text = values.strip()
        if text.startswith("(") and text.endswith(")"):
            entries = _split_top_level(text[1:-1])
        else:
            entries = [text] if text else []
    else:
        entries = values
    names = []
    for entry in entries:
        match = re.search(r'onnx\.name\s*=\s*"([^"]+)"', entry)
        names.append(match.group(1) if match else "")
    return names


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth_angle = 0
    depth_round = 0
    depth_square = 0
    depth_curly = 0
    in_string = False
    escape = False

    for char in text:
        if in_string:
            current.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            current.append(char)
            continue

        if char == "<":
            depth_angle += 1
        elif char == ">":
            depth_angle -= 1
        elif char == "(":
            depth_round += 1
        elif char == ")":
            depth_round -= 1
        elif char == "[":
            depth_square += 1
        elif char == "]":
            depth_square -= 1
        elif char == "{":
            depth_curly += 1
        elif char == "}":
            depth_curly -= 1

        if (
            char == sep
            and depth_angle == 0
            and depth_round == 0
            and depth_square == 0
            and depth_curly == 0
        ):
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return ast.literal_eval(text)
    return text


def _parse_scalar(text: str) -> Any:
    value = text.strip()
    if not value:
        return value
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return ast.literal_eval(value)
    if value in {"true", "false"}:
        return value == "true"
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?", value):
        return float(value)
    return value


def _parse_attr_value(text: str) -> Any:
    value = text.strip()
    if not value:
        return value
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_attr_value(part) for part in _split_top_level(inner)]
    if " : " in value:
        head, tail = value.rsplit(" : ", 1)
        if re.fullmatch(r"[\w?<>[\]().,:x]+", tail.strip()):
            value = head.strip()
    return _parse_scalar(value)


def _parse_attr_map(text: str) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    body = text.strip()
    if not body:
        return attrs
    for item in _split_top_level(body):
        if "=" not in item:
            continue
        key, raw_value = item.split("=", 1)
        attrs[key.strip()] = _parse_attr_value(raw_value)
    return attrs


def _shape_from_tensor_type(type_text: str) -> list[int | str]:
    type_text = type_text.strip()
    if type_text == "none":
        return []
    match = re.search(r"tensor<(.+)>", type_text)
    if not match:
        return []
    inner = match.group(1)
    if inner == "*" or inner.startswith("*x"):
        return []
    pieces = inner.split("x")
    dims: list[int | str] = []
    for piece in pieces[:-1]:
        token = piece.strip()
        if not token:
            continue
        if token == "?":
            dims.append("?")
        elif re.fullmatch(r"-?\d+", token):
            dims.append(int(token))
        else:
            dims.append(token)
    return dims


def _dtype_from_tensor_type(type_text: str) -> str:
    match = re.search(r"tensor<(.+)>", type_text.strip())
    if not match:
        raise ValueError(f"Unsupported tensor type: {type_text}")
    elem = match.group(1).split("x")[-1].strip()
    if elem in {"f32", "f16", "i64", "i32", "i1"}:
        return elem
    raise ValueError(f"Unsupported element type {elem!r}")


def _parse_hex_scalar(token: str, elem_type: str):
    value = token.strip()
    if not value.startswith(("0x", "0X")):
        return None
    bits = int(value, 16)

    if elem_type == "f32":
        return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
    if elem_type == "f16":
        return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    if elem_type == "i64":
        return bits - (1 << 64) if bits >= (1 << 63) else bits
    if elem_type == "i32":
        return bits - (1 << 32) if bits >= (1 << 31) else bits
    if elem_type == "i1":
        return bool(bits)
    return bits


def _parse_constant_value(raw_value: str, type_text: str):
    elem_type = _dtype_from_tensor_type(type_text)
    shape = _shape_from_tensor_type(type_text)
    target_shape = [int(dim) for dim in shape]
    payload = raw_value.strip()

    if payload.startswith('dense<"') and payload.endswith('">'):
        hex_blob = ast.literal_eval(payload[6:-1]).strip()
        if hex_blob.startswith(("0x", "0X")):
            hex_blob = hex_blob[2:]
        hex_blob = re.sub(r"\s+", "", hex_blob)
        hex_blob = hex_blob.replace("_", "")
        raw_bytes = bytes.fromhex(hex_blob)
        return TensorData.from_bytes(raw_bytes, elem_type, target_shape)
    elif payload.startswith("dense<[") and payload.endswith("]>"):
        values = ast.literal_eval(payload[6:-1])
        return TensorData.from_nested(values, target_shape, elem_type)
    elif payload.startswith("dense<") and payload.endswith(">"):
        scalar_text = payload[6:-1].strip()
        hex_scalar = _parse_hex_scalar(scalar_text, elem_type)
        scalar_value = hex_scalar if hex_scalar is not None else _parse_scalar(scalar_text)
        if target_shape:
            return TensorData.full(target_shape, scalar_value, elem_type)
        return TensorData.from_scalar(scalar_value, elem_type)
    else:
        raise ValueError(f"Unsupported constant payload: {raw_value}")

def _transpose_2d_tensor(tensor: TensorData) -> TensorData:
    if tensor.ndim != 2:
        raise ValueError("Expected a 2D tensor to transpose")
    rows, cols = tensor.shape
    transposed: list[Any] = []
    for col in range(int(cols)):
        for row in range(int(rows)):
            transposed.append(tensor.values[int(row) * int(cols) + int(col)])
    return TensorData(transposed, [int(cols), int(rows)], tensor.elem_type)


def _parse_type_list(type_text: str) -> list[list[int | str]]:
    text = type_text.strip()
    if text == "none":
        return [[]]
    if text.startswith("(") and text.endswith(")"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_shape_from_tensor_type(part) for part in _split_top_level(inner)]
    return [_shape_from_tensor_type(text)]


def _canonical_node_name(raw_name: str) -> str:
    name = _strip_quotes(raw_name)
    match = re.match(r"(layer\d+)-bn-(layer\d+-conv)(?:_\d+)?$", name)
    if match:
        return match.group(2)
    return re.sub(r"_\d+$", "", name)


def _pick_logical_name(*names: str) -> str:
    for candidate in names:
        if not candidate:
            continue
        normalized = _canonical_node_name(candidate)
        if normalized.startswith("layer"):
            return normalized
    for candidate in names:
        if candidate:
            return _canonical_node_name(candidate)
    return "unnamed"


def _build_maps(nodes: list[ParsedNode]) -> tuple[dict[str, ParsedNode], dict[str, list[ParsedNode]]]:
    producer_map: dict[str, ParsedNode] = {}
    consumer_map: dict[str, list[ParsedNode]] = {}
    for node in nodes:
        for output in node.outputs:
            producer_map[output] = node
        for input_name in node.inputs:
            consumer_map.setdefault(input_name, []).append(node)
    return producer_map, consumer_map


def _normalize_weight_for_conv(
    weight_name: str,
    bias_name: str,
    input_shape: list[int | str],
    output_shape: list[int | str],
    initializer_shapes: dict[str, list[int]],
    initializer_values: dict[str, Any],
) -> None:
    if len(input_shape) != 4 or len(output_shape) != 4:
        raise ValueError("1x1 conv recovery expects 4D input/output tensors")

    in_channels = int(input_shape[1])
    out_channels = int(output_shape[1])
    weight = initializer_values[weight_name]
    bias = initializer_values[bias_name]

    if weight.ndim != 2:
        weight = weight.reshape(in_channels, out_channels)
    if list(weight.shape) == [in_channels, out_channels]:
        weight = _transpose_2d_tensor(weight)
    elif list(weight.shape) != [out_channels, in_channels]:
        weight = _transpose_2d_tensor(weight.reshape(in_channels, out_channels))

    weight = weight.reshape(out_channels, in_channels, 1, 1).astype("float32")
    bias = bias.reshape(out_channels).astype("float32")

    initializer_values[weight_name] = weight
    initializer_shapes[weight_name] = list(weight.shape)
    initializer_values[bias_name] = bias
    initializer_shapes[bias_name] = list(bias.shape)


def _recover_conv1x1_patterns(
    nodes: list[ParsedNode],
    initializer_shapes: dict[str, list[int]],
    initializer_values: dict[str, Any],
) -> list[ParsedNode]:
    producer_map, consumer_map = _build_maps(nodes)
    recovered_by_output: dict[str, ParsedNode] = {}
    skipped_outputs: set[str] = set()

    for node in nodes:
        if node.op_type != "Reshape" or not node.inputs or not node.outputs:
            continue

        add = producer_map.get(node.inputs[0])
        if add is None or add.op_type != "Add" or not add.outputs:
            continue

        add_consumers = consumer_map.get(add.outputs[0], [])
        if len(add_consumers) != 1:
            continue

        bias_name = next((name for name in add.inputs if name in initializer_values), "")
        matmul_output = next((name for name in add.inputs if name != bias_name), "")
        if not bias_name or not matmul_output:
            continue

        matmul = producer_map.get(matmul_output)
        if matmul is None or matmul.op_type != "MatMul" or not matmul.outputs:
            continue

        data_input = ""
        weight_name = ""
        for input_name in matmul.inputs:
            if input_name in initializer_values:
                weight_name = input_name
            else:
                data_input = input_name
        if not data_input or not weight_name:
            continue

        pre_reshape = producer_map.get(data_input)
        if pre_reshape is None or pre_reshape.op_type != "Reshape" or not pre_reshape.inputs or not pre_reshape.outputs:
            continue

        input_tensor = pre_reshape.inputs[0]
        input_shape = pre_reshape.input_shapes.get(input_tensor, [])
        output_tensor = node.outputs[0]
        output_shape = node.output_shapes.get(output_tensor, [])
        if len(input_shape) != 4 or len(output_shape) != 4:
            continue

        _normalize_weight_for_conv(
            weight_name,
            bias_name,
            input_shape,
            output_shape,
            initializer_shapes,
            initializer_values,
        )

        conv_name = _pick_logical_name(node.name, add.name, matmul.name, output_tensor)
        recovered_by_output[output_tensor] = ParsedNode(
            name=conv_name,
            op_type="Conv",
            inputs=[input_tensor, weight_name, bias_name],
            outputs=[output_tensor],
            attributes={
                "kernel_shape": [1, 1],
                "strides": [1, 1],
                "pads": [0, 0, 0, 0],
                "dilations": [1, 1],
                "group": 1,
            },
            input_shapes={
                input_tensor: input_shape,
                weight_name: initializer_shapes[weight_name],
                bias_name: initializer_shapes[bias_name],
            },
            output_shapes={output_tensor: output_shape},
        )
        skipped_outputs.update(
            {
                pre_reshape.outputs[0],
                matmul.outputs[0],
                add.outputs[0],
                node.outputs[0],
            }
        )

    recovered: list[ParsedNode] = []
    for node in nodes:
        primary_output = node.outputs[0] if node.outputs else ""
        if primary_output in recovered_by_output:
            recovered.append(recovered_by_output[primary_output])
            continue
        if primary_output and primary_output in skipped_outputs:
            continue
        recovered.append(node)

    return recovered


def _rename_graph_outputs(
    nodes: list[ParsedNode],
    output_values: list[str],
    output_names: list[str],
) -> tuple[list[str], dict[str, list[int | str]]]:
    producer_map, consumer_map = _build_maps(nodes)
    resolved_names: list[str] = []
    output_shapes: dict[str, list[int | str]] = {}

    for index, value_name in enumerate(output_values):
        producer = producer_map.get(value_name)
        fallback = producer.name if producer else value_name.lstrip("%")
        target_name = output_names[index] if index < len(output_names) and output_names[index] else fallback

        if producer and value_name in producer.outputs and not consumer_map.get(value_name):
            producer.outputs = [target_name if output == value_name else output for output in producer.outputs]
            if value_name in producer.output_shapes:
                producer.output_shapes[target_name] = producer.output_shapes.pop(value_name)
            value_name = target_name

        shape = producer.output_shapes.get(value_name, []) if producer else []
        resolved_names.append(target_name)
        output_shapes[target_name] = shape

    return resolved_names, output_shapes


def load_mlir_model(model_path: str) -> ParsedModel:
    text = Path(model_path).read_text(encoding="utf-8")

    input_match = _ENTRY_INPUT_RE.search(text)
    output_match = _ENTRY_OUTPUT_RE.search(text)
    input_names = [_strip_quotes(name) for name in _split_top_level(input_match.group("names"))] if input_match else []
    output_names_hint = [_strip_quotes(name) for name in _split_top_level(output_match.group("names"))] if output_match else []

    lines = text.splitlines()
    in_main_func = False
    nodes: list[ParsedNode] = []
    initializer_shapes: dict[str, list[int]] = {}
    initializer_values: dict[str, Any] = {}
    arg_aliases: dict[str, str] = {}
    input_shape: list[int | str] = []
    output_values: list[str] = []
    pending_func_header: list[str] = []
    function_input_names: list[str] = []
    function_output_names: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not in_main_func:
            if pending_func_header or stripped.startswith("func.func"):
                pending_func_header.append(stripped)
            if pending_func_header and stripped.endswith("{"):
                parsed_header = _parse_func_header(" ".join(pending_func_header))
                pending_func_header = []
                if not parsed_header:
                    continue
                in_main_func = True
                args, returns = parsed_header
                function_input_names = _signature_names(args)
                function_output_names = _signature_names(returns)
                for index, arg in enumerate(args):
                    arg_match = _ARG_RE.match(arg.strip())
                    if not arg_match:
                        continue
                    arg_name = arg_match.group("name")
                    logical_name = (
                        input_names[index]
                        if index < len(input_names)
                        else function_input_names[index]
                        if index < len(function_input_names) and function_input_names[index]
                        else arg_name.lstrip("%")
                    )
                    arg_aliases[arg_name] = logical_name
                    if index == 0:
                        input_shape = _shape_from_tensor_type(arg_match.group("type"))
                continue
            continue

        if stripped == "}":
            break

        return_match = _RETURN_RE.match(stripped)
        if return_match:
            output_values = [arg_aliases.get(value.strip(), value.strip()) for value in _split_top_level(return_match.group("values"))]
            continue

        const_match = _CONST_RE.match(stripped)
        if const_match:
            output_name = arg_aliases.get(const_match.group("output"), const_match.group("output"))
            value = _parse_constant_value(const_match.group("value"), const_match.group("type"))
            initializer_values[output_name] = value
            initializer_shapes[output_name] = list(value.shape)
            continue

        op_match = _GENERIC_OP_RE.match(stripped)
        if not op_match:
            continue

        outputs = [arg_aliases.get(output.strip(), output.strip()) for output in _split_top_level(op_match.group("outputs"))]
        inputs = [arg_aliases.get(name.strip(), name.strip()) for name in _split_top_level(op_match.group("inputs")) if name.strip()]
        attrs = _parse_attr_map(op_match.group("attrs1") or "")
        attrs.update(_parse_attr_map(op_match.group("attrs2") or ""))

        op_name = op_match.group("op").strip('"')
        op_type = op_name.split(".", 1)[1]
        if op_type == "MaxPoolSingleOut":
            op_type = "MaxPool"

        input_types = _parse_type_list(op_match.group("input_types"))
        output_types = _parse_type_list(op_match.group("output_types"))
        input_shapes = {name: input_types[index] if index < len(input_types) else [] for index, name in enumerate(inputs)}
        output_shapes = {name: output_types[index] if index < len(output_types) else [] for index, name in enumerate(outputs)}

        if op_type == "Pad" and len(inputs) > 1 and inputs[1] in initializer_values:
            attrs["pads"] = [int(value) for value in initializer_values[inputs[1]].reshape(-1).tolist()]

        node_name = _pick_logical_name(str(attrs.get("onnx_node_name", "")), outputs[0])
        nodes.append(
            ParsedNode(
                name=node_name,
                op_type=op_type,
                inputs=inputs,
                outputs=outputs,
                attributes=attrs,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
            )
        )

    nodes = _recover_conv1x1_patterns(nodes, initializer_shapes, initializer_values)
    if not output_names_hint:
        output_names_hint = [name for name in function_output_names if name]
    resolved_output_names, output_shapes = _rename_graph_outputs(nodes, output_values, output_names_hint)
    producer_map, consumer_map = _build_maps(nodes)

    if not nodes:
        if "func.func @main_graph(" in text and "memref<" in text and "onnx.EntryPoint" not in text:
            raise ValueError(
                "The MLIR file appears to be lowered memref/krnl MLIR, not ONNX-dialect MLIR. "
                "Use an ONNXIR file that still contains onnx.EntryPoint / onnx.Conv / onnx.MaxPool ops "
                "(for example from onnx-mlir --EmitONNXIR), then pass that file to --mlir."
            )
        raise ValueError(
            "No ONNX-dialect nodes were parsed from the MLIR file. "
            "Expected a file containing onnx.EntryPoint and onnx.* operations."
        )

    model_name = Path(model_path).stem.replace(".onnx", "")
    input_name = (
        input_names[0]
        if input_names
        else function_input_names[0]
        if function_input_names and function_input_names[0]
        else "input"
    )

    return ParsedModel(
        model_name=model_name,
        input_name=input_name,
        input_shape=input_shape,
        output_names=resolved_output_names,
        output_shapes=output_shapes,
        nodes=nodes,
        initializer_shapes=initializer_shapes,
        initializer_values=initializer_values,
        producer_map=producer_map,
        consumer_map=consumer_map,
    )
