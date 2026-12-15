from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedNode:
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    attributes: dict[str, Any]
    input_shapes: dict[str, list[int | str]]
    output_shapes: dict[str, list[int | str]]


@dataclass
class ParsedModel:
    model_name: str
    input_name: str
    input_shape: list[int | str]
    output_names: list[str]
    output_shapes: dict[str, list[int | str]]
    nodes: list[ParsedNode]
    initializer_shapes: dict[str, list[int]]
    initializer_values: dict[str, Any] = field(default_factory=dict)
    producer_map: dict[str, ParsedNode] = field(default_factory=dict)
    consumer_map: dict[str, list[ParsedNode]] = field(default_factory=dict)

    def get_node(self, name: str) -> ParsedNode:
        for node in self.nodes:
            if node.name == name:
                return node
        raise KeyError(name)


def _import_onnx():
    import onnx  # type: ignore
    from onnx import numpy_helper, shape_inference  # type: ignore

    return onnx, numpy_helper, shape_inference


def _shape_from_value(value: Any) -> list[int | str]:
    tensor_type = value.type.tensor_type
    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_value:
            dims.append(dim.dim_value)
        elif dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return dims


def _attribute_value(attr: Any) -> Any:
    populated = {descriptor.name for descriptor, _ in attr.ListFields()}
    if "i" in populated:
        return attr.i
    if "f" in populated:
        return attr.f
    if "s" in populated:
        return attr.s.decode() if isinstance(attr.s, bytes) else attr.s
    if "ints" in populated:
        return list(attr.ints)
    if "floats" in populated:
        return list(attr.floats)
    if "strings" in populated:
        return [x.decode() if isinstance(x, bytes) else x for x in attr.strings]
    return None


def load_onnx_model(model_path: str, load_values: bool = True) -> ParsedModel:
    onnx, numpy_helper, shape_inference = _import_onnx()

    model = onnx.load(model_path)
    model = shape_inference.infer_shapes(model, strict_mode=True)

    value_shapes: dict[str, list[int | str]] = {}
    for value in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        value_shapes[value.name] = _shape_from_value(value)

    initializer_shapes: dict[str, list[int]] = {}
    initializer_values: dict[str, Any] = {}
    for init in model.graph.initializer:
        array = numpy_helper.to_array(init)
        initializer_shapes[init.name] = list(array.shape)
        if load_values:
            initializer_values[init.name] = array

    real_inputs = [value for value in model.graph.input if value.name not in initializer_shapes]
    if len(real_inputs) != 1:
        raise ValueError(f"Expected exactly one real input, found {len(real_inputs)}")

    nodes: list[ParsedNode] = []
    producer_map: dict[str, ParsedNode] = {}
    consumer_map: dict[str, list[ParsedNode]] = {}
    for node in model.graph.node:
        parsed = ParsedNode(
            name=node.name or node.output[0],
            op_type=node.op_type,
            inputs=list(node.input),
            outputs=list(node.output),
            attributes={attr.name: _attribute_value(attr) for attr in node.attribute},
            input_shapes={name: value_shapes.get(name, initializer_shapes.get(name, [])) for name in node.input},
            output_shapes={name: value_shapes.get(name, []) for name in node.output},
        )
        nodes.append(parsed)
        for output in parsed.outputs:
            producer_map[output] = parsed
        for input_name in parsed.inputs:
            consumer_map.setdefault(input_name, []).append(parsed)

    model_name = model.graph.name or model_path.rsplit("/", 1)[-1]
    output_names = [value.name for value in model.graph.output]
    output_shapes = {value.name: value_shapes.get(value.name, []) for value in model.graph.output}

    return ParsedModel(
        model_name=model_name,
        input_name=real_inputs[0].name,
        input_shape=value_shapes[real_inputs[0].name],
        output_names=output_names,
        output_shapes=output_shapes,
        nodes=nodes,
        initializer_shapes=initializer_shapes,
        initializer_values=initializer_values,
        producer_map=producer_map,
        consumer_map=consumer_map,
    )
