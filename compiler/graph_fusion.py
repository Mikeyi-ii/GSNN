from __future__ import annotations

import os
from typing import Iterable

from compiler.frontend_onnx import ParsedModel, ParsedNode
from compiler.gsnn_ir import ConcatBlock, ConvBlock, EltwiseBlock, NetworkIR, PoolBlock, TensorSpec, UpsampleBlock


def _tensor(name: str, shape: list[int | str]) -> TensorSpec:
    return TensorSpec(name=name, shape=shape)


def _next_single_consumer(model: ParsedModel, tensor_name: str) -> ParsedNode | None:
    consumers = model.consumer_map.get(tensor_name, [])
    if len(consumers) != 1:
        return None
    return consumers[0]


def _collect_notes(attrs: dict[str, object]) -> list[str]:
    notes: list[str] = []
    if attrs:
        notes.append("attrs=" + str(attrs))
    return notes


def _disable_conv0_pool_fusion() -> bool:
    value = os.getenv("GSNN_DISABLE_CONV0_POOL_FUSION", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def fuse_model(model: ParsedModel) -> NetworkIR:
    blocks = []
    skipped: set[str] = set()

    for node in model.nodes:
        if node.name in skipped:
            continue

        if node.op_type == "Conv":
            output_name = node.outputs[0]
            source_nodes = [node.name]
            fused_bn = False
            activation = None
            fused_pool = None
            pool_kernel_shape: list[int] = []
            pool_strides: list[int] = []
            pool_pads: list[int] = []
            notes = []

            next_node = _next_single_consumer(model, output_name)
            if next_node and next_node.op_type == "BatchNormalization":
                fused_bn = True
                skipped.add(next_node.name)
                source_nodes.append(next_node.name)
                output_name = next_node.outputs[0]
                notes.append(f"fuse_bn={next_node.name}")
                next_node = _next_single_consumer(model, output_name)

            if next_node and next_node.op_type == "Relu":
                activation = "relu"
                skipped.add(next_node.name)
                source_nodes.append(next_node.name)
                output_name = next_node.outputs[0]
                notes.append(f"activation={next_node.name}")
                next_node = _next_single_consumer(model, output_name)

            # The legacy GSNN "conv0" path fuses the very first 3x3+ReLU block
            # with the following 2x2 max-pool stage, so we preserve that option
            # explicitly in the IR instead of pretending they are always separate.
            if (
                not _disable_conv0_pool_fusion()
                and next_node
                and next_node.op_type == "MaxPool"
                and node.attributes.get("kernel_shape", []) == [3, 3]
                and next_node.attributes.get("kernel_shape", []) == [2, 2]
                and next_node.attributes.get("strides", []) == [2, 2]
            ):
                fused_pool = next_node.name
                pool_kernel_shape = next_node.attributes.get("kernel_shape", [])
                pool_strides = next_node.attributes.get("strides", [])
                pool_pads = next_node.attributes.get("pads", [])
                skipped.add(next_node.name)
                source_nodes.append(next_node.name)
                output_name = next_node.outputs[0]
                notes.append(f"fused_pool={next_node.name}")

            block = ConvBlock(
                kind="conv",
                name=node.name,
                inputs=[_tensor(node.inputs[0], node.input_shapes.get(node.inputs[0], []))],
                outputs=[_tensor(output_name, model.producer_map[output_name].output_shapes.get(output_name, []))],
                source_nodes=source_nodes,
                notes=notes,
                weight_name=node.inputs[1],
                weight_shape=model.initializer_shapes.get(node.inputs[1], []),
                bias_name=node.inputs[2] if len(node.inputs) > 2 else None,
                bias_shape=model.initializer_shapes.get(node.inputs[2], []) if len(node.inputs) > 2 else None,
                kernel_shape=node.attributes.get("kernel_shape", []),
                strides=node.attributes.get("strides", [1, 1]),
                pads=node.attributes.get("pads", [0, 0, 0, 0]),
                dilations=node.attributes.get("dilations", [1, 1]),
                groups=node.attributes.get("group", 1),
                fused_bn=fused_bn,
                activation=activation,
                fused_pool=fused_pool,
                pool_kernel_shape=pool_kernel_shape,
                pool_strides=pool_strides,
                pool_pads=pool_pads,
            )
            blocks.append(block)
            continue

        if node.op_type == "Pad":
            next_node = _next_single_consumer(model, node.outputs[0])
            if not next_node or next_node.op_type != "MaxPool":
                continue
            skipped.add(next_node.name)
            pool = PoolBlock(
                kind="pool",
                name=next_node.name,
                inputs=[_tensor(node.inputs[0], node.input_shapes.get(node.inputs[0], []))],
                outputs=[_tensor(next_node.outputs[0], next_node.output_shapes.get(next_node.outputs[0], []))],
                source_nodes=[node.name, next_node.name],
                notes=_collect_notes(node.attributes),
                pool_mode="max",
                kernel_shape=next_node.attributes.get("kernel_shape", []),
                strides=next_node.attributes.get("strides", []),
                pads=node.attributes.get("pads", []) or next_node.attributes.get("pads", []),
                ceil_mode=next_node.attributes.get("ceil_mode", 0),
                fused_pad=True,
            )
            blocks.append(pool)
            continue

        if node.op_type == "MaxPool":
            pool = PoolBlock(
                kind="pool",
                name=node.name,
                inputs=[_tensor(node.inputs[0], node.input_shapes.get(node.inputs[0], []))],
                outputs=[_tensor(node.outputs[0], node.output_shapes.get(node.outputs[0], []))],
                source_nodes=[node.name],
                notes=_collect_notes(node.attributes),
                pool_mode="max",
                kernel_shape=node.attributes.get("kernel_shape", []),
                strides=node.attributes.get("strides", []),
                pads=node.attributes.get("pads", []),
                ceil_mode=node.attributes.get("ceil_mode", 0),
                fused_pad=False,
            )
            blocks.append(pool)
            continue

        if node.op_type == "Resize":
            scales: list[float] = []
            scale_name = node.inputs[2] if len(node.inputs) > 2 else ""
            if scale_name in model.initializer_values:
                raw = model.initializer_values[scale_name].reshape(-1).tolist()
                scales = [float(value) for value in raw]

            block = UpsampleBlock(
                kind="upsample",
                name=node.name,
                inputs=[_tensor(node.inputs[0], node.input_shapes.get(node.inputs[0], []))],
                outputs=[_tensor(node.outputs[0], node.output_shapes.get(node.outputs[0], []))],
                source_nodes=[node.name],
                notes=[],
                mode=node.attributes.get("mode", "nearest"),
                coordinate_transformation_mode=node.attributes.get("coordinate_transformation_mode", ""),
                nearest_mode=node.attributes.get("nearest_mode", ""),
                scales=scales,
            )
            blocks.append(block)
            continue

        if node.op_type == "Concat":
            block = ConcatBlock(
                kind="concat",
                name=node.name,
                inputs=[_tensor(name, node.input_shapes.get(name, [])) for name in node.inputs],
                outputs=[_tensor(node.outputs[0], node.output_shapes.get(node.outputs[0], []))],
                source_nodes=[node.name],
                notes=[],
                axis=node.attributes.get("axis", 1),
            )
            blocks.append(block)
            continue

        if node.op_type == "Add":
            block = EltwiseBlock(
                kind="eltwise",
                name=node.name,
                inputs=[_tensor(name, node.input_shapes.get(name, [])) for name in node.inputs],
                outputs=[_tensor(node.outputs[0], node.output_shapes.get(node.outputs[0], []))],
                source_nodes=[node.name],
                notes=[],
                operation="sum",
            )
            blocks.append(block)
            continue

    output_tensors = [_tensor(name, model.output_shapes[name]) for name in model.output_names]
    input_tensor = _tensor(model.input_name, model.input_shape)
    metadata = {
        "source_model": model.model_name,
        "fusion_rules": [
            "Conv+BatchNormalization+Relu -> ConvBlock",
            "Pad+MaxPool -> PoolBlock",
            "Resize -> UpsampleBlock",
            "Concat -> ConcatBlock",
            "Add -> EltwiseBlock",
        ],
    }
    return NetworkIR(
        model_name=model.model_name,
        input_tensor=input_tensor,
        output_tensors=output_tensors,
        blocks=blocks,
        metadata=metadata,
    )
