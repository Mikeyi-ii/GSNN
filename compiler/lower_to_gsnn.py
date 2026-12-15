from __future__ import annotations

from compiler.gsnn_ir import ConcatBlock, ConvBlock, EltwiseBlock, LoweredOp, LoweredProgram, NetworkIR, PoolBlock, UpsampleBlock
from compiler.tensor_layout import assign_layout


def _lower_conv(block: ConvBlock) -> LoweredOp:
    input_channels = int(block.inputs[0].shape[1]) if len(block.inputs[0].shape) > 1 and isinstance(block.inputs[0].shape[1], int) else 0
    output_channels = int(block.outputs[0].shape[1]) if len(block.outputs[0].shape) > 1 and isinstance(block.outputs[0].shape[1], int) else 0
    is_depthwise = block.groups > 1 and block.groups == input_channels and output_channels == block.groups

    if is_depthwise and block.kernel_shape == [3, 3] and block.activation == "relu":
        template = "depthwise3x3_bn_relu"
    elif block.groups > 1:
        template = "group_conv_generic"
    elif block.kernel_shape == [3, 3] and block.activation == "relu" and block.fused_pool == "layer2-maxpool":
        template = "conv3x3_bn_relu_pool2x2"
    elif block.kernel_shape == [3, 3] and block.activation == "relu":
        template = "conv3x3_bn_relu"
    elif block.kernel_shape == [1, 1] and block.activation == "relu":
        template = "conv1x1_bn_relu"
    elif block.kernel_shape == [1, 1] and block.bias_name:
        template = "conv1x1_bias"
    else:
        template = "conv_generic"
    return LoweredOp(
        block_name=block.name,
        block_kind=block.kind,
        template_name=template,
        engine_plan=["input", "filter", "post", "output"],
        notes=block.notes + ([f"groups={block.groups}"] if block.groups > 1 else []),
    )


def _lower_pool(block: PoolBlock) -> LoweredOp:
    if block.global_pooling and block.pool_mode == "avg":
        template = "avgpool_global"
    elif block.global_pooling:
        template = "pool_global_generic"
    elif block.pool_mode == "avg":
        template = "avgpool_generic"
    elif block.kernel_shape == [2, 2] and block.strides == [2, 2]:
        template = "maxpool2x2"
    elif block.kernel_shape == [1, 1] and block.strides == [1, 1]:
        template = "pool1x1_passthrough"
    else:
        template = "maxpool_generic"
    return LoweredOp(
        block_name=block.name,
        block_kind=block.kind,
        template_name=template,
        engine_plan=["post"],
        notes=block.notes + ([f"global_pooling={block.global_pooling}"] if block.global_pooling else []),
    )


def _lower_upsample(block: UpsampleBlock) -> LoweredOp:
    template = "upsample_nearest_x2" if block.scales == [1.0, 1.0, 2.0, 2.0] else "upsample_generic"
    return LoweredOp(
        block_name=block.name,
        block_kind=block.kind,
        template_name=template,
        engine_plan=["post", "output"],
        notes=[
            f"mode={block.mode}",
            f"coordinate_transformation_mode={block.coordinate_transformation_mode}",
            f"nearest_mode={block.nearest_mode}",
        ],
    )


def _lower_concat(block: ConcatBlock) -> LoweredOp:
    return LoweredOp(
        block_name=block.name,
        block_kind=block.kind,
        template_name="concat_channels",
        engine_plan=["output"],
        notes=[f"axis={block.axis}"],
    )


def _lower_eltwise(block: EltwiseBlock) -> LoweredOp:
    template = "eltwise_add" if block.operation == "sum" else "eltwise_generic"
    return LoweredOp(
        block_name=block.name,
        block_kind=block.kind,
        template_name=template,
        engine_plan=["post", "output"],
        notes=[f"operation={block.operation}"],
    )


def lower_network(network: NetworkIR) -> LoweredProgram:
    layout = assign_layout(network)
    lowered_ops: list[LoweredOp] = []

    for block in network.blocks:
        if isinstance(block, ConvBlock):
            lowered_ops.append(_lower_conv(block))
        elif isinstance(block, PoolBlock):
            lowered_ops.append(_lower_pool(block))
        elif isinstance(block, UpsampleBlock):
            lowered_ops.append(_lower_upsample(block))
        elif isinstance(block, ConcatBlock):
            lowered_ops.append(_lower_concat(block))
        elif isinstance(block, EltwiseBlock):
            lowered_ops.append(_lower_eltwise(block))

    metadata = dict(network.metadata)
    metadata.update(
        {
            "supported_block_kinds": ["conv", "pool", "upsample", "concat", "eltwise"],
            "output_heads": [tensor.name for tensor in network.output_tensors],
        }
    )
    return LoweredProgram(
        model_name=network.model_name,
        input_tensor=network.input_tensor,
        output_tensors=network.output_tensors,
        blocks=network.blocks,
        layout=layout,
        lowered_ops=lowered_ops,
        metadata=metadata,
    )
