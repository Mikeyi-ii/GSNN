from compiler.frontend_onnx import ParsedModel, ParsedNode
from compiler.graph_fusion import fuse_model


def test_fuse_model_normalizes_onnx_conv_default_geometry():
    conv = ParsedNode(
        name="conv",
        op_type="Conv",
        inputs=["x", "weight", "bias"],
        outputs=["y"],
        attributes={"kernel_shape": [1, 1]},
        input_shapes={
            "x": [1, 16, 16, 16],
            "weight": [16, 16, 1, 1],
            "bias": [16],
        },
        output_shapes={"y": [1, 16, 16, 16]},
    )
    model = ParsedModel(
        model_name="default_geometry",
        input_name="x",
        input_shape=[1, 16, 16, 16],
        output_names=["y"],
        output_shapes={"y": [1, 16, 16, 16]},
        nodes=[conv],
        initializer_shapes={
            "weight": [16, 16, 1, 1],
            "bias": [16],
        },
        producer_map={"y": conv},
        consumer_map={},
    )

    fused = fuse_model(model)

    assert len(fused.blocks) == 1
    block = fused.blocks[0]
    assert block.strides == [1, 1]
    assert block.dilations == [1, 1]
    assert block.pads == [0, 0, 0, 0]
