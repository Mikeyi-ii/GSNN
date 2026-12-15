from pathlib import Path

from compiler.gsnn_ir import ConcatBlock, ConvBlock, NetworkIR, PoolBlock, TensorSpec, UpsampleBlock


def test_emit_gsnn_mlir_for_branch_concat():
    from tools.export_gsnn_ir_mlir import emit_network_ir_gsnn_mlir

    x = TensorSpec("x", [1, 64, 24, 78])
    s = TensorSpec("squeeze", [1, 16, 24, 78])
    e1 = TensorSpec("expand1", [1, 64, 24, 78])
    e3 = TensorSpec("expand3", [1, 64, 24, 78])
    out = TensorSpec("concat", [1, 128, 24, 78])
    network = NetworkIR(
        model_name="fire2",
        input_tensor=x,
        output_tensors=[out],
        blocks=[
            ConvBlock(
                kind="conv",
                name="squeeze",
                inputs=[x],
                outputs=[s],
                weight_shape=[16, 64, 1, 1],
                bias_shape=[16],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
                dilations=[1, 1],
                activation="relu",
            ),
            ConvBlock(
                kind="conv",
                name="expand1",
                inputs=[s],
                outputs=[e1],
                weight_shape=[64, 16, 1, 1],
                bias_shape=[64],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
                dilations=[1, 1],
                activation="relu",
            ),
            ConvBlock(
                kind="conv",
                name="expand3",
                inputs=[s],
                outputs=[e3],
                weight_shape=[64, 16, 3, 3],
                bias_shape=[64],
                kernel_shape=[3, 3],
                strides=[1, 1],
                pads=[1, 1, 1, 1],
                dilations=[1, 1],
                activation="relu",
            ),
            ConcatBlock(
                kind="concat",
                name="concat",
                inputs=[e1, e3],
                outputs=[out],
                axis=1,
            ),
        ],
    )

    text = emit_network_ir_gsnn_mlir(network)

    assert "func.func @main_graph" in text
    assert text.count("gsnn.conv2d") == 3
    assert "gsnn.concat" in text
    assert 'gsnn.block_name = "squeeze"' in text
    assert 'gsnn.weight_symbol = "G.squeeze_weight"' in text
    assert 'gsnn.bias_symbol = "G.squeeze_bias"' in text
    assert 'gsnn.original_block_name = "concat"' in text
    assert 'groups = 1 : i64' in text
    assert "tensor<16x64x1x1xf32>" in text
    assert "tensor<64x16x3x3xf32>" in text
    assert "return %" in text
    assert "onnx." not in text
def test_emit_gsnn_mlir_with_two_network_outputs():
    from tools.export_gsnn_ir_mlir import emit_network_ir_gsnn_mlir

    x = TensorSpec("x", [1, 1, 2, 2])
    y0 = TensorSpec("head0", [1, 1, 2, 2])
    y1 = TensorSpec("head1", [1, 1, 2, 2])
    network = NetworkIR(
        model_name="dual-head",
        input_tensor=x,
        output_tensors=[y0, y1],
        blocks=[
            ConvBlock(
                kind="conv",
                name="head0-conv",
                inputs=[x],
                outputs=[y0],
                weight_shape=[1, 1, 1, 1],
                bias_shape=[1],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
            ),
            ConvBlock(
                kind="conv",
                name="head1-conv",
                inputs=[x],
                outputs=[y1],
                weight_shape=[1, 1, 1, 1],
                bias_shape=[1],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
            ),
        ],
    )

    text = emit_network_ir_gsnn_mlir(network)

    assert "-> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)" in text
    assert "return %head0, %head1" in text
    assert "onnx." not in text


def test_emit_gsnn_mlir_for_pool_and_nearest_upsample():
    from tools.export_gsnn_ir_mlir import emit_network_ir_gsnn_mlir

    x = TensorSpec("x", [1, 1, 4, 4])
    conv_out = TensorSpec("conv", [1, 1, 4, 4])
    pooled = TensorSpec("pooled", [1, 1, 2, 2])
    upsampled = TensorSpec("upsampled", [1, 1, 4, 4])
    network = NetworkIR(
        model_name="pool-upsample",
        input_tensor=x,
        output_tensors=[upsampled],
        blocks=[
            ConvBlock(
                kind="conv",
                name="conv",
                inputs=[x],
                outputs=[conv_out],
                weight_shape=[1, 1, 1, 1],
                bias_shape=[1],
                kernel_shape=[1, 1],
                strides=[1, 1],
                pads=[0, 0, 0, 0],
            ),
            PoolBlock(
                kind="pool",
                name="pool",
                inputs=[conv_out],
                outputs=[pooled],
                pool_mode="max",
                kernel_shape=[2, 2],
                strides=[2, 2],
                pads=[0, 0, 0, 0],
            ),
            UpsampleBlock(
                kind="upsample",
                name="upsample",
                inputs=[pooled],
                outputs=[upsampled],
                mode="nearest",
            ),
        ],
    )

    text = emit_network_ir_gsnn_mlir(network)

    assert "gsnn.maxpool2d" in text
    assert "gsnn.resize_nearest_2x" in text
    assert "tensor<1x1x4x4xf32> -> tensor<1x1x2x2xf32>" in text
    assert "tensor<1x1x2x2xf32> -> tensor<1x1x4x4xf32>" in text
    assert "onnx." not in text


def test_emit_gsnn_mlir_decomposes_fused_conv_pool_for_target_planning():
    from tools.export_gsnn_ir_mlir import emit_network_ir_gsnn_mlir

    x = TensorSpec("x", [1, 1, 4, 4])
    pooled = TensorSpec("layer2-maxpool", [1, 1, 2, 2])
    network = NetworkIR(
        model_name="fused-conv-pool",
        input_tensor=x,
        output_tensors=[pooled],
        blocks=[
            ConvBlock(
                kind="conv",
                name="layer1-conv",
                inputs=[x],
                outputs=[pooled],
                weight_shape=[1, 1, 3, 3],
                bias_shape=[1],
                kernel_shape=[3, 3],
                strides=[1, 1],
                pads=[1, 1, 1, 1],
                activation="relu",
                fused_pool="layer2-maxpool",
                pool_kernel_shape=[2, 2],
                pool_strides=[2, 2],
                pool_pads=[0, 0, 0, 0],
            )
        ],
    )

    text = emit_network_ir_gsnn_mlir(network)

    assert text.count("gsnn.conv2d") == 1
    assert text.count("gsnn.maxpool2d") == 1
    assert "gsnn.conv2d" in text
    assert "tensor<1x1x4x4xf32>, tensor<1x1x3x3xf32>, tensor<1xf32> -> tensor<1x1x4x4xf32>" in text
    assert "gsnn.maxpool2d %layer2_maxpool__prepool" in text
    assert "tensor<1x1x4x4xf32> -> tensor<1x1x2x2xf32>" in text
    assert "return %layer2_maxpool" in text


def test_emit_complete_yolo256_manifest_with_two_heads():
    from compiler.frontend_manifest import load_network_ir_json
    from tools.export_gsnn_ir_mlir import emit_network_ir_gsnn_mlir

    manifest = Path(r"E:\biye\build\manifest_gsnn.json")
    network = load_network_ir_json(str(manifest))
    text = emit_network_ir_gsnn_mlir(network)

    assert len(network.blocks) == 21
    assert [tensor.name for tensor in network.output_tensors] == [
        "layer15-conv",
        "layer22-conv",
    ]
    assert [tensor.shape for tensor in network.output_tensors] == [
        [1, 18, 8, 8],
        [1, 18, 16, 16],
    ]
    assert text.count("gsnn.conv2d") == 13
    assert text.count("gsnn.maxpool2d") == 7
    assert text.count("gsnn.resize_nearest_2x") == 1
    assert text.count("gsnn.concat") == 1
    assert (
        "return %layer15_conv, %layer22_conv : "
        "tensor<1x18x8x8xf32>, tensor<1x18x16x16xf32>"
    ) in text
    assert "onnx." not in text
