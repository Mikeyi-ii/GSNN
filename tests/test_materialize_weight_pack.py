from pathlib import Path

from compiler.frontend_onnx import ParsedModel
from compiler.gsnn_ir import ConvBlock, NetworkIR, TensorSpec
from compiler.materialize_weights import materialize_conv_parameters


def _single_conv_network() -> tuple[ParsedModel, NetworkIR]:
    parsed = ParsedModel(
        model_name="pack_weights",
        input_name="input",
        input_shape=[1, 16, 8, 8],
        output_names=["output"],
        output_shapes={"output": [1, 16, 8, 8]},
        nodes=[],
        initializer_shapes={
            "weight": [16, 16, 1, 1],
            "bias": [16],
        },
        initializer_values={
            "weight": list(range(16 * 16)),
            "bias": [0.0] * 16,
        },
    )
    block = ConvBlock(
        kind="conv",
        name="conv",
        inputs=[TensorSpec(name="input", shape=[1, 16, 8, 8])],
        outputs=[TensorSpec(name="output", shape=[1, 16, 8, 8])],
        weight_name="weight",
        weight_shape=[16, 16, 1, 1],
        bias_name="bias",
        bias_shape=[16],
        kernel_shape=[1, 1],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
    )
    network = NetworkIR(
        model_name="pack_weights",
        input_tensor=TensorSpec(name="input", shape=[1, 16, 8, 8]),
        output_tensors=[TensorSpec(name="output", shape=[1, 16, 8, 8])],
        blocks=[block],
    )
    return parsed, network


def test_onnx_conv_materialization_packs_weights_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("GSNN_MLIR_WEIGHT_PACK", raising=False)
    parsed, network = _single_conv_network()

    materialized = materialize_conv_parameters(parsed, network, str(tmp_path / "artifacts"))

    block = materialized.blocks[0]
    assert "weight_pack=none" not in block.notes
    assert Path(block.materialized_weight_path).is_file()


def test_weight_pack_can_only_be_disabled_explicitly(tmp_path, monkeypatch):
    monkeypatch.setenv("GSNN_MLIR_WEIGHT_PACK", "0")
    parsed, network = _single_conv_network()

    materialized = materialize_conv_parameters(parsed, network, str(tmp_path / "artifacts"))

    assert "weight_pack=none" in materialized.blocks[0].notes