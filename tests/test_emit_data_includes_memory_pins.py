from pathlib import Path

from compiler.emit_gsnn_data import emit_data_includes, emit_data_includes_with_metadata
from compiler.gsnn_ir import ConvBlock, LoweredOp, LoweredProgram, TensorSpec


def _single_conv_program() -> LoweredProgram:
    source = TensorSpec(name="input", shape=[1, 16, 16, 16], address=0x00A00000)
    output = TensorSpec(name="output", shape=[1, 16, 16, 16], address=0x00800000)
    conv = ConvBlock(
        kind="conv",
        name="conv",
        inputs=[source],
        outputs=[output],
        weight_shape=[16, 16, 1, 1],
        bias_shape=[16],
        kernel_shape=[1, 1],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        activation="relu",
    )
    return LoweredProgram(
        model_name="memory-pin-test",
        input_tensor=source,
        output_tensors=[output],
        blocks=[conv],
        layout=[],
        lowered_ops=[
            LoweredOp(
                block_name="conv",
                block_kind="conv",
                template_name="conv1x1_bn_relu",
                engine_plan=["input", "filter", "post", "output"],
            )
        ],
    )


def test_weight_bundle_pins_memory_with_absolute_offsets(tmp_path: Path) -> None:
    emit_data_includes(_single_conv_program(), str(tmp_path))
    text = (tmp_path / "weights_bundle.s").read_text(encoding="utf-8")
    assert ".balign" not in text
    assert ".= 0x00000000" in text
    assert ".= 0x00000200" in text


def test_weight_bundle_reports_aligned_constant_memory_end(tmp_path: Path) -> None:
    written, constant_memory_end = emit_data_includes_with_metadata(
        _single_conv_program(), str(tmp_path)
    )

    assert Path(written[-1]).name == "weights_bundle.s"
    assert constant_memory_end == 0x00000220
    assert constant_memory_end % 32 == 0


def test_weight_bundle_packs_conv_bias_for_legacy_input_abi(tmp_path: Path) -> None:
    bias_path = tmp_path / "bias.f32bin"
    bias_path.write_bytes(b"".join(__import__("struct").pack("<f", float(i)) for i in range(16)))
    program = _single_conv_program()
    program.blocks[0].materialized_bias_path = str(bias_path)

    emit_data_includes(program, str(tmp_path))
    text = (tmp_path / "weights_bundle.s").read_text(encoding="utf-8")
    bias_table = text.split("G.conv_bias:", 1)[1].split("\n\n", 1)[0]
    assert bias_table.count(".hword ") == 128
    lines = [line for line in bias_table.splitlines() if line.startswith(".hword")]
    assert lines[:8] == [".hword 0x0000"] * 8
    assert lines[8:16] == [".hword 0x3C00"] * 8
