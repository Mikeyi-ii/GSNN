from compiler.emit_asm import emit_asm
from compiler.gsnn_ir import LoweredProgram, TensorSpec
from compiler.teacher_layout import FIXED_YOLO_DDR_METADATA


def test_loaded_image_starts_in_stopped_state():
    program = LoweredProgram(
        model_name="boot_contract",
        input_tensor=TensorSpec("input", [1, 1, 1, 1]),
        output_tensors=[TensorSpec("output", [1, 1, 1, 1])],
        blocks=[],
        layout=[],
        lowered_ops=[],
        metadata={},
    )
    assembly = emit_asm(program)
    assert ".initial $ctl,0xfc" in assembly
    assert ".initial $ctl,0xf1" not in assembly


def test_fixed_yolo_board_ddr_metadata_matches_initial_contract():
    assert FIXED_YOLO_DDR_METADATA == {
        "ddr_base": 0x00000000,
        "ddr_weight_offset": 0x00000000,
        "ddr_input_offset": 0x04000000,
        "ddr_input_num": 1,
        "ddr_temp_offset": 0x06800000,
        "ddr_output_offset": 0x0A000000,
        "ddr_output_num": 0,
    }
