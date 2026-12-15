from __future__ import annotations

from compiler.teacher_layout import TEACHER_MEMORY_END_ADDR, teacher_memory_symbols


EXPECTED = [
    (0x06411000, "G.d_data"),
    (0x064D1000, "G.wt_layer1_conv_relu_pooling"),
    (0x064D1C00, "G.bias_layer1_conv_relu_pooling"),
    (0x064D1E00, "G.wt_layer3_conv_relu_pooling"),
    (0x064D9E00, "G.bias_layer3_conv_relu_pooling"),
    (0x064DA200, "G.wt_layer5_conv_relu_pooling"),
    (0x064FA200, "G.bias_layer5_conv_relu_pooling"),
    (0x064FAA00, "G.wt_layer7_conv_relu_pooling"),
    (0x0657AA00, "G.bias_layer7_conv_relu_pooling"),
    (0x0657BA00, "G.wt_layer9_conv_relu"),
    (0x0677BA00, "G.bias_layer9_conv_relu"),
    (0x0677DA00, "G.wt_layer11_conv_relu"),
    (0x06F7DA00, "G.bias_layer11_conv_relu"),
    (0x06F81A00, "G.wt_layer12_conv_relu"),
    (0x08F81A00, "G.bias_layer12_conv_relu"),
    (0x08F89A00, "G.wt_layer13_conv_relu"),
    (0x09089A00, "G.bias_layer13_conv_relu"),
    (0x0908BA00, "G.wt_layer14_conv_relu"),
    (0x0988BA00, "G.bias_layer14_conv_relu"),
    (0x0988FA00, "G.wt_layer15_conv"),
    (0x0990F200, "G.bias_layer15_conv"),
    (0x09921100, "G.wt_layer18_conv_relu_Upsample"),
    (0x09941100, "G.bias_layer18_conv_relu_Upsample"),
    (0x099A2100, "G.wt_layer21_conv_relu"),
    (0x09FA2100, "G.bias_layer21_conv_relu"),
    (0x09FA4100, "G.wt_layer22_conv"),
    (0x09FE3D00, "G.bias_layer22_conv"),
    (0x0A000000, "G.d_layer2_maxpool"),
    (0x0A080000, "G.d_layer4_maxpool"),
    (0x0A0C0000, "G.d_layer6_maxpool"),
    (0x0A0E0000, "G.d_layer8_maxpool"),
    (0x0A0F0000, "G.d_layer10_maxpool"),
    (0x0A0F8000, "G.d_layer11_conv"),
    (0x0A108000, "G.d_layer12_conv"),
    (0x0A128000, "G.d_layer13_conv"),
    (0x0A130000, "G.d_layer14_conv"),
    (0x0A140000, "G.d_layer15_conv"),
    (0x0A142580, "G.d_layer19_upsample"),
    (0x0A152580, "G.d_layer9_conv"),
    (0x0A172580, "G.d_layer21_conv"),
    (0x0A192580, "G.d_layer22_conv"),
]


def test_fixed_yolo_memory_symbol_contract_is_exact_and_sorted():
    symbols = teacher_memory_symbols()

    assert symbols == EXPECTED
    assert len(symbols) == 41
    assert len({name for _, name in symbols}) == len(symbols)
    assert len({addr for addr, _ in symbols}) == len(symbols)
    assert all(0x06411000 <= addr < TEACHER_MEMORY_END_ADDR for addr, _ in symbols)
