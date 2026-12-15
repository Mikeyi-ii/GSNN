from __future__ import annotations

TEACHER_MEMORY_SYMBOL_ADDRS: dict[str, int] = {
    "G.d_data": 0x06411000,
    "G.layer1_conv_weight": 0x064D1000,
    "G.layer1_conv_bias": 0x064D1C00,
    "G.layer3_conv_weight": 0x064D1E00,
    "G.layer3_conv_bias": 0x064D9E00,
    "G.layer5_conv_weight": 0x064DA200,
    "G.layer5_conv_bias": 0x064FA200,
    "G.layer7_conv_weight": 0x064FAA00,
    "G.layer7_conv_bias": 0x0657AA00,
    "G.layer9_conv_weight": 0x0657BA00,
    "G.layer9_conv_bias": 0x0677BA00,
    "G.layer11_conv_weight": 0x0677DA00,
    "G.layer11_conv_bias": 0x06F7DA00,
    "G.layer12_conv_weight": 0x06F81A00,
    "G.layer12_conv_bias": 0x08F81A00,
    "G.layer13_conv_weight": 0x08F89A00,
    "G.layer13_conv_bias": 0x09089A00,
    "G.layer14_conv_weight": 0x0908BA00,
    "G.layer14_conv_bias": 0x0988BA00,
    "G.layer15_conv_weight": 0x0988FA00,
    "G.layer15_conv_bias": 0x0990F200,
    "G.layer18_conv_weight": 0x09921100,
    "G.layer18_conv_bias": 0x09941100,
    "G.layer21_conv_weight": 0x099A2100,
    "G.layer21_conv_bias": 0x09FA2100,
    "G.layer22_conv_weight": 0x09FA4100,
    "G.layer22_conv_bias": 0x09FE3D00,
    "G.d_layer2_maxpool": 0x0A000000,
    "G.d_layer4_maxpool": 0x0A080000,
    "G.d_layer6_maxpool": 0x0A0C0000,
    "G.d_layer8_maxpool": 0x0A0E0000,
    "G.d_layer10_maxpool": 0x0A0F0000,
    "G.d_layer11_conv": 0x0A0F8000,
    "G.d_layer12_conv": 0x0A108000,
    "G.d_layer13_conv": 0x0A128000,
    "G.d_layer14_conv": 0x0A130000,
    "G.d_layer15_conv": 0x0A140000,
    "G.d_layer19_upsample": 0x0A142580,
    "G.d_layer9_conv": 0x0A152580,
    "G.d_layer21_conv": 0x0A172580,
    "G.d_layer22_conv": 0x0A192580,
}

TEACHER_MEMORY_END_ADDR = 0x0A19CB80

# Board-visible initial values for the fixed yolo256 ABI.  These populate
# $g10..$g14 in the GNX initial section; they are not memory payload bytes.
FIXED_YOLO_DDR_METADATA: dict[str, int] = {
    "ddr_base": 0x00000000,
    "ddr_weight_offset": 0x00000000,
    "ddr_input_offset": 0x04000000,
    "ddr_input_num": 1,
    "ddr_temp_offset": 0x06800000,
    "ddr_output_offset": 0x0A000000,
    "ddr_output_num": 0,
}

# Internal packing names are intentionally short and IR-facing.  The vendor
# executable records the semantic names below in the GNX memory symbol table.
# Keeping the alias table explicit makes the fixed YOLO ABI auditable without
# copying any teacher payload bytes.
TEACHER_MEMORY_SYMBOL_NAMES: dict[str, str] = {
    "G.d_data": "G.d_data",
    "G.layer1_conv_weight": "G.wt_layer1_conv_relu_pooling",
    "G.layer1_conv_bias": "G.bias_layer1_conv_relu_pooling",
    "G.layer3_conv_weight": "G.wt_layer3_conv_relu_pooling",
    "G.layer3_conv_bias": "G.bias_layer3_conv_relu_pooling",
    "G.layer5_conv_weight": "G.wt_layer5_conv_relu_pooling",
    "G.layer5_conv_bias": "G.bias_layer5_conv_relu_pooling",
    "G.layer7_conv_weight": "G.wt_layer7_conv_relu_pooling",
    "G.layer7_conv_bias": "G.bias_layer7_conv_relu_pooling",
    "G.layer9_conv_weight": "G.wt_layer9_conv_relu",
    "G.layer9_conv_bias": "G.bias_layer9_conv_relu",
    "G.layer11_conv_weight": "G.wt_layer11_conv_relu",
    "G.layer11_conv_bias": "G.bias_layer11_conv_relu",
    "G.layer12_conv_weight": "G.wt_layer12_conv_relu",
    "G.layer12_conv_bias": "G.bias_layer12_conv_relu",
    "G.layer13_conv_weight": "G.wt_layer13_conv_relu",
    "G.layer13_conv_bias": "G.bias_layer13_conv_relu",
    "G.layer14_conv_weight": "G.wt_layer14_conv_relu",
    "G.layer14_conv_bias": "G.bias_layer14_conv_relu",
    "G.layer15_conv_weight": "G.wt_layer15_conv",
    "G.layer15_conv_bias": "G.bias_layer15_conv",
    "G.layer18_conv_weight": "G.wt_layer18_conv_relu_Upsample",
    "G.layer18_conv_bias": "G.bias_layer18_conv_relu_Upsample",
    "G.layer21_conv_weight": "G.wt_layer21_conv_relu",
    "G.layer21_conv_bias": "G.bias_layer21_conv_relu",
    "G.layer22_conv_weight": "G.wt_layer22_conv",
    "G.layer22_conv_bias": "G.bias_layer22_conv",
    "G.d_layer2_maxpool": "G.d_layer2_maxpool",
    "G.d_layer4_maxpool": "G.d_layer4_maxpool",
    "G.d_layer6_maxpool": "G.d_layer6_maxpool",
    "G.d_layer8_maxpool": "G.d_layer8_maxpool",
    "G.d_layer10_maxpool": "G.d_layer10_maxpool",
    "G.d_layer11_conv": "G.d_layer11_conv",
    "G.d_layer12_conv": "G.d_layer12_conv",
    "G.d_layer13_conv": "G.d_layer13_conv",
    "G.d_layer14_conv": "G.d_layer14_conv",
    "G.d_layer15_conv": "G.d_layer15_conv",
    "G.d_layer19_upsample": "G.d_layer19_upsample",
    "G.d_layer9_conv": "G.d_layer9_conv",
    "G.d_layer21_conv": "G.d_layer21_conv",
    "G.d_layer22_conv": "G.d_layer22_conv",
}


def teacher_memory_address(symbol: str) -> int | None:
    return TEACHER_MEMORY_SYMBOL_ADDRS.get(symbol)


def teacher_memory_symbols() -> list[tuple[int, str]]:
    """Return the fixed-YOLO memory symbol table in address order.

    Addresses describe the board ABI; payload bytes are still generated from
    the current lowered IR by the compiler and memory builder.
    """
    return sorted(
        (addr, TEACHER_MEMORY_SYMBOL_NAMES[name])
        for name, addr in TEACHER_MEMORY_SYMBOL_ADDRS.items()
    )
