from __future__ import annotations

import argparse
import re
from pathlib import Path


def attrs(line: str) -> dict[str, int | str]:
    values: dict[str, int | str] = {}
    for name, value in re.findall(r"gsnn\.([a-z_]+) = (\"[^\"]*\"|\d+)", line):
        values[name] = value.strip('"') if value.startswith('"') else int(value)
    return values


def word_value(token: str) -> int:
    token = token.strip()
    if token.startswith("bank_"):
        return int(token[-1], 16) * 0x4000
    return int(token, 0)


def table_words(text: str, label: str, width: int = 16) -> list[str]:
    body = text.split(label + ":", 1)[1]
    ends = [position for position in (body.find(".balign"), body.find("\n.text")) if position >= 0]
    if ends:
        body = body[: min(ends)]
    words = re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)
    if len(words) > width:
        raise AssertionError(f"{label}: {len(words)} words exceeds table width {width}")
    return words + ["0"] * (width - len(words))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("assembly", type=Path)
    args = parser.parse_args()

    pipeline = args.pipeline.read_text(encoding="utf-8")
    conv_line = next(line for line in pipeline.splitlines() if "gsnnisa.conv" in line)
    conv_attrs = attrs(conv_line)
    assert conv_attrs["template_name"] == "conv3x3_bn_relu_pool2x2"
    assert conv_attrs["core_h"] == 128
    assert conv_attrs["core_w"] == 128
    assert conv_attrs["patch_h"] == 256
    assert conv_attrs["patch_w"] == 256
    output_addr = int(conv_attrs["address"])
    input_addr = 0x00A00000

    text = args.assembly.read_text(encoding="utf-8")
    required = [
        "# resource: i_conv0_s1_d_ss_w_b.s",
        "# resource: f_conv0_s1_ss_w_K3x3_b.s",
        "# resource: post_main_relu_pool_max_ss_s1.s",
        "# resource: output_main_conv0_s1.s",
        "L.f_input_conv0_s1_d_ss_w_b_be:",
        "L.f_conv0_s1_w_K3x3_b_be:",
        "L.f_post_main_relu_pool_max_ss_s1_be:",
        "L.f_output_main_conv0_s1_be:",
    ]
    for marker in required:
        assert marker in text, marker
    for marker in (
        "# resource: i_pp_d_w_b.s",
        "# resource: f_glb_ps_K3x3_pp_s1_b.s",
        "# resource: post_main_relu_pool_max.s",
        "# resource: output_main.s",
    ):
        assert marker not in text, marker

    input_table = table_words(text, "L.first_conv_spatial_tile_00_input_table")
    filter_table = table_words(text, "L.first_conv_spatial_tile_00_filter_table")
    post_table = table_words(text, "L.first_conv_spatial_tile_00_post_table")
    output_table = table_words(text, "L.first_conv_spatial_tile_00_output_table")

    assert len(input_table) == 16
    assert word_value(input_table[0]) == 3
    assert input_table[1] == "G.first_conv_weight"
    assert word_value(input_table[2]) == 0x00000
    assert word_value(input_table[3]) == input_addr
    assert word_value(input_table[4]) == 0x04000
    assert word_value(input_table[5]) == 0x270F
    assert word_value(input_table[6]) == 15
    assert word_value(input_table[7]) == 0x080F
    assert word_value(input_table[8]) == 16
    assert input_table[9] == "G.first_conv_bias"
    assert word_value(input_table[10]) == 0x3C000
    assert word_value(input_table[11]) == 256
    assert word_value(input_table[12]) == 131072
    assert word_value(input_table[13]) == 1
    assert word_value(input_table[14]) == 0
    assert word_value(input_table[15]) == 0

    assert len(filter_table) == 16
    assert word_value(filter_table[0]) == 3
    assert word_value(filter_table[1]) == 16
    assert word_value(filter_table[2]) == 0x00000
    assert word_value(filter_table[3]) == 0x04000
    assert word_value(filter_table[4]) == 0x270F
    assert word_value(filter_table[5]) == 512
    assert word_value(filter_table[6]) == 0x1C000
    assert word_value(filter_table[7]) == 0x270F
    assert word_value(filter_table[8]) == 0x270F
    assert word_value(filter_table[9]) == 0x3C000
    assert word_value(filter_table[10]) == 512
    assert word_value(filter_table[11]) == 131072
    assert all(word_value(value) == 0 for value in filter_table[12:])

    assert len(post_table) == 16
    assert word_value(post_table[0]) == 0x1C000
    assert word_value(post_table[1]) == 0x270F
    assert word_value(post_table[2]) == 127
    assert word_value(post_table[3]) == 8
    assert word_value(post_table[4]) == 0x2C000
    assert word_value(post_table[5]) == 0x270F
    assert word_value(post_table[6]) == 16
    assert word_value(post_table[7]) == 256
    assert word_value(post_table[8]) == 128
    assert all(word_value(value) == 0 for value in post_table[9:])

    assert len(output_table) == 16
    assert word_value(output_table[0]) == 0x2C000
    assert word_value(output_table[1]) == 0x270F
    assert word_value(output_table[2]) == output_addr
    assert word_value(output_table[3]) == 8
    assert word_value(output_table[4]) == 1023
    assert word_value(output_table[5]) == 16
    assert all(word_value(value) == 0 for value in output_table[6:])

    print("conv3x3_pool_fused_first_input_table=PASS")
    print("conv3x3_pool_fused_first_filter_table=PASS")
    print("conv3x3_pool_fused_first_post_table=PASS")
    print("conv3x3_pool_fused_first_output_table=PASS")
    print("conv3x3_pool_fused_first_resources=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())