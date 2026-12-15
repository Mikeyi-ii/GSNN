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
    assert conv_attrs["template_descriptor"] == "legacy.conv3x3_bn_relu_pool2x2_narrow"
    assert conv_attrs["core_h"] == 64
    assert conv_attrs["core_w"] == 64
    assert conv_attrs["patch_h"] == 128
    assert conv_attrs["patch_w"] == 128
    output_addr = int(conv_attrs["address"])
    input_match = re.search(
        r"tensor\.extract_slice[^\n]*gsnn\.address = (\d+)", pipeline
    )
    assert input_match
    input_addr = int(input_match.group(1))

    text = args.assembly.read_text(encoding="utf-8")
    required = [
        "# resource: i_pp_d_w_b.s",
        "# resource: f_glb_ps_K3x3_pp_s1_b.s",
        "# resource: post_main_relu_pool_max.s",
        "# resource: output_main.s",
        "L.f_input_pp_d_w_b_be:",
        "L.f_glb_ps_K3x3_pp_s1_b_be:",
        "L.f_post_main_relu_pool_max_be:",
        "L.f_output_main_be:",
    ]
    for marker in required:
        assert marker in text, marker

    input_table = table_words(text, "L.layer3_conv_spatial_tile_00_input_table")
    filter_table = table_words(text, "L.layer3_conv_spatial_tile_00_filter_table")
    post_table = table_words(text, "L.layer3_conv_spatial_tile_00_post_table")
    output_table = table_words(text, "L.layer3_conv_spatial_tile_00_output_table")

    assert len(input_table) == 16
    assert word_value(input_table[0]) == 16
    assert input_table[1] == "G.layer3_conv_weight"
    assert word_value(input_table[2]) == 0
    assert word_value(input_table[3]) == input_addr
    assert word_value(input_table[4]) == 0x04000
    assert word_value(input_table[5]) == 0x270F
    assert word_value(input_table[6]) == 63
    assert word_value(input_table[7]) == 1023
    assert word_value(input_table[8]) == 32
    assert input_table[9] == "G.layer3_conv_bias"
    assert word_value(input_table[10]) == 0x14000
    assert word_value(input_table[11]) == 128
    assert word_value(input_table[12]) == 32768
    assert word_value(input_table[13]) == 3
    assert all(word_value(value) == 0 for value in input_table[14:])

    assert len(filter_table) == 16
    assert word_value(filter_table[0]) == 16
    assert word_value(filter_table[1]) == 32
    assert word_value(filter_table[2]) == 0
    assert word_value(filter_table[3]) == 0x04000
    assert word_value(filter_table[4]) == 0x270F
    assert word_value(filter_table[5]) == 256
    assert word_value(filter_table[6]) == 0x20000
    assert word_value(filter_table[7]) == 0x28000
    assert word_value(filter_table[8]) == 0x18000
    assert word_value(filter_table[9]) == 0x14000
    assert word_value(filter_table[10]) == 256
    assert word_value(filter_table[11]) == 32768
    assert all(word_value(value) == 0 for value in filter_table[12:])

    assert len(post_table) == 16
    assert word_value(post_table[0]) == 0x20000
    assert word_value(post_table[1]) == 0x28000
    assert word_value(post_table[2]) == 127
    assert word_value(post_table[3]) == 8
    assert word_value(post_table[4]) == 0x38000
    assert word_value(post_table[5]) == 0x3C000
    assert word_value(post_table[6]) == 32
    assert word_value(post_table[7]) == 128
    assert word_value(post_table[8]) == 64
    assert all(word_value(value) == 0 for value in post_table[9:])

    assert len(output_table) == 16
    assert word_value(output_table[0]) == 0x38000
    assert word_value(output_table[1]) == 0x3C000
    assert word_value(output_table[2]) == output_addr
    assert word_value(output_table[3]) == 8
    assert word_value(output_table[4]) == 511
    assert word_value(output_table[5]) == 32
    assert all(word_value(value) == 0 for value in output_table[6:])

    print("conv3x3_pool_fused_layer3_input_table=PASS")
    print("conv3x3_pool_fused_layer3_filter_table=PASS")
    print("conv3x3_pool_fused_layer3_post_table=PASS")
    print("conv3x3_pool_fused_layer3_output_table=PASS")
    print("conv3x3_pool_fused_layer3_resources=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
