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
    if token.startswith("bank_") and len(token) == 6:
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
    pool_line = next(line for line in pipeline.splitlines() if "gsnnisa.pool" in line)
    pool_attrs = attrs(pool_line)
    output_addr = int(pool_attrs["address"])
    input_addr = 0x00A00000

    text = args.assembly.read_text(encoding="utf-8")
    required = [
        "# resource: i_pp_d.s",
        "# resource: f_pool.s",
        "# resource: post_main_pool_max.s",
        "# resource: output_pool.s",
        "L.f_input_pp_data_be:",
        "L.f_pool_be:",
        "L.f_post_main_pool_max_be:",
        "L.f_output_pool_be:",
    ]
    for marker in required:
        assert marker in text, marker

    input_table = table_words(text, "L.layer10_maxpool_spatial_tile_00_input_table")
    filter_table = table_words(text, "L.layer10_maxpool_spatial_tile_00_filter_table")
    post_table = table_words(text, "L.layer10_maxpool_spatial_tile_00_post_table")
    output_table = table_words(text, "L.layer10_maxpool_spatial_tile_00_output_table")

    assert len(input_table) == 16, len(input_table)
    assert word_value(input_table[0]) == 256
    assert word_value(input_table[3]) == input_addr
    assert word_value(input_table[4]) == 0x4000
    assert word_value(input_table[7]) == 511
    assert word_value(input_table[11]) == 16
    assert word_value(input_table[12]) == 512

    assert len(filter_table) == 16, len(filter_table)
    assert word_value(filter_table[0]) == 256
    assert word_value(filter_table[1]) == 256
    assert word_value(filter_table[3]) == 0x4000
    assert word_value(filter_table[5]) == 32
    assert word_value(filter_table[10]) == 16
    assert word_value(filter_table[11]) == 512

    assert len(post_table) == 16, len(post_table)
    assert word_value(post_table[0]) == 0x4000
    assert word_value(post_table[2]) == 511
    assert word_value(post_table[3]) == 8
    assert word_value(post_table[4]) == 0x30000
    assert word_value(post_table[6]) == 256
    assert word_value(post_table[7]) == 16
    assert word_value(post_table[8]) == 8

    assert len(output_table) == 16, len(output_table)
    assert word_value(output_table[0]) == 0x30000
    assert word_value(output_table[2]) == output_addr
    assert word_value(output_table[3]) == 8
    assert word_value(output_table[4]) == 255
    assert word_value(output_table[5]) == 256

    print("layer10_pool_input_table=PASS")
    print("layer10_pool_filter_table=PASS")
    print("layer10_pool_post_table=PASS")
    print("layer10_pool_output_table=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())