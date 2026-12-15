#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("assembly")
    parser.add_argument("--lowered-mlir")
    parser.add_argument("--expand1-output", type=lambda value: int(value, 0))
    parser.add_argument("--expand3-output", type=lambda value: int(value, 0))
    args = parser.parse_args()
    text = Path(args.assembly).read_text(encoding="utf-8")

    expand1_output = args.expand1_output
    expand3_output = args.expand3_output
    if args.lowered_mlir:
        mlir_text = Path(args.lowered_mlir).read_text(encoding="utf-8")
        output_concat = None
        for line in mlir_text.splitlines():
            if "= gsnnisa.concat " not in line:
                continue
            if 'gsnn.layout_role = "output"' not in line:
                continue
            if "gsnn.tile_index = 0 : i64" not in line:
                continue
            address = re.search(r"gsnn\.address = (\d+) : i64", line)
            size_bytes = re.search(r"gsnn\.size_bytes = (\d+) : i64", line)
            assert address and size_bytes, f"concat layout attrs missing: {line}"
            output_concat = (int(address.group(1)), int(size_bytes.group(1)))
            break
        assert output_concat, "missing output concat tile_index=0"
        expand1_output = output_concat[0]
        expand3_output = output_concat[0] + output_concat[1] // 2

    assert expand1_output is not None, "expand1 output address is required"
    assert expand3_output is not None, "expand3 output address is required"
    required = [
        ".engine input",
        ".engine filter",
        ".engine post",
        ".engine output",
        "L.fire2_squeeze1x1_spatial_tile_00_input_table:",
        "L.fire2_expand1x1_spatial_tile_00_filter_table:",
        "L.fire2_expand3x3_spatial_tile_00_post_table:",
        "L.fire2_expand1x1_spatial_tile_00_output_table:",
        "L.fire2_expand3x3_spatial_tile_00_output_table:",
    ]
    for marker in required:
        assert marker in text, f"missing marker: {marker}"

    conv_input_tables = re.findall(
        r"^L\.fire2_(?:squeeze1x1|expand1x1|expand3x3)_spatial_tile_\d+_input_table:$",
        text,
        re.M,
    )
    copy_input_tables = re.findall(
        r"^L\.fire2_concat_spatial_tile_\d+_[01]_input_table:$", text, re.M
    )
    assert len(conv_input_tables) == 36, len(conv_input_tables)
    first_table = text.split(
        "L.fire2_squeeze1x1_spatial_tile_00_input_table:", 1
    )[1].split(".balign 64", 1)[0]
    words = re.findall(r"^\s*\.word\s+(.+?)\s*$", first_table, re.M)
    assert len(words) <= 16, len(words)
    words += ["0"] * (16 - len(words))
    assert int(words[7], 0) == 15, words[7]
    assert int(words[12], 0) == 512, words[12]
    assert len(copy_input_tables) == 0, len(copy_input_tables)

    def output_words(label: str) -> list[str]:
        table = text.split(label, 1)[1]
        ends = [position for position in (table.find(".balign"), table.find("\n.text")) if position >= 0]
        if ends:
            table = table[: min(ends)]
        result = re.findall(r"^\s*\.word\s+(.+?)\s*$", table, re.M)
        assert len(result) <= 16, (label, len(result))
        return result + ["0"] * (16 - len(result))

    expand1 = output_words("L.fire2_expand1x1_spatial_tile_00_output_table:")
    expand3 = output_words("L.fire2_expand3x3_spatial_tile_00_output_table:")
    assert len(expand1) == 16 and len(expand3) == 16
    assert int(expand1[2], 0) == expand1_output, expand1[2]
    assert int(expand3[2], 0) == expand3_output, expand3[2]
    assert text.count("G.fire2_squeeze1x1_weight") == 12, text.count(
        "G.fire2_squeeze1x1_weight"
    )
    assert "TODO: emit" not in text
    print("assembly_conv_input_tables=36")
    print("assembly_concat_copy_tables=0")
    print("assembly_terminal_concat_direct_outputs=2")
    print("assembly_shared_weight_symbol_refs=12")
    print("assembly_engines=4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
