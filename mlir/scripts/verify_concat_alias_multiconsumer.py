from __future__ import annotations

import re
import sys
from pathlib import Path


def attrs(line: str) -> dict[str, int | str]:
    values: dict[str, int | str] = {}
    for name, value in re.findall(r"gsnn\.([a-z_]+) = (\"[^\"]*\"|\d+)", line):
        values[name] = value.strip('"') if value.startswith('"') else int(value)
    return values


def table_words(text: str, label: str) -> list[str]:
    body = text.split(label + ":", 1)[1].split(".balign", 1)[0]
    return re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)


def main() -> int:
    pipeline = Path(sys.argv[1])
    assembly = Path(sys.argv[2])
    pipeline_text = pipeline.read_text(encoding="utf-8")
    assembly_text = assembly.read_text(encoding="utf-8")
    concat_line = next(line for line in pipeline_text.splitlines() if "gsnnisa.concat" in line)
    concat_addr = int(attrs(concat_line)["address"])

    assert "L.branch_concat_" not in assembly_text
    input_tables = re.findall(
        r"^L\.(branch_a_conv|branch_b_conv|side_conv|tail_conv)_spatial_tile_00_input_table:$",
        assembly_text,
        re.M,
    )
    assert sorted(input_tables) == [
        "branch_a_conv",
        "branch_b_conv",
        "side_conv",
        "tail_conv",
    ], input_tables

    branch_a_out = table_words(assembly_text, "L.branch_a_conv_spatial_tile_00_output_table")
    branch_b_out = table_words(assembly_text, "L.branch_b_conv_spatial_tile_00_output_table")
    side_conv_in = table_words(assembly_text, "L.side_conv_spatial_tile_00_input_table")
    branch_bytes = 16 * 8 * 8 * 2
    assert int(branch_a_out[2], 0) == concat_addr, (branch_a_out[2], concat_addr)
    assert int(branch_b_out[2], 0) == concat_addr + branch_bytes, (
        branch_b_out[2],
        concat_addr + branch_bytes,
    )
    assert int(side_conv_in[3], 0) == concat_addr, (side_conv_in[3], concat_addr)

    print("concat_multiconsumer_copy_tables=0")
    print("concat_multiconsumer_conv_input_tables=4")
    print(f"concat_multiconsumer_concat_addr=0x{concat_addr:08X}")
    print("concat_multiconsumer_branch_a_alias=1")
    print("concat_multiconsumer_branch_b_alias=1")
    print("concat_multiconsumer_side_conv_alias=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
