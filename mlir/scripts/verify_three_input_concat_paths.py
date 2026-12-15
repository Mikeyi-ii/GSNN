from __future__ import annotations

import argparse
import re
from pathlib import Path


def attrs(line: str) -> dict[str, int | str]:
    values: dict[str, int | str] = {}
    for name, value in re.findall(r"gsnn\.([a-z_]+) = (\"[^\"]*\"|\d+)", line):
        values[name] = value.strip('"') if value.startswith('"') else int(value)
    return values


def table_words(text: str, label: str) -> list[str]:
    body = text.split(label + ":", 1)[1].split(".balign", 1)[0]
    return re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)


def concat_address(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if "gsnnisa.concat" in line:
            return int(attrs(line)["address"])
    raise AssertionError(f"no gsnnisa.concat in {path}")


def check_path(pipeline: Path, assembly: Path, *, copy_path: bool) -> None:
    text = assembly.read_text(encoding="utf-8")
    target = concat_address(pipeline)
    branch_bytes = 16 * 8 * 8 * 2
    conv_tables = re.findall(
        r"^L\.(?:branch_a_conv|branch_b_conv|branch_c_conv|tail_conv)_spatial_tile_00_input_table:$",
        text,
        re.M,
    )
    assert len(conv_tables) == 4, len(conv_tables)
    expected_copies = 3 if copy_path else 0
    copy_tables = re.findall(
        r"^L\.branch_concat_spatial_tile_00_[012]_input_table:$", text, re.M
    )
    assert len(copy_tables) == expected_copies, len(copy_tables)
    output_tables = re.findall(r"^L\..*_output_table:$", text, re.M)
    assert len(output_tables) == (7 if copy_path else 4), len(output_tables)

    tail = table_words(text, "L.tail_conv_spatial_tile_00_input_table")
    assert int(tail[3], 0) == target, (target, tail[3])
    if not copy_path:
        for index, name in enumerate(("branch_a_conv", "branch_b_conv", "branch_c_conv")):
            words = table_words(text, f"L.{name}_spatial_tile_00_output_table")
            assert int(words[2], 0) == target + index * branch_bytes, (
                name,
                words[2],
                target + index * branch_bytes,
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("alias_pipeline", type=Path)
    parser.add_argument("alias_assembly", type=Path)
    parser.add_argument("copy_pipeline", type=Path)
    parser.add_argument("copy_assembly", type=Path)
    args = parser.parse_args()
    check_path(args.alias_pipeline, args.alias_assembly, copy_path=False)
    check_path(args.copy_pipeline, args.copy_assembly, copy_path=True)
    print("three_input_conv_input_tables=4")
    print("three_input_alias_copy_tables=0")
    print("three_input_copy_input_tables=3")
    print("three_input_alias_outputs=4")
    print("three_input_copy_outputs=7")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
