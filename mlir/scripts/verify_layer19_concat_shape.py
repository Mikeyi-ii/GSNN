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
    branch_a_bytes = 128 * 16 * 16 * 2
    branch_b_bytes = 256 * 16 * 16 * 2
    assert branch_a_bytes == 65536
    assert branch_b_bytes == 131072
    copy_chunk_channels = 16
    copy_chunk_bytes = copy_chunk_channels * 16 * 16 * 2
    copy_task_count = (128 + 256) // copy_chunk_channels
    assert copy_chunk_bytes == 8192
    assert copy_task_count == 24

    conv_tables = re.findall(
        r"^L\.(?:layer19_branch_a_conv|layer19_branch_b_conv|layer19_tail_conv)_spatial_tile_00_input_table:$",
        text,
        re.M,
    )
    assert len(conv_tables) == 3, len(conv_tables)
    copy_tables = re.findall(
        r"^L\.layer19_branch_concat_spatial_tile_00_\d+_input_table:$", text, re.M
    )
    assert len(copy_tables) == (copy_task_count if copy_path else 0), len(copy_tables)
    output_tables = re.findall(r"^L\..*_output_table:$", text, re.M)
    assert len(output_tables) == len(conv_tables) + len(copy_tables), len(output_tables)

    tail = table_words(text, "L.layer19_tail_conv_spatial_tile_00_input_table")
    assert int(tail[3], 0) == target, (target, tail[3])

    if copy_path:
        for copy_index in range(copy_task_count):
            words = table_words(
                text,
                f"L.layer19_branch_concat_spatial_tile_00_{copy_index}_output_table",
            )
            expected = target + copy_index * copy_chunk_bytes
            assert int(words[2], 0) == expected, (copy_index, expected, words[2])
    else:
        a = table_words(text, "L.layer19_branch_a_conv_spatial_tile_00_output_table")
        b = table_words(text, "L.layer19_branch_b_conv_spatial_tile_00_output_table")
        assert int(a[2], 0) == target, (target, a[2])
        assert int(b[2], 0) == target + branch_a_bytes, (
            target + branch_a_bytes,
            b[2],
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
    copy_task_count = (128 + 256) // 16
    print("layer19_conv_input_tables=3")
    print("layer19_alias_copy_tables=0")
    print(f"layer19_copy_input_tables={copy_task_count}")
    print("layer19_alias_outputs=3")
    print(f"layer19_copy_outputs={3 + copy_task_count}")
    print("layer19_branch_a_bytes=65536")
    print("layer19_branch_b_bytes=131072")
    print("layer19_concat_bytes=196608")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
