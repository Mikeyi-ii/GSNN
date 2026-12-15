from __future__ import annotations

import argparse
import re
from pathlib import Path


def _attrs(line: str) -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    for name, value in re.findall(r"gsnn\.([a-z_]+) = (\"[^\"]*\"|\d+)", line):
        out[name] = value.strip('"') if value.startswith('"') else int(value)
    return out


def _table_words(text: str, label: str) -> list[str]:
    body = text.split(label + ":", 1)[1].split(".balign", 1)[0]
    return re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline")
    parser.add_argument("assembly")
    args = parser.parse_args()

    pipeline = Path(args.pipeline).read_text(encoding="utf-8")
    assembly = Path(args.assembly).read_text(encoding="utf-8")
    concat_addresses: dict[int, int] = {}
    for line in pipeline.splitlines():
        if "gsnnisa.concat" not in line:
            continue
        attrs = _attrs(line)
        tile = int(attrs["tile_index"])
        concat_addresses[tile] = int(attrs["address"])
    tile_count = len(concat_addresses)
    assert tile_count > 0, concat_addresses
    assert sorted(concat_addresses) == list(range(tile_count)), concat_addresses

    conv_tables = re.findall(
        r"^L\.(?:branch_a_conv|branch_b_conv|tail_conv)_spatial_tile_\d+_input_table:$",
        assembly,
        re.M,
    )
    copy_tables = re.findall(
        r"^L\.branch_concat_spatial_tile_\d+_[01]_input_table:$", assembly, re.M
    )
    assert len(conv_tables) == 3 * tile_count, len(conv_tables)
    assert len(copy_tables) == 0, len(copy_tables)
    assert "L.f_input_split_tensor_be" not in assembly

    branch_bytes = 16 * 16 * 16 * 2
    for tile, concat_addr in concat_addresses.items():
        suffix = f"spatial_tile_{tile:02d}_output_table"
        a_words = _table_words(assembly, f"L.branch_a_conv_{suffix}")
        b_words = _table_words(assembly, f"L.branch_b_conv_{suffix}")
        tail_words = _table_words(
            assembly, f"L.tail_conv_spatial_tile_{tile:02d}_input_table"
        )
        assert int(a_words[2], 0) == concat_addr, (tile, a_words[2])
        assert int(b_words[2], 0) == concat_addr + branch_bytes, (tile, b_words[2])
        assert int(tail_words[3], 0) == concat_addr, (tile, tail_words[3])

    print(f"conv_input_tables={len(conv_tables)}")
    print("concat_copy_input_tables=0")
    print("concat_by_address=true")
    print(f"tiles={tile_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
