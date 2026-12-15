from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("assembly")
    args = parser.parse_args()
    text = Path(args.assembly).read_text(encoding="utf-8")

    conv_tables = re.findall(
        r"^L\.(?:branch_a_conv|branch_b_conv|tail_conv)_spatial_tile_\d+_input_table:$",
        text,
        re.M,
    )
    copy_tables = re.findall(
        r"^L\.branch_concat_spatial_tile_\d+_[01]_input_table:$", text, re.M
    )
    assert len(copy_tables) % 2 == 0, len(copy_tables)
    tile_count = len(copy_tables) // 2
    assert tile_count > 0, tile_count
    assert len(conv_tables) == 3 * tile_count, len(conv_tables)
    assert "L.f_input_split_tensor_be" in text

    sync = (
        "  wait   ne,$g0\n"
        "  copyi  $g2,1\n"
        "  copyi  $g3,1\n"
        "  copyi  $g0,0\n"
    )
    sync_count = text.count(sync)
    assert sync_count == 2 * tile_count, sync_count
    print(f"conv_input_tables={len(conv_tables)}")
    print(f"concat_copy_input_tables={len(copy_tables)}")
    print(f"copy_task_g0_consumed={sync_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
