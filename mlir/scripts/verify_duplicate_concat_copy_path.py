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
        r"^L\.(?:branch_a_conv|branch_b_conv|tail_conv)_spatial_tile_00_input_table:$",
        text,
        re.M,
    )
    copy_tables = re.findall(
        r"^L\.branch_concat_spatial_tile_00_[01]_input_table:$", text, re.M
    )
    assert len(conv_tables) == 3, len(conv_tables)
    assert len(copy_tables) == 2, len(copy_tables)
    assert "L.f_input_split_tensor_be" in text

    sync = (
        "  wait   ne,$g0\n"
        "  copyi  $g2,1\n"
        "  copyi  $g3,1\n"
        "  copyi  $g0,0\n"
    )
    assert text.count(sync) == 2, text.count(sync)
    print("conv_input_tables=3")
    print("duplicate_concat_copy_input_tables=2")
    print("copy_task_g0_consumed=2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
