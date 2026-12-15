#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

TILE_COUNT = 12
ALIGNMENT = 32
EXPECTED_SLOT_BYTES = {0: 8192, 1: 8192, 2: 8192, 3: 16384}
LOGICAL_GROUPS = (0, 1, 2, 3)


def attr_int(line: str, name: str) -> int:
    match = re.search(rf"gsnn\.{re.escape(name)} = (-?\d+) : i64", line)
    if not match:
        raise ValueError(f"missing gsnn.{name}: {line}")
    return int(match.group(1))


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_isa_lowering.py <isa.mlir>")
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    lines = text.splitlines()

    high_level = [line for line in lines if "gsnn.conv2d" in line or "gsnn.concat" in line]
    assert not high_level, high_level
    conv_lines = [line for line in lines if "gsnnisa.conv" in line]
    concat_lines = [line for line in lines if "gsnnisa.concat" in line]
    assert len(conv_lines) == 36, len(conv_lines)
    assert len(concat_lines) == 12, len(concat_lines)
    assert len(conv_lines) + len(concat_lines) == 48

    grouped = {logical_id: {} for logical_id in LOGICAL_GROUPS}
    for line in conv_lines + concat_lines:
        logical_id = attr_int(line, "logical_id")
        tile_index = attr_int(line, "tile_index")
        address = attr_int(line, "address")
        slot_bytes = attr_int(line, "slot_bytes")
        assert logical_id in grouped, (logical_id, line)
        assert tile_index not in grouped[logical_id], (logical_id, tile_index)
        grouped[logical_id][tile_index] = (address, slot_bytes, line)

    logical_bases = {}
    cursor = None
    for logical_id in LOGICAL_GROUPS:
        slots = grouped[logical_id]
        assert set(slots) == set(range(TILE_COUNT)), (logical_id, sorted(slots))
        expected_slot_bytes = EXPECTED_SLOT_BYTES[logical_id]
        group_base = slots[0][0]
        assert group_base % ALIGNMENT == 0, (logical_id, group_base)
        if cursor is not None:
            assert group_base == cursor, (logical_id, group_base, cursor)
        logical_bases[logical_id] = group_base
        for tile_index in range(TILE_COUNT):
            address, slot_bytes, _ = slots[tile_index]
            assert slot_bytes == expected_slot_bytes, (logical_id, tile_index, slot_bytes)
            assert address == group_base + tile_index * expected_slot_bytes, (
                logical_id,
                tile_index,
                address,
            )
        cursor = group_base + TILE_COUNT * expected_slot_bytes
        cursor = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    assert sum("tensor.insert_slice" in line for line in lines) == 12
    print("isa_conv=36")
    print("isa_concat=12")
    print("high_level_gsnn_ops=0")
    print("groups=4 tiles_per_group=12")
    print("address_groups_contiguous=true")
    for logical_id in LOGICAL_GROUPS:
        print(f"logical_id={logical_id} base=0x{logical_bases[logical_id]:08X} slot_bytes={EXPECTED_SLOT_BYTES[logical_id]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())