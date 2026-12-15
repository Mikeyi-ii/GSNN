#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

ALIGNMENT = 32
TILE_COUNT = 12
INPUT_BASE = 0x00A00000
EXPECTED_SLOT_BYTES = {-1: 32768, 0: 8192, 1: 8192, 2: 8192, 3: 16384}
LOGICAL_GROUPS = (0, 1, 2, 3)


def attr_int(line: str, name: str) -> int:
    match = re.search(rf"gsnn\.{re.escape(name)} = (-?\d+) : i64", line)
    if not match:
        raise ValueError(f"missing gsnn.{name}: {line}")
    return int(match.group(1))


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_tiled_layout.py <tiled-layout.mlir>")
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    entries = []
    for line in text.splitlines():
        if "gsnn.address = " not in line:
            continue
        logical_id = attr_int(line, "logical_id")
        tile_index = attr_int(line, "tile_index")
        address = attr_int(line, "address")
        slot_bytes = attr_int(line, "slot_bytes")
        entries.append((logical_id, tile_index, address, slot_bytes, line))

    assert len(entries) == TILE_COUNT * (1 + len(LOGICAL_GROUPS)), len(entries)
    grouped = {logical_id: {} for logical_id in (-1, *LOGICAL_GROUPS)}
    for logical_id, tile_index, address, slot_bytes, line in entries:
        assert logical_id in grouped, (logical_id, line)
        assert tile_index not in grouped[logical_id], (logical_id, tile_index)
        grouped[logical_id][tile_index] = (address, slot_bytes)

    input_slots = grouped[-1]
    assert set(input_slots) == set(range(TILE_COUNT)), (-1, sorted(input_slots))
    input_slot_bytes = EXPECTED_SLOT_BYTES[-1]
    for tile_index in range(TILE_COUNT):
        address, slot_bytes = input_slots[tile_index]
        assert slot_bytes == input_slot_bytes, (-1, tile_index, slot_bytes)
        expected_address = INPUT_BASE + tile_index * input_slot_bytes
        assert address == expected_address, (-1, tile_index, address, expected_address)

    # Logical output/intermediate arenas must start after the external input
    # group and remain contiguous in logical-id order. Absolute addresses are
    # intentionally derived rather than duplicated in multiple tests.
    logical_bases = {}
    cursor = INPUT_BASE + TILE_COUNT * input_slot_bytes
    cursor = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    for logical_id in LOGICAL_GROUPS:
        slots = grouped[logical_id]
        assert set(slots) == set(range(TILE_COUNT)), (logical_id, sorted(slots))
        expected_slot_bytes = EXPECTED_SLOT_BYTES[logical_id]
        logical_bases[logical_id] = cursor
        for tile_index in range(TILE_COUNT):
            address, slot_bytes = slots[tile_index]
            assert slot_bytes == expected_slot_bytes, (logical_id, tile_index, slot_bytes)
            expected_address = cursor + tile_index * expected_slot_bytes
            assert address == expected_address, (logical_id, tile_index, address, expected_address)
        cursor += TILE_COUNT * expected_slot_bytes
        cursor = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    ranges = []
    for logical_id, tile_index, address, slot_bytes, _ in entries:
        assert address % ALIGNMENT == 0, (logical_id, tile_index, address)
        ranges.append((address, address + slot_bytes, logical_id, tile_index))
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        assert previous[1] <= current[0], (previous, current)

    print(f"allocations={len(entries)}")
    print(f"groups={len(grouped)} tiles_per_group={TILE_COUNT}")
    print(f"alignment={ALIGNMENT} no_overlap=true")
    print(f"logical_id=-1 base=0x{INPUT_BASE:08X} slot_bytes={EXPECTED_SLOT_BYTES[-1]}")
    for logical_id in LOGICAL_GROUPS:
        print(f"logical_id={logical_id} base=0x{logical_bases[logical_id]:08X} slot_bytes={EXPECTED_SLOT_BYTES[logical_id]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())