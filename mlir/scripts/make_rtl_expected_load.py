#!/usr/bin/env python3
"""Convert a raw FP16 golden tensor into logical and RTL AXI beat lists."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def write_expected(codes: np.ndarray, base: int, logical: Path, rtl: Path) -> None:
    logical_lines: list[str] = []
    rtl_lines: list[str] = []
    for start in range(0, codes.size, 8):
        beat = codes[start : start + 8]
        data = "".join(f"{int(value):04x}" for value in beat)
        address = base + start * 2
        logical_lines.append(f"0x{address:08x} {data}")
        words = [data[index : index + 4] for index in range(0, len(data), 4)]
        rtl_lines.append(f"0x{address:08x} {''.join(reversed(words))}")
    logical.write_text("\n".join(logical_lines) + "\n", encoding="ascii")
    rtl.write_text("\n".join(rtl_lines) + "\n", encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("base", type=lambda value: int(value, 0))
    parser.add_argument("logical", type=Path)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    codes = np.fromfile(args.golden, dtype="<u2")
    if codes.size == 0 or codes.size % 8:
        raise SystemExit("golden element count must be a non-zero multiple of 8")
    write_expected(codes, args.base, args.logical, args.rtl)
    print(f"halfwords={codes.size} beats={codes.size // 8} base=0x{args.base:08x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
