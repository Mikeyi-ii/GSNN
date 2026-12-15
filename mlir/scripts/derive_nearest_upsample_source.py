#!/usr/bin/env python3
"""Recover the source tensor of a 2x nearest-upsample from its output dump."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np


def parse_hwords(path: Path) -> np.ndarray:
    values: list[int] = []
    for line in path.open(errors="replace"):
        match = re.search(r"\.hword\s+0x([0-9a-fA-F]{4})", line)
        if match:
            values.append(int(match.group(1), 16))
    if not values:
        raise SystemExit(f"no .hword values found in {path}")
    return np.asarray(values, dtype="<u2")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upsampled-inc", type=Path, required=True)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    expected_values = args.channels * args.height * args.width
    values = parse_hwords(args.upsampled_inc)
    if values.size != expected_values * 4:
        raise SystemExit(
            f"upsampled halfwords {values.size} != expected {expected_values * 4}"
        )
    upsampled = values.reshape(args.channels, args.height * 2, args.width * 2)
    blocks = upsampled.reshape(args.channels, args.height, 2, args.width, 2)
    source = blocks[:, :, 0, :, 0]
    if not np.all(blocks == source[:, :, None, :, None]):
        raise SystemExit("upsample output is not an exact 2x2 nearest-neighbour repeat")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"G.derived_{args.out.stem}:"]
    lines.extend(f".hword 0x{int(value):04X}" for value in source.reshape(-1))
    args.out.write_text("\n".join(lines) + "\n", encoding="ascii")
    payload = source.astype("<u2", copy=False).tobytes()
    print(f"PASS exact_2x2_repeat=1 halfwords={source.size}")
    print(f"source_sha256={hashlib.sha256(payload).hexdigest()}")
    print(f"output={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
