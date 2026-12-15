#!/usr/bin/env python3
"""Summarize a conv0 stride-2 simulator dump against the golden tensor."""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

import numpy as np


def read_dump(path: Path) -> np.ndarray:
    text = path.read_bytes()
    codes = re.findall(rb"0x([0-9a-fA-F]{4})", text)
    return np.asarray([int(code, 16) for code in codes], dtype=np.uint16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()

    expected_bits = np.fromfile(args.root / "expected.bin", dtype="<u2")
    actual_bits = read_dump(args.root / "sim.out")
    total = expected_bits.size
    print(f"expected_halfwords={total}")
    print(f"actual_halfwords={actual_bits.size}")
    if actual_bits.size != total:
        raise SystemExit(2)

    expected = expected_bits.view("<f2")
    actual = actual_bits.view("<f2")
    exact = expected_bits == actual_bits
    print(f"exact_halfwords={int(exact.sum())}/{total}")
    print(f"exact_fraction={float(exact.mean()):.9f}")
    print(f"expected_nonzero={int(np.count_nonzero(expected_bits))}")
    print(f"actual_nonzero={int(np.count_nonzero(actual_bits))}")

    expected_f = expected.astype(np.float32)
    actual_f = actual.astype(np.float32)
    denom = float(np.linalg.norm(expected_f) * np.linalg.norm(actual_f))
    correlation = float(np.dot(expected_f, actual_f) / denom) if denom else 0.0
    print(f"correlation={correlation:.9f}")
    print(f"max_abs_error={float(np.max(np.abs(expected_f - actual_f))):.9f}")

    shape = (args.channels, args.height, args.width)
    expected_c = expected_bits.reshape(shape)
    actual_c = actual_bits.reshape(shape)
    for channel in range(args.channels):
        channel_exact = int((expected_c[channel] == actual_c[channel]).sum())
        channel_total = args.height * args.width
        print(
            f"channel={channel:02d} exact={channel_exact}/{channel_total} "
            f"expected_nonzero={int(np.count_nonzero(expected_c[channel]))} "
            f"actual_nonzero={int(np.count_nonzero(actual_c[channel]))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
