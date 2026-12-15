#!/usr/bin/env python3
"""Build a MaxPool2x2 fixture from teacher GNX fixed segments."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_hwords(path: Path) -> np.ndarray:
    values: list[int] = []
    for line in path.open(errors="replace"):
        match = re.search(r"\.hword\s+0x([0-9a-fA-F]{4})", line)
        if match:
            values.append(int(match.group(1), 16))
    return np.asarray(values, dtype=np.uint16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-inc", type=Path, required=True)
    parser.add_argument("--expected-inc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--w", type=int, required=True)
    args = parser.parse_args()

    input_codes = parse_hwords(args.input_inc)
    expected_codes = parse_hwords(args.expected_inc)
    out_h, out_w = args.h // 2, args.w // 2
    if args.h % 2 or args.w % 2:
        raise SystemExit("MaxPool2x2 requires even spatial dimensions")
    if input_codes.size != args.channels * args.h * args.w:
        raise SystemExit(
            f"input halfwords {input_codes.size} != "
            f"{args.channels * args.h * args.w}"
        )
    if expected_codes.size != args.channels * out_h * out_w:
        raise SystemExit(
            f"expected halfwords {expected_codes.size} != "
            f"{args.channels * out_h * out_w}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "input.bin").write_bytes(
        input_codes.astype("<u2", copy=False).tobytes()
    )
    (args.out / "expected.bin").write_bytes(
        expected_codes.astype("<u2", copy=False).tobytes()
    )
    mlir = f'''module {{
  func.func @main_graph(%arg0: tensor<1x{args.channels}x{args.h}x{args.w}xf32>) -> tensor<1x{args.channels}x{out_h}x{out_w}xf32> {{
    %0 = gsnn.maxpool2d %arg0 {{gsnn.block_name = "{args.name}", gsnn.original_block_name = "{args.name}", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64}} : tensor<1x{args.channels}x{args.h}x{args.w}xf32> -> tensor<1x{args.channels}x{out_h}x{out_w}xf32>
    return %0 : tensor<1x{args.channels}x{out_h}x{out_w}xf32>
  }}
}}
'''
    (args.out / "case.mlir").write_text(mlir, encoding="ascii")
    metadata = {
        "name": args.name,
        "shape_input": [1, args.channels, args.h, args.w],
        "shape_output": [1, args.channels, out_h, out_w],
        "input_elements": int(input_codes.size),
        "output_elements": int(expected_codes.size),
        "tile_size": max(args.h, args.w),
        "input_sha256": sha256(args.out / "input.bin"),
        "expected_sha256": sha256(args.out / "expected.bin"),
    }
    (args.out / "meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    for name in ("case.mlir", "input.bin", "expected.bin", "meta.json"):
        target = args.out / name
        print(f"{name} size={target.stat().st_size} sha256={sha256(target)}")
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
