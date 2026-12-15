#!/usr/bin/env python3
"""Build a Conv3x3+ReLU+MaxPool fixture from teacher GNX fixed segments."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_od_segment(path: Path, start: int, size: int) -> bytes:
    data = bytearray(size)
    current: int | None = None
    for line in path.open(errors="replace"):
        text = line.strip()
        match = re.fullmatch(r"\.=\s*0x([0-9a-fA-F]+)", text)
        if match:
            current = int(match.group(1), 16)
            continue
        match = re.fullmatch(r"\.word\s+0x([0-9a-fA-F]+)", text)
        if not match or current is None:
            continue
        if start <= current < start + size:
            offset = current - start
            data[offset : offset + 4] = struct.pack(
                "<I", int(match.group(1), 16)
            )
        current += 4
    return bytes(data)


def parse_hwords(path: Path) -> np.ndarray:
    values: list[int] = []
    for line in path.open(errors="replace"):
        match = re.search(r"\.hword\s+0x([0-9a-fA-F]{4})", line)
        if match:
            values.append(int(match.group(1), 16))
    return np.asarray(values, dtype=np.uint16)


def emit_words(label: str, data: bytes) -> list[str]:
    lines = [f"{label}:"]
    for offset in range(0, len(data), 4):
        value = struct.unpack_from("<I", data, offset)[0]
        lines.append(f".word 0x{value:08X}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--od", type=Path, required=True)
    parser.add_argument("--input-inc", type=Path, required=True)
    parser.add_argument("--expected-inc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--weight-addr", type=lambda x: int(x, 0), required=True)
    parser.add_argument("--bias-addr", type=lambda x: int(x, 0), required=True)
    parser.add_argument("--c-in", type=int, required=True)
    parser.add_argument("--c-out", type=int, required=True)
    parser.add_argument("--h", type=int, required=True)
    parser.add_argument("--w", type=int, required=True)
    parser.add_argument("--pool", choices=("maxpool2x2", "none"), default="maxpool2x2")
    parser.add_argument("--kernel", type=int, choices=(1, 3), default=3)
    parser.add_argument(
        "--activation", choices=("relu", "none"), default="relu"
    )
    args = parser.parse_args()

    halfwords_per_kernel = 16 if args.kernel == 3 else 2
    weight_bytes = (
        8
        * ((args.c_in + 7) // 8)
        * args.c_out
        * halfwords_per_kernel
        * 2
    )
    bias_bytes = args.c_out * 8 * 2
    # The input engine loads weight carriers in 0x40000-byte slices.  Keep
    # the bias bundle outside the full source span, otherwise large channel
    # counts (for example layer9 c_in=128, c_out=256) overwrite weights.
    bias_offset = ((2 * weight_bytes + 0x3FFFF) // 0x40000) * 0x40000
    weight = parse_od_segment(args.od, args.weight_addr, weight_bytes)
    bias = parse_od_segment(args.od, args.bias_addr, bias_bytes)
    input_codes = parse_hwords(args.input_inc)
    expected_codes = parse_hwords(args.expected_inc)
    if input_codes.size != args.c_in * args.h * args.w:
        raise SystemExit(f"input halfwords {input_codes.size} != expected")
    if args.pool == "maxpool2x2":
        out_h, out_w = args.h // 2, args.w // 2
    else:
        out_h, out_w = args.h, args.w
    if expected_codes.size != args.c_out * out_h * out_w:
        raise SystemExit(f"expected halfwords {expected_codes.size} != expected")

    args.out.mkdir(parents=True, exist_ok=True)
    weight_label = f"G.{args.name}_weight"
    bias_label = f"G.{args.name}_bias"
    lines = [f"# {weight_label}", ".memory", ".= 0x00000000"]
    lines += emit_words(weight_label, weight)
    lines += ["", f".= 0x{bias_offset:08X}"]
    lines += emit_words(bias_label, bias)
    (args.out / "weights_bundle.s").write_text(
        "\n".join(lines) + "\n", encoding="ascii"
    )
    (args.out / "input.bin").write_bytes(
        input_codes.astype("<u2", copy=False).tobytes()
    )
    (args.out / "expected.bin").write_bytes(
        expected_codes.astype("<u2", copy=False).tobytes()
    )
    conv_line = (
        f"    %0 = gsnn.conv2d %arg0, %arg1, %arg2 "
        f"{{gsnn.block_name = \"{args.name}\", "
        f"gsnn.original_block_name = \"{args.name}\", "
        f"gsnn.bias_symbol = \"{bias_label}\", "
        f"gsnn.bias_offset = {bias_offset} : i64, "
        f"gsnn.bias_bytes = {bias_bytes} : i64, "
        f"gsnn.const_data_end = {bias_offset + bias_bytes} : i64, "
        f"gsnn.weight_bytes = {weight_bytes} : i64, "
        f"gsnn.weight_symbol = \"{weight_label}\", "
        f"kernel_h = {args.kernel} : i64, kernel_w = {args.kernel} : i64, "
        f"pad_h = {args.kernel // 2} : i64, pad_w = {args.kernel // 2} : i64, "
        f"stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64"
        f"{', relu' if args.activation == 'relu' else ''}}} : "
        f"tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, "
        f"tensor<{args.c_out}x{args.c_in}x{args.kernel}x{args.kernel}xf32>, "
        f"tensor<{args.c_out}xf32> -> "
        f"tensor<1x{args.c_out}x{args.h}x{args.w}xf32>\n"
    )
    if args.pool == "maxpool2x2":
        body = (
            conv_line
            + f"    %1 = gsnn.maxpool2d %0 "
            + f"{{gsnn.block_name = \"{args.name}_pool\", "
            + "kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, "
            + "pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64}} : "
            + f"tensor<1x{args.c_out}x{args.h}x{args.w}xf32> -> "
            + f"tensor<1x{args.c_out}x{out_h}x{out_w}xf32>\n"
            + f"    return %1 : tensor<1x{args.c_out}x{out_h}x{out_w}xf32>\n"
        )
    else:
        body = (
            conv_line
            + f"    return %0 : tensor<1x{args.c_out}x{out_h}x{out_w}xf32>\n"
        )
    mlir = (
        "module {\n"
        + f"  func.func @main_graph(%arg0: tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, "
        + f"%arg1: tensor<{args.c_out}x{args.c_in}x{args.kernel}x{args.kernel}xf32>, "
        + f"%arg2: tensor<{args.c_out}xf32>) -> "
        + f"tensor<1x{args.c_out}x{out_h}x{out_w}xf32> {{\n"
        + body
        + "  }\n"
        + "}\n"
    )
    (args.out / "case.mlir").write_text(mlir, encoding="ascii")
    metadata = {
        "name": args.name,
        "shape_input": [1, args.c_in, args.h, args.w],
        "shape_output": [1, args.c_out, out_h, out_w],
        "input_elements": int(input_codes.size),
        "output_elements": int(expected_codes.size),
        "weight_bytes": weight_bytes,
        "bias_bytes": bias_bytes,
        "bias_offset": bias_offset,
        "const_data_end": bias_offset + bias_bytes,
        "kernel": args.kernel,
        "activation": args.activation,
        "tile_size": max(args.h, args.w),
        "input_sha256": sha256(args.out / "input.bin"),
        "expected_sha256": sha256(args.out / "expected.bin"),
    }
    (args.out / "meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    for name in (
        "case.mlir",
        "weights_bundle.s",
        "input.bin",
        "expected.bin",
        "meta.json",
    ):
        target = args.out / name
        print(f"{name} size={target.stat().st_size} sha256={sha256(target)}")
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

