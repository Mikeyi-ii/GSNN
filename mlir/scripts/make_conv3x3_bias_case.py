#!/usr/bin/env python3
"""Generate a deterministic 3x3 bias-only convolution CPU/RTL fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_weights(weights: np.ndarray) -> np.ndarray:
    """Pack the vendor 3x3 ABI: [slice][out][local-in][9 taps + 7 zeros].

    The filter engine owns eight input slices.  Slice ``s`` contains input
    channels ``s, s+8, s+16, ...``; each kernel occupies one 32-byte record.
    """
    c_in, c_out = weights.shape[1], weights.shape[0]
    slice_count = min(8, c_in)
    channels_per_slice = (c_in + slice_count - 1) // slice_count
    packed: list[int] = []
    for slice_index in range(slice_count):
        for oc in range(c_out):
            for local_channel in range(channels_per_slice):
                ic = local_channel * slice_count + slice_index
                if ic < c_in:
                    for ky in range(3):
                        for kx in range(3):
                            packed.append(int(weights[oc, ic, ky, kx].view(np.uint16)))
                else:
                    packed.extend([0] * 9)
                packed.extend([0] * 7)
    return np.asarray(packed, dtype=np.uint16)


def pack_bias(bias: np.ndarray) -> np.ndarray:
    packed: list[int] = []
    for value in bias.reshape(-1):
        packed.extend([int(value.view(np.uint16))] * 8)
    return np.asarray(packed, dtype=np.uint16)


def golden(x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    _, _, height, width = x.shape
    c_out = weights.shape[0]
    padded = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1), (1, 1)))
    output = np.zeros((1, c_out, height, width), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            patch = padded[:, :, ky : ky + height, kx : kx + width]
            output += np.tensordot(
                patch, weights[:, :, ky, kx], axes=([1], [1])
            ).transpose(0, 3, 1, 2)
    output += bias.astype(np.float32).reshape(1, c_out, 1, 1)
    return output.astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--c-in", type=int, default=32)
    parser.add_argument("--c-out", type=int, default=16)
    parser.add_argument("--h", type=int, default=16)
    parser.add_argument("--w", type=int, default=16)
    parser.add_argument("--input-addr", type=lambda value: int(value, 0), default=0x80000)
    parser.add_argument("--output-addr", type=lambda value: int(value, 0), default=0x100000)
    args = parser.parse_args()

    root = args.out
    root.mkdir(parents=True, exist_ok=True)

    ch, yy, xx = np.meshgrid(
        np.arange(args.c_in, dtype=np.int32),
        np.arange(args.h, dtype=np.int32),
        np.arange(args.w, dtype=np.int32),
        indexing="ij",
    )
    x_codes = ((ch * 7 + yy * 5 + xx * 11) % 17 - 8).astype(np.int16)
    x = x_codes.reshape(1, args.c_in, args.h, args.w).astype(np.float16)

    weights = np.zeros((args.c_out, args.c_in, 3, 3), dtype=np.float16)
    for oc in range(args.c_out):
        ic0 = oc % args.c_in
        ic1 = (oc + 1) % args.c_in
        tap0 = oc % 9
        tap1 = (oc + 4) % 9
        weights[oc, ic0, tap0 // 3, tap0 % 3] = np.float16(0.5)
        weights[oc, ic1, tap1 // 3, tap1 % 3] = np.float16(0.5)
    bias = np.asarray(
        [np.float16((oc - args.c_out // 2) * 0.25) for oc in range(args.c_out)],
        dtype=np.float16,
    )
    expected = golden(x, weights, bias)

    weight_codes = pack_weights(weights)
    bias_codes = pack_bias(bias)
    if weight_codes.size != args.c_in * args.c_out * 16:
        raise AssertionError(weight_codes.size)
    if bias_codes.size != args.c_out * 8:
        raise AssertionError(bias_codes.size)

    lines = ["# G.conv3x3_bias_weight", ".memory", ".= 0x00000000", "G.conv3x3_bias_weight:"]
    lines.extend(f".hword 0x{int(value):04X}" for value in weight_codes)
    lines.extend(["", ".= 0x00040000", "G.conv3x3_bias_bias:"])
    lines.extend(f".hword 0x{int(value):04X}" for value in bias_codes)
    (root / "weights_bundle.s").write_text("\n".join(lines) + "\n", encoding="ascii")

    mlir = f'''module {{
  func.func @main_graph(%arg0: tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, %arg1: tensor<{args.c_out}x{args.c_in}x3x3xf32>, %arg2: tensor<{args.c_out}xf32>) -> tensor<1x{args.c_out}x{args.h}x{args.w}xf32> {{
    %0 = gsnn.conv2d %arg0, %arg1, %arg2 {{gsnn.block_name = "conv3x3_bias", gsnn.original_block_name = "conv3x3_bias", gsnn.bias_symbol = "G.conv3x3_bias_bias", gsnn.weight_symbol = "G.conv3x3_bias_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64}} : tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, tensor<{args.c_out}x{args.c_in}x3x3xf32>, tensor<{args.c_out}xf32> -> tensor<1x{args.c_out}x{args.h}x{args.w}xf32>
    return %0 : tensor<1x{args.c_out}x{args.h}x{args.w}xf32>
  }}
}}
'''
    (root / "case.mlir").write_text(mlir, encoding="ascii")
    (root / "input.bin").write_bytes(x.astype("<f2", copy=False).tobytes())
    (root / "expected.bin").write_bytes(expected.astype("<f2", copy=False).tobytes())

    metadata = {
        "shape_input": [1, args.c_in, args.h, args.w],
        "shape_output": [1, args.c_out, args.h, args.w],
        "input_addr": args.input_addr,
        "output_addr": args.output_addr,
        "input_elements": int(x.size),
        "output_elements": int(expected.size),
        "output_min": float(expected.min()),
        "output_max": float(expected.max()),
        "weight_halfwords": int(weight_codes.size),
        "bias_halfwords": int(bias_codes.size),
    }
    (root / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for name in ("case.mlir", "weights_bundle.s", "input.bin", "expected.bin", "meta.json"):
        path = root / name
        print(f"{name} size={path.stat().st_size} sha256={sha256(path)}")
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
