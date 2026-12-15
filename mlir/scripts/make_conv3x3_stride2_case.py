#!/usr/bin/env python3
"""Generate a deterministic 3x3 stride-2 ReLU CPU fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_weights(weights: np.ndarray) -> np.ndarray:
    """Pack [slice][out][local-in][9 taps + 7 zeros]."""
    c_in, c_out = weights.shape[1], weights.shape[0]
    # The generic stride-2 filter walks all eight hardware slices even when
    # the model layer has fewer input channels. Missing slices must be zero.
    slice_count = 8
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


def golden(x: np.ndarray, weights: np.ndarray, bias: np.ndarray,
           stride: int, pad: int) -> np.ndarray:
    _, _, height, width = x.shape
    c_out = weights.shape[0]
    padded = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (height + 2 * pad - 3) // stride + 1
    out_w = (width + 2 * pad - 3) // stride + 1
    output = np.zeros((1, c_out, out_h, out_w), dtype=np.float32)
    for oy in range(out_h):
        for ox in range(out_w):
            patch = padded[:, :, oy * stride:oy * stride + 3,
                            ox * stride:ox * stride + 3]
            output[0, :, oy, ox] = np.tensordot(
                patch, weights.astype(np.float32),
                axes=([1, 2, 3], [1, 2, 3]))
    output += bias.astype(np.float32).reshape(1, c_out, 1, 1)
    return np.maximum(output, 0.0).astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--c-in", type=int, default=3)
    parser.add_argument("--c-out", type=int, default=16)
    parser.add_argument("--h", type=int, default=16)
    parser.add_argument("--w", type=int, default=16)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--pad", type=int, default=1)
    parser.add_argument("--constant-input", action="store_true")
    parser.add_argument("--single-tap", default="")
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
    if args.constant_input:
        x = np.ones_like(x)

    weights = np.empty((args.c_out, args.c_in, 3, 3), dtype=np.float16)
    for oc in range(args.c_out):
        for ic in range(args.c_in):
            for ky in range(3):
                for kx in range(3):
                    code = (oc + 2 * ic + 3 * ky + 5 * kx) % 7
                    weights[oc, ic, ky, kx] = np.float16((code - 3) * 0.125)
    bias = np.asarray(
        [np.float16((oc - args.c_out // 2) * 0.125) for oc in range(args.c_out)],
        dtype=np.float16,
    )
    if args.single_tap:
        oc, ic, ky, kx = (int(part) for part in args.single_tap.split(","))
        weights.fill(np.float16(0.0))
        weights[oc, ic, ky, kx] = np.float16(1.0)
        bias = np.zeros((args.c_out,), dtype=np.float16)
    expected = golden(x, weights, bias, args.stride, args.pad)
    out_h, out_w = expected.shape[2], expected.shape[3]

    weight_codes = pack_weights(weights)
    bias_codes = pack_bias(bias)
    if weight_codes.size != 8 * args.c_out * 16:
        raise AssertionError(weight_codes.size)

    lines = [
        "# G.conv3x3_relu_s2_weight",
        ".memory",
        ".= 0x00000000",
        "G.conv3x3_relu_s2_weight:",
    ]
    lines.extend(f".hword 0x{int(value):04X}" for value in weight_codes)
    lines.extend(["", ".= 0x00040000", "G.conv3x3_relu_s2_bias:"])
    lines.extend(f".hword 0x{int(value):04X}" for value in bias_codes)
    (root / "weights_bundle.s").write_text("\n".join(lines) + "\n", encoding="ascii")

    mlir = f'''module {{
  func.func @main_graph(%arg0: tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, %arg1: tensor<{args.c_out}x{args.c_in}x3x3xf32>, %arg2: tensor<{args.c_out}xf32>) -> tensor<1x{args.c_out}x{out_h}x{out_w}xf32> {{
    %0 = gsnn.conv2d %arg0, %arg1, %arg2 {{gsnn.block_name = "conv3x3_relu_s2", gsnn.original_block_name = "conv3x3_relu_s2", gsnn.bias_symbol = "G.conv3x3_relu_s2_bias", gsnn.weight_symbol = "G.conv3x3_relu_s2_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = {args.pad} : i64, pad_w = {args.pad} : i64, stride_h = {args.stride} : i64, stride_w = {args.stride} : i64, groups = 1 : i64, relu}} : tensor<1x{args.c_in}x{args.h}x{args.w}xf32>, tensor<{args.c_out}x{args.c_in}x3x3xf32>, tensor<{args.c_out}xf32> -> tensor<1x{args.c_out}x{out_h}x{out_w}xf32>
    return %0 : tensor<1x{args.c_out}x{out_h}x{out_w}xf32>
  }}
}}
'''
    (root / "case.mlir").write_text(mlir, encoding="ascii")
    (root / "input.bin").write_bytes(x.astype("<f2", copy=False).tobytes())
    (root / "expected.bin").write_bytes(expected.astype("<f2", copy=False).tobytes())

    metadata = {
        "shape_input": [1, args.c_in, args.h, args.w],
        "shape_output": [1, args.c_out, out_h, out_w],
        "stride": args.stride,
        "pad": args.pad,
        "input_elements": int(x.size),
        "output_elements": int(expected.size),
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
