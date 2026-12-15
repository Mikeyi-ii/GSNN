#!/usr/bin/env python3
"""Unpack a teacher GSNN fixture and compare it with a NumPy convolution."""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np


def parse_words_with_addresses(path: Path) -> dict[int, int]:
    words: dict[int, int] = {}
    current: int | None = None
    for line in path.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"\.=\s*0x([0-9a-fA-F]+)", line.strip())
        if match:
            current = int(match.group(1), 16)
            continue
        match = re.fullmatch(r"\.word\s+0x([0-9a-fA-F]+)", line.strip())
        if match and current is not None:
            words[current] = int(match.group(1), 16)
            current += 4
    return words


def words_to_halfwords(words: dict[int, int], offset: int, size: int) -> np.ndarray:
    payload = b"".join(
        struct.pack("<I", words[address])
        for address in range(offset, offset + size, 4)
    )
    return np.frombuffer(payload, dtype="<u2")


def unpack_weights(
    codes: np.ndarray, c_in: int, c_out: int, kernel: int
) -> tuple[np.ndarray, int]:
    local_channels = (c_in + 7) // 8
    halfwords_per_local = 16 if kernel == 3 else 1
    actual_halfwords = 8 * c_out * local_channels * halfwords_per_local
    if codes.size < actual_halfwords:
        raise SystemExit(
            f"weight payload halfwords {codes.size} < actual {actual_halfwords}"
        )

    weights = np.zeros((c_out, c_in, kernel, kernel), dtype=np.float16)
    for slice_index in range(8):
        for oc in range(c_out):
            for local_channel in range(local_channels):
                ic = local_channel * 8 + slice_index
                if ic >= c_in:
                    continue
                base = (
                    (slice_index * c_out + oc) * local_channels
                    + local_channel
                ) * halfwords_per_local
                taps = codes[base : base + kernel * kernel]
                weights[oc, ic] = taps.reshape(kernel, kernel).view(np.float16)
    return weights, actual_halfwords


def unpack_bias(codes: np.ndarray, c_out: int) -> np.ndarray:
    if codes.size != c_out * 8:
        raise SystemExit(f"bias halfwords {codes.size} != {c_out * 8}")
    return codes.reshape(c_out, 8)[:, 0].view(np.float16)


def numpy_conv(
    x: np.ndarray, weights: np.ndarray, bias: np.ndarray, relu: bool
) -> np.ndarray:
    c_out = weights.shape[0]
    kernel = weights.shape[2]
    height = x.shape[2]
    width = x.shape[3]
    pad = kernel // 2
    padded = np.pad(
        x.astype(np.float32),
        ((0, 0), (0, 0), (pad, pad), (pad, pad)),
    )
    output = np.zeros((1, c_out, height, width), dtype=np.float32)
    for ky in range(kernel):
        for kx in range(kernel):
            patch = padded[:, :, ky : ky + height, kx : kx + width]
            output += np.tensordot(
                patch,
                weights[:, :, ky, kx].astype(np.float32),
                axes=([1], [1]),
            ).transpose(0, 3, 1, 2)
    output += bias.astype(np.float32).reshape(1, c_out, 1, 1)
    if relu:
        output = np.maximum(output, 0.0)
    return output.astype(np.float16)


def verify(root: Path, minimum_correlation: float) -> bool:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    c_in, h, w = meta["shape_input"][1:]
    c_out = meta["shape_output"][1]
    kernel = int(meta["kernel"])
    words = parse_words_with_addresses(root / "weights_bundle.s")

    weight_codes = words_to_halfwords(
        words, 0, int(meta["weight_bytes"])
    )
    bias_codes = words_to_halfwords(
        words, int(meta["bias_offset"]), int(meta["bias_bytes"])
    )
    weights, actual_weight_halfwords = unpack_weights(
        weight_codes, c_in, c_out, kernel
    )
    bias = unpack_bias(bias_codes, c_out)
    tail_is_zero = bool(np.all(weight_codes[actual_weight_halfwords:] == 0))

    x = np.fromfile(root / "input.bin", dtype="<f2").reshape(1, c_in, h, w)
    expected = np.fromfile(root / "expected.bin", dtype="<f2").reshape(
        1, c_out, h, w
    )
    actual = numpy_conv(
        x, weights, bias, meta.get("activation") == "relu"
    )
    expected_flat = expected.reshape(-1)
    actual_flat = actual.reshape(-1)
    exact = int(
        np.count_nonzero(
            actual_flat.view(np.uint16) == expected_flat.view(np.uint16)
        )
    )
    correlation = float(
        np.corrcoef(
            actual_flat.astype(np.float64), expected_flat.astype(np.float64)
        )[0, 1]
    )
    delta = actual_flat.astype(np.float32) - expected_flat.astype(np.float32)
    mean_abs = float(np.mean(np.abs(delta)))
    max_abs = float(np.max(np.abs(delta)))

    print(
        f"{root.name} cin={c_in} cout={c_out} k={kernel} "
        f"allocated_halfwords={weight_codes.size} "
        f"actual_weight_halfwords={actual_weight_halfwords} "
        f"tail_zero={int(tail_is_zero)} "
        f"exact={exact}/{expected_flat.size} corr={correlation:.9f} "
        f"mean_abs={mean_abs:.8g} max_abs={max_abs:.8g}"
    )
    ok = tail_is_zero and correlation >= minimum_correlation
    print(f"{'PASS' if ok else 'FAIL'} {root.name} numpy_match")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--min-correlation", type=float, default=0.95)
    args = parser.parse_args()
    results = [
        verify(path.resolve(), args.min_correlation) for path in args.fixtures
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())