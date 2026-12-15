#!/usr/bin/env python3
"""Static integrity checks for teacher-derived GSNN fixture chains."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()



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

def fail(message: str) -> None:
    raise SystemExit(message)


def check_fixture(root: Path) -> dict:
    meta_path = root / "meta.json"
    case_path = root / "case.mlir"
    weight_path = root / "weights_bundle.s"
    input_path = root / "input.bin"
    expected_path = root / "expected.bin"
    for path in (meta_path, case_path, weight_path, input_path, expected_path):
        if not path.is_file():
            fail(f"missing fixture file: {path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    case = case_path.read_text(encoding="utf-8")
    bundle = weight_path.read_text(encoding="ascii", errors="strict")

    c_in = int(meta["shape_input"][1])
    c_out = int(meta["shape_output"][1])
    kernel = int(meta["kernel"])
    halfwords_per_kernel = 16 if kernel == 3 else 2
    expected_weight_bytes = 8 * ((c_in + 7) // 8) * c_out * halfwords_per_kernel * 2
    expected_bias_bytes = c_out * 8 * 2

    if int(meta["weight_bytes"]) != expected_weight_bytes:
        fail(f"{meta['name']}: weight_bytes={meta['weight_bytes']} expected={expected_weight_bytes}")
    if int(meta["bias_bytes"]) != expected_bias_bytes:
        fail(f"{meta['name']}: bias_bytes={meta['bias_bytes']} expected={expected_bias_bytes}")
    if input_path.stat().st_size != int(meta["input_elements"]) * 2:
        fail(f"{meta['name']}: input.bin size mismatch")
    if expected_path.stat().st_size != int(meta["output_elements"]) * 2:
        fail(f"{meta['name']}: expected.bin size mismatch")
    if sha256(input_path) != meta["input_sha256"]:
        fail(f"{meta['name']}: input SHA-256 mismatch")
    if sha256(expected_path) != meta["expected_sha256"]:
        fail(f"{meta['name']}: expected SHA-256 mismatch")

    weight_type = f"tensor<{c_out}x{c_in}x{kernel}x{kernel}xf32>"
    if weight_type not in case:
        fail(f"{meta['name']}: case.mlir missing matching weight type {weight_type}")
    if f"kernel_h = {kernel}" not in case or f"kernel_w = {kernel}" not in case:
        fail(f"{meta['name']}: case.mlir kernel attributes do not match metadata")
    if not re.search(r"gsnn\.weight_bytes = %d : i64" % expected_weight_bytes, case):
        fail(f"{meta['name']}: case.mlir weight byte attribute mismatch")
    if not re.search(r"gsnn\.bias_bytes = %d : i64" % expected_bias_bytes, case):
        fail(f"{meta['name']}: case.mlir bias byte attribute mismatch")

    weight_label = meta["name"] + "_weight"
    bias_label = meta["name"] + "_bias"
    if f"G.{weight_label}:" not in bundle:
        fail(f"{meta['name']}: weights_bundle.s missing {weight_label}")
    if f"G.{bias_label}:" not in bundle:
        fail(f"{meta['name']}: weights_bundle.s missing {bias_label}")
    bias_offset = int(meta["bias_offset"])
    if f".= 0x{bias_offset:08X}" not in bundle:
        fail(f"{meta['name']}: weights_bundle.s missing bias offset 0x{bias_offset:08X}")

    word_map = parse_words_with_addresses(weight_path)
    weight_words = expected_weight_bytes // 4
    weight_addresses = range(0, expected_weight_bytes, 4)
    if any(address not in word_map for address in weight_addresses):
        fail(f"{meta['name']}: weights_bundle.s is missing weight words")
    # The generated assembly stores payload in little-endian .word records.
    packed = b"".join(struct.pack("<I", word_map[address]) for address in weight_addresses)
    if len(packed) != expected_weight_bytes:
        fail(f"{meta['name']}: packed weight size mismatch")

    local_channels = (c_in + 7) // 8
    packed_halfwords_per_local = 16 if kernel == 3 else 1
    actual_weight_halfwords = 8 * local_channels * c_out * packed_halfwords_per_local
    actual_weight_bytes = actual_weight_halfwords * 2
    if actual_weight_bytes > expected_weight_bytes:
        fail(f"{meta['name']}: actual weight payload exceeds allocated weight region")
    if any(packed[actual_weight_bytes:]):
        fail(f"{meta['name']}: allocated weight tail is not zero")

    bias_addresses = range(bias_offset, bias_offset + expected_bias_bytes, 4)
    if any(address not in word_map for address in bias_addresses):
        fail(f"{meta['name']}: weights_bundle.s is missing bias words")
    bias_payload = b"".join(struct.pack("<I", word_map[address]) for address in bias_addresses)
    bias_codes = struct.unpack(f"<{c_out * 8}H", bias_payload)
    for oc in range(c_out):
        copies = bias_codes[oc * 8 : (oc + 1) * 8]
        if len(set(copies)) != 1:
            fail(f"{meta['name']}: bias channel {oc} is not replicated eight times")

    print(
        f"PASS {meta['name']} cin={c_in} cout={c_out} k={kernel} "
        f"weight_alloc={expected_weight_bytes} weight_actual={actual_weight_bytes} "
        f"bias={expected_bias_bytes} input_sha={meta['input_sha256'][:12]} "
        f"expected_sha={meta['expected_sha256'][:12]}"
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path, nargs="+")
    args = parser.parse_args()

    metas = [check_fixture(path.resolve()) for path in args.fixtures]
    for previous, current in zip(metas, metas[1:]):
        if previous["expected_sha256"] != current["input_sha256"]:
            fail(
                f"chain mismatch: {previous['name']}.expected_sha256 != "
                f"{current['name']}.input_sha256"
            )
        print(f"PASS chain {previous['name']} -> {current['name']}")
    print(f"PASS fixtures={len(metas)} chains={max(0, len(metas) - 1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
