#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

EXPECTED_SHA256 = "d160f6f1301f6ee9edcb5873c6a7addf4a5490dc4c99cdd2c06f72b1fbdc37f5"
EXPECTED_BIAS_COUNTS = {
    "G.fire2_squeeze1x1_bias": 128,
    "G.fire2_expand1x1_bias": 512,
    "G.fire2_expand3x3_bias": 512,
}
EXPECTED_WEIGHT_COUNTS = {
    "G.fire2_squeeze1x1_weight": 2048,
    "G.fire2_expand1x1_weight": 2048,
    "G.fire2_expand3x3_weight": 32768,
}


def _table_lines(lines: list[str], label: str) -> list[str]:
    marker = label + ":"
    try:
        start = lines.index(marker) + 1
    except ValueError as error:
        raise AssertionError(f"missing symbol: {label}") from error
    result: list[str] = []
    for line in lines[start:]:
        if re.match(r"^[A-Za-z_.][A-Za-z0-9_.]*:\s*$", line):
            break
        if line.startswith(".hword "):
            result.append(line)
    return result


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_fire2_weight_bundle.py <weights_bundle.s>")
    path = Path(sys.argv[1])
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8").splitlines()

    for label, expected_count in EXPECTED_WEIGHT_COUNTS.items():
        actual = len(_table_lines(lines, label))
        assert actual == expected_count, f"{label}: hwords={actual}, expected={expected_count}"
    for label, expected_count in EXPECTED_BIAS_COUNTS.items():
        table = _table_lines(lines, label)
        assert len(table) == expected_count, f"{label}: hwords={len(table)}, expected={expected_count}"
        words = [line.split(None, 1)[1] for line in table]
        for index in range(0, len(words), 8):
            assert len(set(words[index:index + 8])) == 1, f"{label}: group {index // 8} is not replicated 8x"

    assert digest == EXPECTED_SHA256, f"unexpected bundle sha256={digest}, expected={EXPECTED_SHA256}"
    print(f"weight_bundle_sha256={digest}")
    print("weight_bundle_bias_counts=128,512,512")
    print("weight_bundle_bias_replication=8x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
