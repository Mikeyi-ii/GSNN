#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

BANKS = {f"bank_{i:x}": i * 0x4000 for i in range(16)}


def word_value(token: str) -> int:
    token = token.strip()
    if token in BANKS:
        return BANKS[token]
    return int(token, 0)


def table_words(text: str, label: str) -> list[str]:
    marker = f"L.{label}:"
    if marker not in text:
        raise AssertionError(f"missing table {marker}")
    body = text.split(marker, 1)[1]
    ends = [pos for pos in (body.find(".balign"), body.find("\n.text")) if pos >= 0]
    if ends:
        body = body[: min(ends)]
    return re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)


def require(words: list[str], index: int, expected: int, label: str) -> None:
    actual = word_value(words[index])
    if actual != expected:
        raise AssertionError(
            f"{label}[{index}]: got 0x{actual:x}, expected 0x{expected:x}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("assembly", type=Path)
    parser.add_argument("stem")
    parser.add_argument("input_carrier")
    parser.add_argument("output_channel_counter", type=lambda value: int(value, 0))
    args = parser.parse_args()

    text = args.assembly.read_text(encoding="utf-8")
    input_words = table_words(text, f"{args.stem}_input_table")
    filter_words = table_words(text, f"{args.stem}_filter_table")
    carrier = word_value(args.input_carrier)
    require(input_words, 4, carrier, "input")
    require(filter_words, 3, carrier, "filter")
    require(
        input_words,
        13,
        args.output_channel_counter,
        "input",
    )
    print(f"conv1x1_table_abi={args.stem} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
