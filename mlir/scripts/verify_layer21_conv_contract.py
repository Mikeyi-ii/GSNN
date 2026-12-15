#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

BANKS = {f"bank_{i:x}": i * 0x4000 for i in range(16)}
BANKS.update({str(i * 0x4000): i * 0x4000 for i in range(16)})


def number(token: str) -> int:
    token = token.strip()
    if token in BANKS:
        return BANKS[token]
    try:
        return int(token, 0)
    except ValueError:
        return -1


def table_words(text: str, label: str, width: int = 16) -> list[int]:
    marker = f"L.{label}:"
    if marker not in text:
        raise AssertionError(f"missing table {marker}")
    body = text.split(marker, 1)[1]
    ends = [position for position in (body.find(".balign"), body.find("\n.text")) if position >= 0]
    if ends:
        body = body[: min(ends)]
    words = [number(word) for word in re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)]
    if len(words) > width:
        raise AssertionError(f"{label}: {len(words)} words exceeds table width {width}")
    return words + [0] * (width - len(words))


def expect(words: list[int], index: int, value: int, label: str) -> None:
    if len(words) != 16:
        raise AssertionError(f"{label}: expected 16 words, got {len(words)}")
    if words[index] != value:
        raise AssertionError(
            f"{label}[{index}]: got 0x{words[index]:x}, expected 0x{value:x}"
        )


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_layer21_conv_contract.py ASSEMBLY")
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    if "L.f_input_wv_glb_1bank_d_w_K3x3_b_be" not in text:
        raise AssertionError("layer21 must select f_input_wv_glb_1bank_d_w_K3x3_b_be")
    if "# resource: i_wv_glb_1bank_d_w_K3x3_b.s" not in text:
        raise AssertionError("layer21 must include i_wv_glb_1bank_d_w_K3x3_b.s")
    if "L.f_glb_ps_K3x3_wv_s1_b_be" not in text:
        raise AssertionError("layer21 must select f_glb_ps_K3x3_wv_s1_b_be")
    if "# resource: f_glb_ps_K3x3_wv_s1_b.s" not in text:
        raise AssertionError("layer21 must include f_glb_ps_K3x3_wv_s1_b.s")
    stem = "layer21_contract_spatial_tile_00"
    input_words = table_words(text, f"{stem}_input_table")
    filter_words = table_words(text, f"{stem}_filter_table")
    post_words = table_words(text, f"{stem}_post_table")
    output_words = table_words(text, f"{stem}_output_table")

    input_expected = {
        0: 384, 2: 0x0000, 4: 0x10000, 5: 0x18000, 6: 0x5FF,
        7: 0x0F, 8: 256, 10: 0x28000, 11: 16, 12: 512,
        13: 0x1F, 14: 0x3F, 15: 0,
    }
    filter_expected = {
        0: 384, 1: 256, 2: 0x0000, 3: 0x10000, 4: 0x18000, 5: 32,
        6: 0x2C000, 7: 0x34000, 8: 0x30000, 9: 0x28000,
        10: 32, 11: 512, 12: 2,
    }
    post_expected = {
        0: 0x2C000, 1: 0x34000, 2: 63, 3: 8, 4: 0x38000,
        5: 0x3C000, 6: 256, 7: 16, 8: 16,
    }
    output_expected = {
        0: 0x38000, 1: 0x3C000, 3: 8, 4: 31, 5: 256,
    }
    for index, value in input_expected.items():
        expect(input_words, index, value, "input")
    for index, value in filter_expected.items():
        expect(filter_words, index, value, "filter")
    for index, value in post_expected.items():
        expect(post_words, index, value, "post")
    for index, value in output_expected.items():
        expect(output_words, index, value, "output")
    print("layer21_conv_contract=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
