from __future__ import annotations

import re
import struct
from collections.abc import Iterable, Sequence


DEFAULT_CHUNK_WORDS = 8

_HWORD_RE = re.compile(r"^\s*\.hword\s+(0x[0-9a-fA-F]+|\d+)")

_PACKINGS: dict[str, tuple[int, ...]] = {
    "identity": (0, 1, 2, 3, 4, 5, 6, 7),
    "reverse8": (7, 6, 5, 4, 3, 2, 1, 0),
    "swap4": (4, 5, 6, 7, 0, 1, 2, 3),
    "reverse_each4": (3, 2, 1, 0, 7, 6, 5, 4),
    "pair_swap": (1, 0, 3, 2, 5, 4, 7, 6),
    "even_then_odd": (0, 2, 4, 6, 1, 3, 5, 7),
    "odd_then_even": (1, 3, 5, 7, 0, 2, 4, 6),
    "reverse_pairs": (6, 7, 4, 5, 2, 3, 0, 1),
    "inner_swap2": (2, 3, 0, 1, 6, 7, 4, 5),
    "outer_interleave": (0, 1, 4, 5, 2, 3, 6, 7),
    "middle_swap": (0, 1, 6, 7, 4, 5, 2, 3),
}


def available_packings() -> list[str]:
    return list(_PACKINGS.keys())


def packing_permutation(name: str, chunk_words: int = DEFAULT_CHUNK_WORDS) -> tuple[int, ...]:
    if chunk_words != DEFAULT_CHUNK_WORDS:
        raise ValueError(f"Only {DEFAULT_CHUNK_WORDS}-word chunk packings are supported, got {chunk_words}")
    try:
        return _PACKINGS[name]
    except KeyError as exc:
        supported = ", ".join(available_packings())
        raise ValueError(f"Unknown GSNN replay packing {name!r}; supported: {supported}") from exc


def inverse_permutation(permutation: Sequence[int]) -> tuple[int, ...]:
    inverse = [0] * len(permutation)
    for index, source_index in enumerate(permutation):
        inverse[source_index] = index
    return tuple(inverse)


def inverse_packing_name(name: str, chunk_words: int = DEFAULT_CHUNK_WORDS) -> str | None:
    inverse = inverse_permutation(packing_permutation(name, chunk_words))
    for candidate_name, candidate_perm in _PACKINGS.items():
        if candidate_perm == inverse:
            return candidate_name
    return None


def apply_permutation(values: Sequence[int], permutation: Sequence[int], chunk_words: int = DEFAULT_CHUNK_WORDS) -> list[int]:
    transformed: list[int] = []
    for start in range(0, len(values), chunk_words):
        chunk = list(values[start : start + chunk_words])
        if len(chunk) != chunk_words:
            transformed.extend(chunk)
            continue
        transformed.extend(chunk[index] for index in permutation)
    return transformed


def apply_packing(values: Sequence[int], name: str, chunk_words: int = DEFAULT_CHUNK_WORDS) -> list[int]:
    permutation = packing_permutation(name, chunk_words)
    return apply_permutation(values, permutation, chunk_words)


def parse_hword_lines(lines: Iterable[str]) -> list[int]:
    values: list[int] = []
    for line in lines:
        match = _HWORD_RE.match(line)
        if match:
            values.append(int(match.group(1), 0) & 0xFFFF)
    return values


def format_hword_lines(values: Iterable[int], include_comment: bool = True) -> list[str]:
    lines: list[str] = []
    for value in values:
        rendered = f".hword 0x{value & 0xFFFF:04X}"
        if include_comment:
            fp16_value = struct.unpack("<e", struct.pack("<H", value & 0xFFFF))[0]
            rendered += f" # {fp16_value:.17e}"
        lines.append(rendered)
    return lines
