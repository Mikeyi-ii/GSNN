#!/usr/bin/env python3
"""Recompute the 26-block BN-folding comparison from archived GNX artifacts.

The script intentionally reads only the GNX files supplied on the command line.
It reports halfword-exact matches over the complete packed memory-symbol spans
for the 26 convolution weight/bias blocks (13 convolution layers x 2 tensors).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_SIZE = 20
SECTION_SIZE = 24


@dataclass(frozen=True)
class MemorySymbol:
    address: int
    size: int
    name: str
    data: bytes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"unexpected EOF: wanted {size} bytes, got {len(data)}")
    return data


def _parse_memory_symbols(path: Path) -> tuple[int, int, dict[int, MemorySymbol]]:
    with path.open("rb") as handle:
        magic = _read_exact(handle, 4)
        if magic != b"\x7fGNF":
            raise ValueError(f"{path}: bad GNX magic {magic!r}")
        version, file_type, header_size = struct.unpack("<IHH", _read_exact(handle, 8))
        if version != 1 or file_type != 2 or header_size != HEADER_SIZE:
            raise ValueError(
                f"{path}: unsupported GNX header version={version} type={file_type} hsize={header_size}"
            )
        section_count, section_size, section_offset = struct.unpack("<HH I", _read_exact(handle, 8))
        if section_size != SECTION_SIZE:
            raise ValueError(f"{path}: unsupported section size {section_size}")

        handle.seek(section_offset)
        sections = []
        for _ in range(section_count):
            engine, _section, offset, size, address, sym_count, sym_offset = struct.unpack(
                "<HHIIIII", _read_exact(handle, SECTION_SIZE)
            )
            sections.append((engine, offset, size, address, sym_count, sym_offset))

        memory = next((item for item in sections if item[0] == 0xFFFF), None)
        if memory is None:
            raise ValueError(f"{path}: missing memory section")
        _engine, offset, size, start, sym_count, sym_offset = memory

        handle.seek(offset)
        contents = _read_exact(handle, size)
        handle.seek(sym_offset)
        syms = []
        for _ in range(sym_count):
            entry_size = struct.unpack("<H", _read_exact(handle, 2))[0]
            address = struct.unpack("<I", _read_exact(handle, 4))[0]
            name_bytes = _read_exact(handle, entry_size - 6)
            name = name_bytes.split(b"\0", 1)[0].decode("utf-8", errors="replace")
            syms.append((address, name))

    syms.sort(key=lambda item: item[0])
    symbols: dict[int, MemorySymbol] = {}
    for index, (address, name) in enumerate(syms):
        next_address = syms[index + 1][0] if index + 1 < len(syms) else start + size
        lo = address - start
        hi = next_address - start
        symbols[address] = MemorySymbol(address=address, size=max(0, hi - lo), name=name, data=contents[lo:hi])
    return start, size, symbols


def _is_parameter_block(name: str) -> bool:
    return name.startswith("G.layer") and (name.endswith("_weight") or name.endswith("_bias"))


def _compare(before_path: Path, after_path: Path, reference_path: Path) -> dict:
    _bs, _bl, before = _parse_memory_symbols(before_path)
    _as, _al, after = _parse_memory_symbols(after_path)
    _rs, _rl, reference = _parse_memory_symbols(reference_path)

    blocks = []
    total = before_match = after_match = 0
    exact_before = exact_after = 0
    delta_counts: Counter[int] = Counter()

    for address, before_sym in sorted(before.items()):
        if not _is_parameter_block(before_sym.name):
            continue
        if address not in after or address not in reference:
            continue
        after_sym = after[address]
        ref_sym = reference[address]
        before_words = np.frombuffer(before_sym.data, dtype="<u2")
        after_words = np.frombuffer(after_sym.data, dtype="<u2")
        ref_words = np.frombuffer(ref_sym.data, dtype="<u2")
        count = min(len(before_words), len(after_words), len(ref_words))

        b_eq = int(np.count_nonzero(before_words[:count] == ref_words[:count]))
        a_eq = int(np.count_nonzero(after_words[:count] == ref_words[:count]))
        a_mismatch = after_words[:count] != ref_words[:count]
        deltas = after_words[:count][a_mismatch].astype(np.int32) - ref_words[:count][a_mismatch].astype(np.int32)
        block_deltas = Counter(int(value) for value in deltas.tolist())
        delta_counts.update(block_deltas)

        total += count
        before_match += b_eq
        after_match += a_eq
        exact_before += int(b_eq == count)
        exact_after += int(a_eq == count)
        blocks.append(
            {
                "name": before_sym.name,
                "address": f"0x{address:08X}",
                "halfwords": count,
                "before_matches": b_eq,
                "before_mismatches": count - b_eq,
                "before_match_rate": b_eq / count if count else 0.0,
                "after_matches": a_eq,
                "after_mismatches": count - a_eq,
                "after_match_rate": a_eq / count if count else 0.0,
                "exact_before": b_eq == count,
                "exact_after": a_eq == count,
                "after_delta_counts": {str(key): value for key, value in sorted(block_deltas.items())},
            }
        )

    return {
        "inputs": {
            "before": {"sha256": _sha256(before_path)},
            "after": {"sha256": _sha256(after_path)},
            "reference": {"sha256": _sha256(reference_path)},
        },
        "comparison_scope": (
            "Complete packed memory-symbol spans for 26 convolution weight/bias blocks "
            "(13 convolution layers x 2 tensors), compared as little-endian FP16 halfwords."
        ),
        "block_count": len(blocks),
        "total_halfwords": total,
        "before": {
            "matching_halfwords": before_match,
            "matching_rate": before_match / total if total else 0.0,
            "exact_blocks": exact_before,
        },
        "after": {
            "matching_halfwords": after_match,
            "matching_rate": after_match / total if total else 0.0,
            "exact_blocks": exact_after,
            "residual_mismatches": total - after_match,
            "residual_delta_counts": {str(key): value for key, value in sorted(delta_counts.items())},
        },
        "blocks": blocks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path, help="pre-epsilon candidate GNX")
    parser.add_argument("--after", required=True, type=Path, help="epsilon=1e-5 candidate GNX")
    parser.add_argument("--reference", required=True, type=Path, help="reference deployment GNX")
    parser.add_argument("--out", required=True, type=Path, help="output JSON path")
    args = parser.parse_args()

    report = _compare(args.before, args.after, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        "PARAMETER_COMPARE "
        f"blocks={report['block_count']} total={report['total_halfwords']} "
        f"before={report['before']['matching_rate']:.8f} ({report['before']['exact_blocks']}/26) "
        f"after={report['after']['matching_rate']:.8f} ({report['after']['exact_blocks']}/26) "
        f"residual={report['after']['residual_mismatches']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
