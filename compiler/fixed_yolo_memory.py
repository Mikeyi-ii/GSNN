from __future__ import annotations

import io
import re
from collections.abc import Iterable
from typing import TextIO

from compiler.teacher_layout import (
    TEACHER_MEMORY_END_ADDR,
    TEACHER_MEMORY_SYMBOL_ADDRS,
    TEACHER_MEMORY_SYMBOL_NAMES,
)

_LABEL_RE = re.compile(r"^(G\.[A-Za-z0-9_]+):$")
_DATA_DIRECTIVES = (".byte", ".hword", ".word", ".half", ".float", ".fill")


def _value_count(text: str) -> list[str]:
    body = text.split("#", 1)[0].replace(",", " ").split()
    return body[1:]


def _measure(lines: Iterable[str]) -> int:
    total = 0
    for line in lines:
        stripped = line.strip()
        values = _value_count(stripped)
        if stripped.startswith((".hword", ".half")):
            total += 2 * len(values)
        elif stripped.startswith((".word", ".float")):
            total += 4 * len(values)
        elif stripped.startswith(".byte"):
            total += len(values)
        elif stripped.startswith(".fill"):
            if len(values) not in {2, 3}:
                raise ValueError(f"malformed .fill directive: {line!r}")
            count = int(values[0], 0)
            width = int(values[1], 0) if len(values) == 3 else 4
            total += count * width
        elif stripped:
            raise ValueError(f"unsupported compact memory directive: {line!r}")
    return total


def write_fixed_yolo_memory_bundle(
    compact_bundle_lines: Iterable[str], input_bytes: bytes, output: TextIO
) -> dict[str, object]:
    """Stream a compact weight bundle into the fixed YOLO256 memory ABI.

    Payload bytes still come from the independently generated compact bundle
    and the independent input fixture. This function only applies the inferred
    board ABI: teacher symbol names, fixed addresses and zero-filled activation
    spans. Internal IR symbol names are exposed as assembler-only aliases and
    therefore do not enter the GNX symbol table.
    """

    expected_weights = {
        name
        for name in TEACHER_MEMORY_SYMBOL_NAMES
        if name.startswith("G.layer")
    }
    ordered = sorted(TEACHER_MEMORY_SYMBOL_ADDRS.items(), key=lambda item: item[1])
    next_address: dict[str, int] = {}
    for index, (name, address) in enumerate(ordered):
        next_address[name] = (
            ordered[index + 1][1] if index + 1 < len(ordered) else TEACHER_MEMORY_END_ADDR
        )

    input_end = next_address["G.d_data"]
    input_span = input_end - TEACHER_MEMORY_SYMBOL_ADDRS["G.d_data"]
    if len(input_bytes) > input_span:
        raise ValueError(
            f"fixed YOLO input fixture is too large: {len(input_bytes)} bytes"
        )

    output.write("# Fixed YOLO256 memory bundle\n.memory\n")
    for internal, target in sorted(
        TEACHER_MEMORY_SYMBOL_NAMES.items(),
        key=lambda item: TEACHER_MEMORY_SYMBOL_ADDRS[item[0]],
    ):
        if internal.startswith("G.layer"):
            output.write(f".symalias {internal},{target}\n")
    output.write("\n")
    output.write(f".= 0x{TEACHER_MEMORY_SYMBOL_ADDRS['G.d_data']:08X}\n")
    output.write("G.d_data:\n")
    for line in _emit_hwords(input_bytes):
        output.write(line + "\n")
    output.write("\n")

    active: str | None = None
    active_bytes = 0
    seen: set[str] = set()
    for raw in compact_bundle_lines:
        stripped = raw.strip()
        if stripped.startswith(".="):
            active = None
            continue
        match = _LABEL_RE.match(stripped)
        if match:
            label = match.group(1)
            if active is not None and active_bytes == 0:
                raise ValueError(f"compact memory symbol has no payload: {active}")
            active = label if label in expected_weights else None
            if active is None:
                continue
            if active in seen:
                raise ValueError(f"duplicate compact memory label: {active}")
            seen.add(active)
            active_bytes = 0
            output.write(f".= 0x{TEACHER_MEMORY_SYMBOL_ADDRS[active]:08X}\n")
            output.write(f"{TEACHER_MEMORY_SYMBOL_NAMES[active]}:\n")
            continue
        if active is None or not stripped:
            continue
        if not stripped.startswith(_DATA_DIRECTIVES):
            raise ValueError(f"unsupported data line for {active}: {raw!r}")
        active_bytes += _measure([stripped])
        if (
            TEACHER_MEMORY_SYMBOL_ADDRS[active] + active_bytes
            > next_address[active]
        ):
            raise ValueError(
                f"compact payload for {active} exceeds its fixed symbol span"
            )
        output.write(stripped + "\n")

    if active is not None and active_bytes == 0:
        raise ValueError(f"compact memory symbol has no payload: {active}")
    missing = sorted(expected_weights - seen)
    if missing:
        raise ValueError("missing compact weight/bias symbols: " + ", ".join(missing))
    output.write("\n")

    for internal, target in sorted(
        TEACHER_MEMORY_SYMBOL_NAMES.items(),
        key=lambda item: TEACHER_MEMORY_SYMBOL_ADDRS[item[0]],
    ):
        if internal == "G.d_data" or not internal.startswith("G.d_"):
            continue
        address = TEACHER_MEMORY_SYMBOL_ADDRS[internal]
        span = next_address[internal] - address
        if span <= 0 or span % 4:
            raise ValueError(f"activation symbol span is not word aligned: {internal}")
        output.write(f".= 0x{address:08X}\n")
        output.write(f"{target}:\n")
        output.write(f".fill 0x{span // 4:X},0x00000000\n\n")

    return {
        "input_bytes": len(input_bytes),
        "weight_bias_symbols": len(expected_weights),
        "total_symbols": len(TEACHER_MEMORY_SYMBOL_ADDRS),
        "memory_start": TEACHER_MEMORY_SYMBOL_ADDRS["G.d_data"],
        "memory_end": TEACHER_MEMORY_END_ADDR,
    }


def expand_fixed_yolo_memory_bundle(compact_bundle: str, input_bytes: bytes) -> str:
    output = io.StringIO()
    write_fixed_yolo_memory_bundle(compact_bundle.splitlines(), input_bytes, output)
    return output.getvalue()

def _emit_hwords(data: bytes) -> list[str]:
    if len(data) % 2:
        raise ValueError("fixed YOLO input fixture byte count must be even")
    values = [f"0x{int.from_bytes(data[index:index + 2], 'little'):04X}" for index in range(0, len(data), 2)]
    return [
        ".hword " + ",".join(values[index:index + 16])
        for index in range(0, len(values), 16)
    ]
