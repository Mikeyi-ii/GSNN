#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SSA = r"%[A-Za-z0-9_.$-]+"
TENSOR_TYPE = r"tensor<[^>\n]+>"

EMPTY_RE = re.compile(rf"^\s*({SSA})\s*=\s*tensor\.empty\(\)\s*:\s*({TENSOR_TYPE})")
EXTRACT_RE = re.compile(
    rf"^\s*({SSA})\s*=\s*tensor\.extract_slice\s+({SSA})\s*"
    rf"\[([^\]]*)\]\s*\[([^\]]*)\]\s*\[([^\]]*)\]"
    rf"(?:\s*\{{([^}}]*)\}})?\s*:\s*{TENSOR_TYPE}\s+to\s+({TENSOR_TYPE})"
)
INSERT_RE = re.compile(
    rf"^\s*({SSA})\s*=\s*tensor\.insert_slice\s+({SSA})\s+into\s+({SSA})\s*"
    rf"\[([^\]]*)\]\s*\[([^\]]*)\]\s*\[([^\]]*)\]\s*:\s*"
    rf"{TENSOR_TYPE}\s+into\s+({TENSOR_TYPE})"
)
GSNN_OP_RE = re.compile(rf"^\s*({SSA})\s*=\s*gsnn\.([A-Za-z0-9_]+)\s+(.*)$")


@dataclass
class EmptyDef:
    line: int
    shape: tuple[int, ...]


@dataclass
class ExtractDef:
    line: int
    source: str
    attrs: str


@dataclass
class InsertDef:
    line: int
    source: str
    destination: str
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    result_type: str


@dataclass
class GsnnDef:
    line: int
    address: int
    size_bytes: int
    block_name: str


@dataclass
class MemoryRead:
    address: int
    size_bytes: int
    line: int
    operand: str
    symbol: str = ""
    consumer: str = ""
    covered_by: tuple[str, ...] = ()


@dataclass
class ActivationSymbol:
    name: str
    start: int
    end: int
    reads: int = 0
    read_bytes: int = 0
    writes: int = 0


@dataclass
class VerificationState:
    definitions: dict[str, object] = field(default_factory=dict)
    writes: list[tuple[int, int, int, str]] = field(default_factory=list)
    reads: list[MemoryRead] = field(default_factory=list)
    symbols: list[ActivationSymbol] = field(default_factory=list)


class VerificationError(RuntimeError):
    pass


def parse_int_list(text: str) -> tuple[int, ...]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    try:
        return tuple(int(item, 0) for item in values)
    except ValueError as exc:
        raise VerificationError(f"invalid integer list: [{text}]") from exc


def tensor_shape(type_text: str) -> tuple[int, ...]:
    match = re.fullmatch(r"tensor<([0-9]+(?:x[0-9]+)*)x[^>]+>", type_text)
    if not match:
        raise VerificationError(f"unsupported non-static tensor type: {type_text}")
    return tuple(int(item) for item in match.group(1).split("x"))


def attr_integer(attrs: str, name: str) -> int | None:
    match = re.search(rf"gsnn\.{re.escape(name)}\s*=\s*([0-9]+)", attrs)
    return int(match.group(1), 0) if match else None


def attr_string(attrs: str, name: str) -> str | None:
    match = re.search(rf'gsnn\.{re.escape(name)}\s*=\s*"([^"]*)"', attrs)
    return match.group(1) if match else None


def is_block_argument(value: str, block_arguments: set[str]) -> bool:
    return value in block_arguments


def trace_empty(value: str, definitions: dict[str, object]) -> str | None:
    seen: set[str] = set()
    while value not in seen:
        seen.add(value)
        definition = definitions.get(value)
        if isinstance(definition, EmptyDef):
            return value
        if isinstance(definition, ExtractDef):
            value = definition.source
            continue
        if isinstance(definition, InsertDef):
            value = definition.destination
            continue
        return None
    raise VerificationError(f"cyclic SSA initialization chain at {value}")


def value_is_initialized(value: str, definitions: dict[str, object], block_arguments: set[str]) -> bool:
    if is_block_argument(value, block_arguments):
        return True
    definition = definitions.get(value)
    if isinstance(definition, EmptyDef):
        return False
    if isinstance(definition, GsnnDef):
        return True
    if isinstance(definition, ExtractDef):
        return value_is_initialized(definition.source, definitions, block_arguments)
    if isinstance(definition, InsertDef):
        return value_is_initialized(definition.source, definitions, block_arguments)
    return False


def resolve_memory_read(
    value: str,
    line: int,
    definitions: dict[str, object],
    block_arguments: set[str],
) -> MemoryRead | None:
    seen: set[str] = set()
    while value not in seen:
        seen.add(value)
        if is_block_argument(value, block_arguments):
            return None
        definition = definitions.get(value)
        if definition is None:
            raise VerificationError(f"cannot resolve SSA value {value} at line {line}")
        if isinstance(definition, GsnnDef):
            return MemoryRead(definition.address, definition.size_bytes, line, value)
        if isinstance(definition, EmptyDef):
            raise VerificationError(
                f"activation read derives from uninitialized tensor.empty: {value} line={line}"
            )
        if isinstance(definition, ExtractDef):
            address = attr_integer(definition.attrs, "address")
            size_bytes = attr_integer(definition.attrs, "size_bytes")
            if address is not None or size_bytes is not None:
                if address is None or size_bytes is None or size_bytes <= 0:
                    raise VerificationError(
                        f"incomplete activation memory attributes at line {line}: {value}"
                    )
                if not value_is_initialized(definition.source, definitions, block_arguments):
                    empty = trace_empty(definition.source, definitions)
                    raise VerificationError(
                        "activation read derives from uninitialized tensor.empty: "
                        f"{empty or definition.source} line={line}"
                    )
                return MemoryRead(address, size_bytes, line, value)
            value = definition.source
            continue
        if isinstance(definition, InsertDef):
            if not value_is_initialized(value, definitions, block_arguments):
                empty = trace_empty(definition.destination, definitions)
                raise VerificationError(
                    "activation read derives from uninitialized tensor.empty: "
                    f"{empty or definition.destination} line={line}"
                )
            value = definition.source
            continue
        return None
    raise VerificationError(f"cyclic SSA memory chain at {value}")


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def range_is_covered(start: int, end: int, writes: list[tuple[int, int, int, str]]) -> bool:
    clipped = []
    for write_start, write_end, _line, _name in writes:
        left = max(start, write_start)
        right = min(end, write_end)
        if left < right:
            clipped.append((left, right))
    merged = merge_intervals(clipped)
    return bool(merged) and merged[0][0] == start and merged[0][1] == end


def symbol_for_address(symbols: list[ActivationSymbol], address: int) -> ActivationSymbol:
    candidates = [symbol for symbol in symbols if symbol.start <= address]
    if not candidates:
        raise VerificationError(f"activation address 0x{address:08X} has no symbol anchor")
    return max(candidates, key=lambda symbol: symbol.start)


def verify(mlir_path: Path, symbols_path: Path, memory_end: int) -> VerificationState:
    if memory_end <= 0:
        raise VerificationError("memory-end must be positive")
    raw_symbols = json.loads(symbols_path.read_text(encoding="utf-8"))
    anchor_addresses = {
        name: int(address)
        for name, address in raw_symbols.items()
        if name.startswith("G.d_") and name != "G.d_data"
    }
    if not anchor_addresses:
        raise VerificationError("memory symbols contain no activation anchors")
    ordered_all_symbols = sorted((int(address), name) for name, address in raw_symbols.items())
    next_address: dict[str, int] = {}
    for index, (address, name) in enumerate(ordered_all_symbols):
        next_address[name] = (
            ordered_all_symbols[index + 1][0]
            if index + 1 < len(ordered_all_symbols)
            else memory_end
        )
    symbols = [
        ActivationSymbol(name, address, min(next_address[name], memory_end))
        for name, address in sorted(anchor_addresses.items(), key=lambda item: item[1])
    ]
    activation_start = min(symbol.start for symbol in symbols)
    if activation_start >= memory_end:
        raise VerificationError("activation region start is not below memory-end")

    state = VerificationState(symbols=symbols)
    block_arguments: set[str] = set()
    lines = mlir_path.read_text(encoding="utf-8").splitlines()
    current_line = 0
    for current_line, line in enumerate(lines, start=1):
        func_match = re.match(r"^\s*func\.func\s+@\w+\((.*?)\).*", line)
        if func_match:
            block_arguments = set(re.findall(SSA, func_match.group(1)))

        empty_match = EMPTY_RE.match(line)
        if empty_match:
            state.definitions[empty_match.group(1)] = EmptyDef(
                current_line, tensor_shape(empty_match.group(2))
            )
            continue

        extract_match = EXTRACT_RE.match(line)
        if extract_match:
            state.definitions[extract_match.group(1)] = ExtractDef(
                current_line,
                extract_match.group(2),
                extract_match.group(6) or "",
            )
            continue

        insert_match = INSERT_RE.match(line)
        if insert_match:
            result = insert_match.group(1)
            source = insert_match.group(2)
            destination = insert_match.group(3)
            offsets = parse_int_list(insert_match.group(4))
            sizes = parse_int_list(insert_match.group(5))
            strides = parse_int_list(insert_match.group(6))
            empty = trace_empty(destination, state.definitions)
            if empty is not None:
                empty_def = state.definitions[empty]
                assert isinstance(empty_def, EmptyDef)
                full_insert = (
                    offsets == tuple(0 for _ in empty_def.shape)
                    and sizes == empty_def.shape
                    and strides == tuple(1 for _ in empty_def.shape)
                )
                if not full_insert:
                    raise VerificationError(
                        "unsupported non-full tensor.insert_slice into tensor.empty: "
                        f"result={result} line={current_line}"
                    )
                if not value_is_initialized(source, state.definitions, block_arguments):
                    raise VerificationError(
                        "tensor.insert_slice source is uninitialized: "
                        f"source={source} result={result} line={current_line}"
                    )
            state.definitions[result] = InsertDef(
                current_line,
                source,
                destination,
                offsets,
                sizes,
                strides,
                insert_match.group(7),
            )
            continue

        op_match = GSNN_OP_RE.match(line)
        if not op_match:
            continue
        result = op_match.group(1)
        op_name = op_match.group(2)
        body = op_match.group(3)
        brace = body.find("{")
        operand_text = body if brace < 0 else body[:brace]
        attrs = "" if brace < 0 else body[brace:]
        operands = re.findall(SSA, operand_text)
        address = attr_integer(attrs, "address")
        size_bytes = attr_integer(attrs, "size_bytes")
        if address is None or size_bytes is None or size_bytes <= 0:
            raise VerificationError(
                f"gsnn.{op_name} missing activation memory attributes at line {current_line}"
            )
        block_name = attr_string(attrs, "block_name") or result

        for operand in operands:
            read = resolve_memory_read(operand, current_line, state.definitions, block_arguments)
            if read is None or not (activation_start <= read.address < memory_end):
                continue
            if read.address + read.size_bytes > memory_end:
                raise VerificationError(
                    "activation read exceeds memory-end: "
                    f"address=0x{read.address:08X} bytes={read.size_bytes} line={current_line}"
                )
            if not range_is_covered(read.address, read.address + read.size_bytes, state.writes):
                symbol = symbol_for_address(state.symbols, read.address)
                raise VerificationError(
                    "uninitialized activation read: "
                    f"address=0x{read.address:08X} bytes={read.size_bytes} "
                    f"symbol={symbol.name} line={current_line}"
                )
            symbol = symbol_for_address(state.symbols, read.address)
            covering_names: list[str] = []
            for write_start, write_end, _write_line, write_name in state.writes:
                if max(read.address, write_start) < min(read.address + read.size_bytes, write_end):
                    if write_name not in covering_names:
                        covering_names.append(write_name)
            read.symbol = symbol.name
            read.consumer = block_name
            read.covered_by = tuple(covering_names)
            symbol.reads += 1
            symbol.read_bytes += read.size_bytes
            state.reads.append(read)

        if activation_start <= address < memory_end:
            state.writes.append((address, address + size_bytes, current_line, block_name))
            symbol = symbol_for_address(state.symbols, address)
            symbol.writes += 1
        state.definitions[result] = GsnnDef(current_line, address, size_bytes, block_name)

    if current_line == 0:
        raise VerificationError("MLIR file is empty")
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify activation write-before-read in laid-out GSNN MLIR")
    parser.add_argument("mlir", type=Path)
    parser.add_argument("--memory-symbols", type=Path, required=True)
    parser.add_argument("--memory-end", required=True)
    args = parser.parse_args()
    try:
        memory_end = int(args.memory_end, 0)
        state = verify(args.mlir, args.memory_symbols, memory_end)
    except (OSError, ValueError, json.JSONDecodeError, VerificationError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    activation_start = min(symbol.start for symbol in state.symbols)
    print(f"ACTIVATION_REGION start=0x{activation_start:08X} end=0x{memory_end:08X}")
    for symbol in state.symbols:
        print(
            f"SYMBOL {symbol.name} start=0x{symbol.start:08X} "
            f"writes={symbol.writes} reads={symbol.reads} read_bytes={symbol.read_bytes}"
        )
    for read in state.reads:
        covered_by = ",".join(read.covered_by) if read.covered_by else "<none>"
        print(
            f"READ address=0x{read.address:08X} bytes={read.size_bytes} "
            f"symbol={read.symbol} consumer={read.consumer} "
            f"covered_by={covered_by} line={read.line}"
        )
    covered_read_bytes = sum(read.size_bytes for read in state.reads)
    print(
        "ACTIVATION_LIVENESS=PASS "
        f"activation_symbols={len(state.symbols)} reads={len(state.reads)} "
        f"covered_read_bytes={covered_read_bytes} uninitialized_read_bytes=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
