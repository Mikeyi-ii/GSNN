from __future__ import annotations

import struct
from pathlib import Path

from compiler.gsnn_ir import ConvBlock, LoweredProgram
import os

from compiler.teacher_layout import teacher_memory_address


def _teacher_pins_enabled() -> bool:
    """Pin weight/bias blobs at the vendor reference addresses.

    The reference ``.full.s`` spreads each blob to a power-of-two aligned
    address (layer1 weight lands at 0x064D1000), which inflates the image from
    ~17 MB of payload to ~167 MB of mostly-zero memory.  The reference *GNX*
    that ships with the project stores the same blobs compactly starting at
    0x000C2400.  Compact layout is the default; set ``GSNN_TEACHER_PINS=1`` to
    reproduce the spread layout for byte-comparison experiments.
    """
    flag = os.getenv("GSNN_TEACHER_PINS", "").strip().lower()
    return flag in {"1", "true", "yes", "on", "teacher", "legacy"}

from compiler.weight_packing import pack_conv_biases_teacher, pack_conv_weights


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _symbol_name(name: str) -> str:
    chars = []
    for char in name:
        chars.append(char if char.isalnum() or char == "_" else "_")
    return "".join(chars)


def _artifact_stem(name: str) -> str:
    chars = []
    for char in name:
        chars.append(char if char.isalnum() or char in {"_", "-", "."} else "_")
    return "".join(chars)


def _hex_half(value: float) -> str:
    bits = struct.unpack("<H", struct.pack("<e", _float32(value)))[0]
    return f"0x{bits:04X}"


def _load_values(path: str, element_count: int) -> list[float]:
    data_path = Path(path)
    if data_path.suffix == ".npy":
        import numpy as np  # type: ignore

        return [float(value) for value in np.load(data_path).reshape(-1)]

    raw = data_path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"Unsupported raw tensor payload {path}: byte count {len(raw)} is not a multiple of 4")
    values = [float(value[0]) for value in struct.iter_unpack("<f", raw)]
    if element_count and len(values) != element_count:
        raise ValueError(f"Tensor payload size mismatch for {path}: expected {element_count}, got {len(values)}")
    return values


def _shape_numel(shape: list[int | str]) -> int:
    total = 1
    for dim in shape:
        if not isinstance(dim, int):
            raise ValueError(f"Dynamic dimension {dim!r} is not supported for placeholder data emit")
        total *= dim
    return total


# ---------------------------------------------------------------------------
# Deterministic external-memory layout helpers.
#
# The vendor gsnn-as and our as.py disagree on what ".balign n" means:
# as-syntax.txt says "pad with 0s till the current location is a multiple of
# n" (a no-op when the location is already aligned), while the shipped vendor
# binary advances to the *next strict* multiple and therefore always pads.
# They diverge even harder when a .balign is the first statement after
# .memory.  To keep every image we emit byte-for-byte reproducible under both
# assemblers we never use .balign inside a .memory region: the target address
# is written out literally with ".= 0x%08X".
# ---------------------------------------------------------------------------
MEMORY_ALIGN = 32


def align_up(value: int, align: int) -> int:
    return -(-value // align) * align


def _values(text: str) -> list[str]:
    """Value tokens of a data directive, minus the opcode and any comment."""
    return text.split("#", 1)[0].replace(",", " ").split()[1:]


def measure_lines(lines: list[str]) -> int:
    """Byte width occupied by the data directives inside *lines*."""
    total = 0
    for line in lines:
        s = line.strip()
        vals = _values(s)
        if s.startswith((".hword", ".half")):
            total += 2 * len(vals)
        elif s.startswith((".word", ".float")):
            total += 4 * len(vals)
        elif s.startswith(".fill"):
            # ".fill <count>,<value>" stores 4-byte items;
            # ".fill <count>,<size>,<value>" honours the explicit size.
            total += int(vals[0], 0) * (int(vals[1], 0) if len(vals) >= 3 else 4)
    return total


def place_in_memory(lines: list[str], offset: int, align: int = MEMORY_ALIGN) -> int:
    """Pin the following data at an explicit address; return that address."""
    target = align_up(offset, align)
    lines.append(f".= 0x{target:08X}")
    return target


def _fill_lines(symbol: str, element_count: int) -> tuple[list[str], int]:
    """Zero-filled placeholder payload for a tensor that is not materialized.

    Returns the directive lines (without the address pin) and their byte width.
    """
    word_count = element_count // 2
    has_odd_tail = (element_count % 2) == 1
    lines = [symbol]
    if word_count:
        lines.append(f".fill {word_count},0")
    if has_odd_tail:
        lines.append(".hword 0x0000")
    return lines, 4 * word_count + (2 if has_odd_tail else 0)


def emit_data_includes_with_metadata(
    program: LoweredProgram, out_dir: str
) -> tuple[list[str], int]:
    """Emit the external-memory (``.memory``) weight/bias bundle.

    Every tensor is pinned with an explicit ``.= 0x........`` so the resulting
    image is identical under our ``as.py`` and the vendor ``gsnn-as``.

    Returns the written files and the 32-byte-aligned address immediately after
    the final constant. The address is a target ABI input for tensor layout:
    input and intermediate tensors must start at or beyond it.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    bundle_lines = ["# Combined GSNN weight/bias data bundle", ".memory", ""]
    template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    cursor = {"offset": 0}

    def pin(lines: list[str], symbol: str) -> int:
        """Append the address assignment for *symbol* and report the address.

        Default (compact) layout continues the current ``.memory`` stream with
        ``.balign 32`` exactly like the vendor ``.full.s``.  That places the
        weight region right after whatever the build already preloaded (the
        validation bundle puts the head inputs/outputs at 0x00080000..0x000C2400,
        so the first weight lands at 0x000C2400, matching the reference GNX).
        Absolute ``.= 0x...`` pins are only emitted for the opt-in teacher map.
        """
        teacher = teacher_memory_address(symbol) if _teacher_pins_enabled() else None
        target = teacher if teacher is not None else cursor["offset"]
        # The vendor assembler treats .balign as "advance to the next strict
        # multiple", while our as.py treats it as normal alignment.  That makes
        # every .balign in .memory shift subsequent symbols differently under
        # the two assemblers.  Emit the absolute location instead so both
        # tools resolve the same symbol addresses.
        return place_in_memory(lines, target)

    for block in program.blocks:
        if not isinstance(block, ConvBlock):
            continue

        symbol = _symbol_name(block.name)
        artifact_stem = _artifact_stem(block.name)
        template_name = template_by_name.get(block.name)
        skip_weight_pack = "weight_pack=none" in block.notes
        weight_file = out_path / f"{artifact_stem}.weight.inc"
        if block.materialized_weight_path:
            weight = _load_values(block.materialized_weight_path, _shape_numel(block.weight_shape))
            kernel_pad_needed = (
                len(block.weight_shape) == 4
                and int(block.weight_shape[2]) == 3
                and int(block.weight_shape[3]) == 3
            )
            if (not skip_weight_pack) or kernel_pad_needed or _teacher_pins_enabled():
                weight = pack_conv_weights(block, weight, template_name)
            lines: list[str] = []
            start = pin(lines, f"G.{symbol}_weight")
            lines.append(f"G.{symbol}_weight:")
            for value in weight:
                lines.append(f".hword {_hex_half(value)}")
            start += measure_lines(lines)
        else:
            if not block.weight_shape:
                continue
            lines = []
            start = pin(lines, f"G.{symbol}_weight")
            payload, width = _fill_lines(f"G.{symbol}_weight:", _shape_numel(block.weight_shape))
            lines.extend(payload)
            start += width
        cursor["offset"] = start
        weight_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(weight_file))
        bundle_lines.extend(lines)
        bundle_lines.append("")

        if block.materialized_bias_path or block.bias_shape:
            bias_file = out_path / f"{artifact_stem}.bias.inc"
            if block.materialized_bias_path:
                bias = _load_values(block.materialized_bias_path, _shape_numel(block.bias_shape or []))
                lines = []
                start = pin(lines, f"G.{symbol}_bias")
                lines.append(f"G.{symbol}_bias:")
                # The legacy input loader always fetches bias in
                # teacher-style per-slice groups (each value repeated 8x and
                # padded to a 16-halfword boundary).  This layout is part of
                # the template ABI, not merely an artifact of pinned memory.
                if (
                    teacher_memory_address(f"G.{symbol}_bias") is not None
                    or (template_name or "").startswith(("conv1x1_", "conv3x3_"))
                ):
                    bias = pack_conv_biases_teacher(block, bias, template_name)
                for value in bias:
                    lines.append(f".hword {_hex_half(value)}")
                start += measure_lines(lines)
            else:
                lines = []
                start = pin(lines, f"G.{symbol}_bias")
                payload, width = _fill_lines(f"G.{symbol}_bias:", _shape_numel(block.bias_shape or []))
                lines.extend(payload)
                start += width
            cursor["offset"] = start
            bias_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(str(bias_file))
            bundle_lines.extend(lines)
            bundle_lines.append("")

    bundle_path = out_path / "weights_bundle.s"
    bundle_path.write_text("\n".join(bundle_lines), encoding="utf-8")
    written.append(str(bundle_path))

    constant_memory_end = align_up(cursor["offset"], MEMORY_ALIGN)
    return written, constant_memory_end


def emit_data_includes(program: LoweredProgram, out_dir: str) -> list[str]:
    """Emit the external-memory bundle and return only the generated paths."""
    written, _ = emit_data_includes_with_metadata(program, out_dir)
    return written
