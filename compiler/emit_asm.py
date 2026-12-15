from __future__ import annotations

import os
from typing import Iterable
from pathlib import Path

from compiler.gsnn_ir import ConcatBlock, ConvBlock, EltwiseBlock, LoweredProgram, PoolBlock, UpsampleBlock
from compiler.gsnn_replay_layout import apply_packing, format_hword_lines, parse_hword_lines
from compiler.legacy_gsnn_resources import LegacyResourcePlan, choose_legacy_resources
from compiler.weight_packing import packed_weight_bytes_per_slice


def _bank_offset(bank: int | str) -> int:
    if isinstance(bank, int):
        return bank
    text = str(bank).strip()
    if text.startswith("bank_") and len(text) == 6:
        return int(text[-1], 16) * 0x4000
    return int(text, 0)


def _safe_input_bank_for_chunked_copy(bank: int | str, chunk_ctr: int) -> str:
    bank_name = str(bank)
    span_bytes = (int(chunk_ctr) + 1) * 32
    if _bank_offset(bank_name) + span_bytes >= 0x40000:
        return "bank_0"
    return bank_name


def _safe_maxpool_input_ctr(bank: int | str, chunk_ctr: int) -> int:
    max_ctr = int(chunk_ctr)
    while max_ctr > 0 and _bank_offset(bank) + (max_ctr + 1) * 32 >= 0x40000:
        max_ctr -= 1
    return max_ctr


def _symbol_name(name: str) -> str:
    chars = []
    for char in name:
        chars.append(char if char.isalnum() or char == "_" else "_")
    return "".join(chars)


def _find_block(program: LoweredProgram, block_name: str):
    for block in program.blocks:
        if block.name == block_name:
            return block
    return None


def _shape_ints(shape: Iterable[int | str]) -> list[int]:
    values: list[int] = []
    for dim in shape:
        if isinstance(dim, int):
            values.append(dim)
        elif isinstance(dim, str) and dim.isdigit():
            values.append(int(dim))
        else:
            raise ValueError(f"Expected static integer shape, got {shape!r}")
    return values


def _tensor_address(program: LoweredProgram, tensor_name: str) -> int:
    if program.input_tensor.name == tensor_name:
        return program.input_tensor.address or 0
    input_aliases = program.metadata.get("input_aliases", [])
    if tensor_name in input_aliases:
        return program.input_tensor.address or 0
    for entry in program.layout:
        if entry.tensor_name == tensor_name:
            return entry.address
    return 0


def _metadata_int(program: LoweredProgram, key: str, default: int) -> int:
    value = program.metadata.get(key, default)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value, 0)
    return default


def _requested_names(env_var: str) -> list[str] | None:
    requested_env = os.getenv(env_var, "").strip()
    if not requested_env:
        return None
    if requested_env.lower() == "all":
        return []
    return [name.strip() for name in requested_env.split(",") if name.strip()]


def _is_runtime_skipped(block_name: str) -> bool:
    skipped = _requested_names("GSNN_SKIP_RUNTIME_HEADS")
    if skipped is None:
        return False
    if not skipped:
        return True
    return block_name in skipped


def _conv1x1_bias_runtime_blocks(program: LoweredProgram) -> list[ConvBlock]:
    blocks: list[ConvBlock] = []
    for op in program.lowered_ops:
        block = _find_block(program, op.block_name)
        if isinstance(block, ConvBlock) and op.template_name == "conv1x1_bias":
            blocks.append(block)
    requested = _requested_names("GSNN_REAL_HEADS")
    if requested is not None:
        if not requested:
            return blocks
        selected = [block for name in requested for block in blocks if block.name == name]
        if selected:
            return selected

    prioritized_names = ["layer15-conv", "layer22-conv"]
    prioritized = [block for name in prioritized_names for block in blocks if block.name == name]
    return prioritized[:1] or blocks[:1]


def _real_legacy_conv_runtime_blocks(program: LoweredProgram) -> list[ConvBlock]:
    supported_templates = {"conv1x1_bias", "conv1x1_bn_relu", "conv1x1_bn_relu_upsample", "conv3x3_bn_relu", "conv3x3_bn_relu_pool2x2"}
    block_by_name: dict[str, ConvBlock] = {}
    template_by_name: dict[str, str] = {}
    for op in program.lowered_ops:
        block = _find_block(program, op.block_name)
        if isinstance(block, ConvBlock) and op.template_name in supported_templates:
            block_by_name[block.name] = block
            template_by_name[block.name] = op.template_name

    requested = _requested_names("GSNN_REAL_CONV_BLOCKS")
    if requested is None:
        requested = _requested_names("GSNN_REAL_HEADS")
    if requested is not None:
        if not requested:
            requested = list(block_by_name.keys())
        selected: list[ConvBlock] = []
        for name in requested:
            block = block_by_name.get(name)
            template_name = template_by_name.get(name)
            if block is None or template_name is None:
                continue
            if _is_runtime_skipped(block.name):
                continue
            plan = choose_legacy_resources(block, template_name)
            if plan.input_lib and plan.filter_lib and plan.post_lib and plan.output_lib:
                selected.append(block)
        return selected

    prioritized_names = ["layer15-conv", "layer22-conv"]
    for name in prioritized_names:
        block = block_by_name.get(name)
        template_name = template_by_name.get(name)
        if block is None or template_name is None:
            continue
        if _is_runtime_skipped(block.name):
            continue
        plan = choose_legacy_resources(block, template_name)
        if plan.input_lib and plan.filter_lib and plan.post_lib and plan.output_lib:
            return [block]
    return []


def _requested_blocks(program: LoweredProgram, env_var: str) -> list[ConvBlock]:
    requested = _requested_names(env_var)
    if requested is None:
        return []
    if not requested:
        return [block for block in program.blocks if isinstance(block, ConvBlock)]
    selected: list[ConvBlock] = []
    for name in requested:
        block = _find_block(program, name)
        if isinstance(block, ConvBlock):
            selected.append(block)
    return selected


def _requested_pool_blocks(program: LoweredProgram, env_var: str) -> list[PoolBlock]:
    requested = _requested_names(env_var)
    if requested is None:
        return []
    if not requested:
        return [block for block in program.blocks if isinstance(block, PoolBlock)]
    selected: list[PoolBlock] = []
    for name in requested:
        block = _find_block(program, name)
        if isinstance(block, PoolBlock):
            selected.append(block)
    return selected


def _real_legacy_pool_runtime_blocks(program: LoweredProgram) -> list[PoolBlock]:
    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    supported_templates = {"maxpool2x2"}
    selected: list[PoolBlock] = []
    for block in _requested_pool_blocks(program, "GSNN_REAL_POOL_BLOCKS"):
        template_name = op_template_by_name.get(block.name)
        if template_name not in supported_templates:
            continue
        plan = choose_legacy_resources(block, template_name)
        if plan.input_lib and plan.filter_lib and plan.post_lib and plan.output_lib:
            selected.append(block)
    return selected


def _real_pool_passthrough_runtime_blocks(program: LoweredProgram) -> list[PoolBlock]:
    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    selected: list[PoolBlock] = []
    for block in _requested_pool_blocks(program, "GSNN_REAL_POOL_BLOCKS"):
        if op_template_by_name.get(block.name) != "pool1x1_passthrough":
            continue
        selected.append(block)
    return selected


def _requested_upsample_blocks(program: LoweredProgram, env_var: str) -> list[UpsampleBlock]:
    requested = _requested_names(env_var)
    if requested is None:
        return []
    if not requested:
        return [block for block in program.blocks if isinstance(block, UpsampleBlock)]
    selected: list[UpsampleBlock] = []
    for name in requested:
        block = _find_block(program, name)
        if isinstance(block, UpsampleBlock):
            selected.append(block)
    return selected


def _real_upsample_runtime_blocks(program: LoweredProgram) -> list[UpsampleBlock]:
    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    selected: list[UpsampleBlock] = []
    for block in _requested_upsample_blocks(program, "GSNN_REAL_UPSAMPLE_BLOCKS"):
        if op_template_by_name.get(block.name) != "upsample_nearest_x2":
            continue
        selected.append(block)
    return selected


def _requested_concat_blocks(program: LoweredProgram, env_var: str) -> list[ConcatBlock]:
    requested = _requested_names(env_var)
    if requested is None:
        return []
    if not requested:
        return [block for block in program.blocks if isinstance(block, ConcatBlock)]
    selected: list[ConcatBlock] = []
    for name in requested:
        block = _find_block(program, name)
        if isinstance(block, ConcatBlock):
            selected.append(block)
    return selected


def _real_concat_runtime_blocks(program: LoweredProgram) -> list[ConcatBlock]:
    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    selected: list[ConcatBlock] = []
    for block in _requested_concat_blocks(program, "GSNN_REAL_CONCAT_BLOCKS"):
        if op_template_by_name.get(block.name) != "concat_channels":
            continue
        if any(note == "fused=terminal_concat_direct_output" for note in block.notes):
            continue
        if len(block.inputs) < 2:
            continue
        selected.append(block)
    return selected


def _direct_concat_alias_overrides(
    program: LoweredProgram,
) -> tuple[dict[str, int], set[str]]:
    consumer_count: dict[str, int] = {}
    producer_by_tensor: dict[str, object] = {}
    for block in program.blocks:
        for tensor in block.inputs:
            consumer_count[tensor.name] = consumer_count.get(tensor.name, 0) + 1
        for tensor in block.outputs:
            producer_by_tensor[tensor.name] = block

    aliases: dict[str, int] = {}
    aliased_concat_names: set[str] = set()
    for block in program.blocks:
        if not isinstance(block, ConcatBlock) or block.axis != 1 or len(block.inputs) < 2:
            continue
        if any(
            not isinstance(producer_by_tensor.get(tensor.name), ConvBlock)
            or consumer_count.get(tensor.name, 0) != 1
            for tensor in block.inputs
        ):
            continue

        output_addr = _tensor_address(program, block.outputs[0].name)
        output_shape = _shape_ints(block.outputs[0].shape)
        output_bytes = output_shape[1] * output_shape[2] * output_shape[3] * 2
        pending: dict[str, int] = {}
        offset = 0
        for tensor in block.inputs:
            shape = _shape_ints(tensor.shape)
            pending[tensor.name] = output_addr + offset
            offset += shape[1] * shape[2] * shape[3] * 2
        if offset != output_bytes:
            continue
        aliases.update(pending)
        aliased_concat_names.add(block.name)
    return aliases, aliased_concat_names


def _append_word_table(lines: list[str], label: str, values: list[str]) -> None:
    lines.append(f"{label}:")
    for value in values:
        lines.append(f"  .word {value}")


def _append_table_notes(lines: list[str], table_name: str, notes: list[str]) -> None:
    lines.append(f"# {table_name} slots:")
    for index, note in enumerate(notes):
        lines.append(f"#   [{index}] {note}")


def _resource_text(filename: str) -> list[str]:
    resource_path = Path(__file__).resolve().parents[1] / "aitools" / "resource" / filename
    return resource_path.read_text(encoding="utf-8").splitlines()


def _resource_data_lines(tensor_name: str) -> list[str]:
    resource_path = Path(__file__).resolve().parents[1] / "aitools" / "resource" / f"d_{_symbol_name(tensor_name)}.s.inc"
    if not resource_path.is_file():
        raise FileNotFoundError(f"Missing replay resource include: {resource_path}")
    lines = [line for line in resource_path.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith(".hword")]
    packing = os.getenv("GSNN_REPLAY_PACKING", "").strip()
    if not packing:
        return lines

    values = parse_hword_lines(lines)
    packed_values = apply_packing(values, packing)
    return format_hword_lines(packed_values)


def _use_legacy_var_tables() -> bool:
    return os.getenv("GSNN_LEGACY_VAR_TABLES", "").strip().lower() in {"1", "true", "yes", "on"}


def _use_teacher_runtime_style() -> bool:
    return os.getenv("GSNN_TEACHER_RUNTIME_STYLE", "").strip().lower() in {"1", "true", "yes", "on"}


def _teacher_resource_order() -> list[str]:
    raw = os.getenv("GSNN_TEACHER_RESOURCE_ORDER", "").strip()
    if not raw:
        return []
    return [name.strip() for name in raw.split(",") if name.strip()]


def _apply_teacher_resource_order(copies: list[dict[str, int | str]]) -> None:
    order = _teacher_resource_order()
    if not order or len(copies) <= 1:
        return

    order_index = {name: index for index, name in enumerate(order)}

    def _base_runtime_name(copy: dict[str, int | str]) -> str:
        runtime_name = str(copy.get("runtime_block", ""))
        return runtime_name.split("[", 1)[0]

    indexed_copies = list(enumerate(copies))
    indexed_copies.sort(
        key=lambda item: (
            0 if _base_runtime_name(item[1]) in order_index else 1,
            order_index.get(_base_runtime_name(item[1]), len(order)),
            item[0],
        )
    )
    copies[:] = [copy for _, copy in indexed_copies]


class ConvGeometryError(ValueError):
    """The legacy conv template cannot express this tensor geometry.

    The bring-up templates move external memory in fixed 128-byte weight
    chunks and 32-byte input planes (see weight_load_ctr / slice_load_ctr in
    check_conv_template_geometry).  When a tensor is smaller than one
    chunk the counters clamp to zero but the runtime still reads a whole chunk,
    so the engine walks off the end of the tensor and dead-locks: filter parks
    on the loadslice loop, post waits on $g2 and output waits on $g1.  GHDL
    then reports a timeout rather than a compiler bug, which is expensive to
    debug, so we reject the geometry up front instead.
    """


# The conv1x1 templates transfer the weight blob in fixed chunks of
# WEIGHT_CHUNK_HWORDS half-words and each input plane in chunks of
# PLANE_CHUNK_BYTES bytes.  weight_load_ctr / slice_load_ctr are
# "number_of_chunks - 1", so a blob narrower than one chunk clamps the counter
# to zero while the runtime still reads a whole chunk and runs off the end of
# the tensor.  Reject that before emitting.
WEIGHT_CHUNK_HWORDS = 128
PLANE_CHUNK_BYTES = 32
_CONV1X1_TEMPLATES = {"conv1x1_bias", "conv1x1_bn_relu", "conv1x1_bn_relu_upsample"}


def check_conv_template_geometry(symbol: str, template_name: str | None,
                                 in_channels: int, out_channels: int,
                                 plane_bytes: int,
                                 spatial_numel: int = 0,
                                 spatial_height: int = 0,
                                 spatial_width: int = 0) -> None:
    """Raise ConvGeometryError when a block cannot be served by its template."""
    problems = []
    if template_name in _CONV1X1_TEMPLATES and (in_channels * out_channels) < WEIGHT_CHUNK_HWORDS:
        problems.append(
            "weight blob is %d half-words < one %d half-word chunk, so weight_load_ctr "
            "clamps to 0 while loadslice still reads a full chunk" %
            (in_channels * out_channels, WEIGHT_CHUNK_HWORDS))
    if plane_bytes < PLANE_CHUNK_BYTES:
        problems.append(
            "input plane is %d B < one %d B plane chunk, so slice_load_ctr clamps to 0" %
            (plane_bytes, PLANE_CHUNK_BYTES))
    if problems:
        raise ConvGeometryError(
            "conv block '%s' (template=%s in_channels=%d out_channels=%d plane_bytes=%d) is "
            "outside the geometry the legacy template can express: %s. Widen the tensor or "
            "choose another template." %
            (symbol, template_name, in_channels, out_channels, plane_bytes, "; ".join(problems)))


def _conv_output_loop(symbol: str, spatial_numel: int, configured: object = None) -> int:
    """Number of 16-byte output beats per output channel.

    ``output`` moves 16 B per beat (as-syntax.txt), and the paired
    ``spatial_loop_ctr`` slot is emitted as ``spatial_numel // 8 - 1``, so the
    compact total is ``output_loop * out_channels`` beats where
    ``output_loop == spatial_numel // 8 == spatial_loop_ctr + 1``.  The legacy
    templates hard-coded 8, which is only the 8x8=64 special case; for any other
    spatial size it over-writes past the output tensor and corrupts neighbours.
    A geometry whose pixel count is not a multiple of 8 cannot be packed into
    whole 16 B beats, so reject it instead of emitting a corrupting image.
    """
    if configured:
        return int(configured)
    if spatial_numel <= 0:
        raise ConvGeometryError("conv block '%s' has spatial_numel=%d" % (symbol, spatial_numel))
    if (spatial_numel % 8) != 0:
        raise ConvGeometryError(
            "conv block '%s' output has spatial_numel=%d which is not a multiple of 8, so it "
            "cannot be written in whole 16 B output beats; pad the feature map or choose "
            "another template." % (symbol, spatial_numel))
    # Slot 3 is the number of 256 KB "rooms" the output engine kicks out, not
    # the beat count (slot 4 carries ``spatial_numel // 8 - 1`` beats per room).
    # The engine asserts ``slice < 8`` because the internal memory only has
    # eight rooms, so the room count saturates at 8:
    #   4x4  -> 2 rooms  (matches the RTL counter check: 8 beats total)
    #   8x8  -> 8 rooms  (matches the vendor reference GNX)
    #   16x16-> 8 rooms  (reference GNX uses 8, never 32)
    return min(max(spatial_numel // 8, 1), 8)


def _legacy_k1_weight_load_ctr(in_channels: int, out_channels: int) -> int:
    return max((in_channels * out_channels) // 128 - 1, 0)


def _legacy_k3_weight_load_ctr(in_channels: int, out_channels: int) -> int:
    # Each 3x3 kernel occupies 32 B (16 half-words: 9 taps + 7 zeros) because
    # the filter template advances its weight cursor by 32 B per kernel.
    channels_per_slice = max((in_channels + 7) // 8, 1)
    raw_slice_bytes = out_channels * channels_per_slice * 32
    return max((raw_slice_bytes + 31) // 32 - 1, 0)


def _append_teacher_register_clear(lines: list[str]) -> None:
    for reg in range(16):
        lines.append(f"  copyi  $r{reg},0")
    for reg in range(16):
        lines.append(f"  copyui $r{reg},0")


def _append_teacher_common_start(lines: list[str], *, stack_base: int = 0x0FF8) -> None:
    lines.append("  wait   eq,$g15")
    _append_teacher_register_clear(lines)
    lines.append(f"  copyi  $r0,0x{stack_base:04X}")


def _filter_initial_spec_mask(copy: dict[str, int | str] | None) -> int:
    """Return the active-slice mask for the first filter invocation.

    GSNN's filter ``$spec`` uses zero bits for active slices.  The legacy
    three-channel entry convolution therefore uses ``0xF8`` (slices 0..2
    active), while ordinary convolutions that stripe over all eight slices use
    ``0x00``.  The previous mixed-runtime driver hard-coded ``0xF8`` for the
    first filter block, truncating the first 1x1 convolution of any model that
    did not begin with a three-channel conv.
    """
    if not copy or str(copy.get("copy_kind")) != "conv0_s1":
        return 0
    active_slices = max(1, min(8, int(copy.get("in_channels", 3))))
    return (~((1 << active_slices) - 1)) & 0xFF


def _append_teacher_global_frame_init(lines: list[str]) -> None:
    lines.append("  st     $g14,$r0,7")
    lines.append("  st     $g13,$r0,6")
    lines.append("  st     $g12,$r0,5")
    lines.append("  st     $g11,$r0,4")
    lines.append("  st     $g10,$r0,3")
    lines.append("  st     $g8,$r0,2")
    lines.append("  st     $g9,$r0,1")


def _append_teacher_done_loop(lines: list[str], loop_label: str, stop_label: str, jump_reg: str) -> None:
    lines.append(f"{loop_label}:")
    lines.append(f"  ja     always,{jump_reg},{loop_label}")
    lines.append(f"{stop_label}:")
    lines.append("  ja     always,$r0,0")


def _runtime_start_label(teacher_runtime_style: bool, default_label: str) -> str:
    if teacher_runtime_style:
        return "L._start"
    return default_label


def _runtime_done_labels(teacher_runtime_style: bool, done_label: str, loop_label: str, stop_label: str) -> tuple[str, str, str]:
    if teacher_runtime_style:
        return done_label, "L.l_loop_to_death_", "L._stop"
    return done_label, loop_label, stop_label


def _capture_table_entry(emit_fn) -> tuple[list[str], list[str]]:
    temp_lines: list[str] = []
    emit_fn(temp_lines)

    notes: list[str] = []
    values: list[str] = []
    for line in temp_lines:
        stripped = line.strip()
        if stripped.startswith("#   ["):
            parts = stripped.split("] ", 1)
            notes.append(parts[1] if len(parts) == 2 else stripped[1:].strip())
        elif stripped.startswith(".word "):
            values.append(stripped.split(None, 1)[1])

    if not values:
        raise ValueError("Expected table entry emitter to produce .word values")
    if len(values) != 16:
        raise ValueError(f"Expected 16 table words, got {len(values)}")
    if notes and len(notes) != 16:
        raise ValueError(f"Expected 16 table notes, got {len(notes)}")
    if not notes:
        notes = [f"slot_{index}" for index in range(16)]
    return notes, values


def _append_compact_var_table(
    lines: list[str],
    entries: list[tuple[str, list[str], list[str]]],
) -> dict[str, int]:
    offsets: dict[str, int] = {}
    lines.append(".data")
    lines.append(".= 0x0")
    lines.append("L.var_table:")
    for index, (entry_name, notes, values) in enumerate(entries):
        offset = index * 0x10
        offsets[entry_name] = offset
        lines.append(f"# table 0x{offset:04X}: {entry_name}")
        for note_index, note in enumerate(notes):
            lines.append(f"#   [{note_index}] {note}")
        for value in values:
            lines.append(f"  .word {value}")
    lines.append("")
    return offsets


def _append_replay_output_table(lines: list[str], block: ConvBlock) -> None:
    symbol = _symbol_name(block.name)
    output_shape = _shape_ints(block.outputs[0].shape)
    chunk_count = (output_shape[1] * output_shape[2] * output_shape[3] * 2) // 16
    lines.append(f"L.{symbol}_expected_blob:")
    lines.extend(f"  {line}" for line in _resource_data_lines(block.name))
    lines.append(".balign 64")
    _append_table_notes(
        lines,
        f"L.{symbol}_replay_output_table",
        [
            "expected_blob_symbol",
            "logical_output_addr",
            "chunk_count_minus_one",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        f"L.{symbol}_replay_output_table",
        [
            f"L.{symbol}_expected_blob",
            f"0x{(block.outputs[0].address or 0):08X}",
            str(max(chunk_count - 1, 0)),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_replay_output_sequence(lines: list[str], blocks: list[ConvBlock], preload_only: bool) -> None:
    if preload_only:
        for _block in blocks:
            lines.append("  copyi  $g6,1")
        return

    for block in blocks:
        symbol = _symbol_name(block.name)
        lines.append(f"  copyi  $r2,L.{symbol}_replay_output_table")
        lines.append("  ld     $base1,$r2,0")
        lines.append("  ld     $base0,$r2,1")
        lines.append("  ld     $ctr,$r2,2")
        lines.append("  copyi  $incr0,0x0010")
        lines.append("  copyi  $incr1,0x0010")
        lines.append("  outputi fp16")
        lines.append("  copyi  $g6,1")


def _requested_skipped_replay_blocks(program: LoweredProgram) -> list[ConvBlock]:
    requested = _requested_blocks(program, "GSNN_REAL_CONV_BLOCKS")
    if not requested:
        requested = _requested_blocks(program, "GSNN_REAL_HEADS")
    return [block for block in requested if _is_runtime_skipped(block.name)]


def _append_reference_replay_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _requested_blocks(program, "GSNN_REPLAY_HEADS")
    if not blocks:
        return False
    preload_only = os.getenv("GSNN_REPLAY_PRELOAD_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}

    lines.append("#")
    lines.append("# Reference replay mode")
    lines.append("# Selected head outputs are replayed from known-good resource tensors")
    lines.append("# through the GSNN output engine. This is a validation path, not real")
    lines.append("# conv execution.")
    replay_packing = os.getenv("GSNN_REPLAY_PACKING", "").strip()
    if replay_packing:
        lines.append(f"# Replay source packing override: {replay_packing}")
    if preload_only:
        lines.append("# Replay preload-only override: outputi is skipped; validation relies on")
        lines.append("# EXM expected-output preloads from the generated memory bundle.")
    lines.append("")

    lines.append(".engine input")
    lines.append(".text")
    lines.append("L.input_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("L.input_runtime_done:")
    lines.append("  ja     always,$r0,L.input_runtime_done")
    lines.append("")

    lines.append(".engine filter")
    lines.append(".text")
    lines.append("L.filter_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("L.filter_runtime_done:")
    lines.append("  ja     always,$r0,L.filter_runtime_done")
    lines.append("")

    lines.append(".engine post")
    lines.append(".text")
    lines.append("L.post_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("L.post_runtime_done:")
    lines.append("  ja     always,$r0,L.post_runtime_done")
    lines.append("")

    lines.append(".engine output")
    lines.append(".data")
    lines.append(".balign 64")
    for block in blocks:
        _append_replay_output_table(lines, block)
    lines.append("")
    lines.append(".text")
    lines.append("L.output_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    _append_replay_output_sequence(lines, blocks, preload_only)
    lines.append("L.output_runtime_done:")
    lines.append("  ja     always,$r0,L.output_runtime_done")
    lines.append("")
    return True


def _append_real_conv1x1_bias_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _real_legacy_conv_runtime_blocks(program)
    if not blocks:
        return False

    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    plans_by_name = {
        block.name: choose_legacy_resources(block, op_template_by_name[block.name])
        for block in blocks
    }

    lines.append("#")
    lines.append("# Real legacy conv bring-up")
    lines.append("# Selected Conv blocks are wired to legacy GSNN libraries so the")
    lines.append("# simulator executes real input/filter/post/output instructions.")
    lines.append("# Earlier blocks remain skeletons, so these blocks currently consume")
    lines.append("# whatever is present at their logical input addresses in external memory.")
    lines.append("")

    lines.append(".engine input")
    lines.append(".data")
    for block in blocks:
        symbol = _symbol_name(block.name)
        config = plans_by_name[block.name].config
        input_shape = _shape_ints(block.inputs[0].shape)
        output_shape = _shape_ints(block.outputs[0].shape)
        in_channels = input_shape[1]
        out_channels = output_shape[1]
        plane_bytes = input_shape[2] * input_shape[3] * 2
        check_conv_template_geometry(
            symbol, "conv1x1_bias", in_channels, out_channels, plane_bytes,
            spatial_numel=input_shape[2] * input_shape[3],
            spatial_height=input_shape[2],
            spatial_width=input_shape[3],
        )
        weight_load_ctr = max((out_channels * in_channels) // 128 - 1, 0)
        slice_load_ctr = max(plane_bytes // 32 - 1, 0)
        input_addr = _tensor_address(program, block.inputs[0].name)
        table_values = [
            str(in_channels),
            f"G.{symbol}_weight",
            str(config.get("w_loc", "bank_0")),
            f"0x{input_addr:08X}",
            "bank_1",
            "0",
            str(weight_load_ctr),
            str(slice_load_ctr),
            str(out_channels),
            f"G.{symbol}_bias",
            str(config.get("b_loc", "bank_a")),
            "0",
            str(plane_bytes),
            "0",
            "0",
            "0",
        ]
        _append_table_notes(
            lines,
            f"L.{symbol}_input_table",
            [
                "in_channels",
                "weight_blob_symbol",
                "weight_bank_dst",
                "input_tensor_addr",
                "input_bank_dst",
                "reserved",
                "weight_load_ctr",
                "slice_load_ctr",
                "out_channels_for_bias",
                "bias_blob_symbol",
                "bias_bank_dst",
                "reserved",
                "plane_bytes",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(lines, f"L.{symbol}_input_table", table_values)
        lines.append("")
    lines.append(".text")
    lines.append("L.input_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for index, block in enumerate(blocks):
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,0x{index * 0x10:04X}")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('input', 'L.f_input_pp_d_w_b_be')}")
        lines.append("  copyi  $g0,1")
        lines.append("  wait   ne,$g6")
        if index < len(blocks) - 1:
            lines.append("  copyi  $g6,0")
    lines.append("  copyui $g15,0x4000")
    lines.append("L.input_runtime_done:")
    lines.append("  ja     always,$r1,L.input_runtime_done")
    lines.append("")
    seen_input_libs: set[str] = set()
    for block in blocks:
        input_lib = plans_by_name[block.name].input_lib
        if input_lib and input_lib not in seen_input_libs:
            lines.extend(_resource_text(input_lib))
            lines.append("")
            seen_input_libs.add(input_lib)

    lines.append(".engine filter")
    lines.append(".data")
    for block in blocks:
        symbol = _symbol_name(block.name)
        config = plans_by_name[block.name].config
        input_shape = _shape_ints(block.inputs[0].shape)
        output_shape = _shape_ints(block.outputs[0].shape)
        in_channels = input_shape[1]
        spatial_numel = input_shape[2] * input_shape[3]
        spatial_elems = input_shape[2] * input_shape[3]
        if "filter_even_tmp_loc" in config:
            row_bytes = int(config.get("filter_row_bytes", input_shape[3] * 2))
            shared_ps_bank = str(config.get("filter_even_tmp_loc", "bank_d"))
            table_values = [
                str(in_channels),
                str(output_shape[1]),
                str(config.get("w_loc", "bank_0")),
                str(config.get("filter_input_loc", "bank_1")),
                "0",
                str(config.get("filter_even_loc", "bank_b")),
                str(config.get("filter_odd_loc", "bank_c")),
                shared_ps_bank,
                shared_ps_bank,
                str(config.get("b_loc", "bank_a")),
                str(row_bytes),
                "0",
                "0",
                "0",
                "0",
                "0",
            ]
            table_notes = [
                "in_channels",
                "out_channels",
                "weight_bank_src",
                "input_bank_src",
                "reserved",
                "even_accum_bank",
                "odd_accum_bank",
                "shared_ps_bank_even_path",
                "shared_ps_bank_odd_path",
                "bias_bank",
                "row_bytes_for_incr0_incr1_incr2",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ]
        else:
            table_values = [
                str(in_channels),
                str(output_shape[1]),
                str(config.get("w_loc", "bank_0")),
                "bank_1",
                "0",
                str(spatial_elems),
                str(config.get("fe_loc", "bank_b")),
                str(config.get("fo_loc", "bank_c")),
                str(config.get("ps_loc", "bank_d")),
                str(config.get("b_loc", "bank_a")),
                str(spatial_elems),
                "0",
                "0",
                "0",
                "0",
                "0",
            ]
            table_notes = [
                "in_channels",
                "out_channels",
                "weight_bank_src",
                "input_bank_src",
                "reserved",
                "spatial_elems_for_incr1_and_inner_loop_count",
                "fe_bank",
                "fo_bank",
                "ps_bank",
                "bias_bank",
                "spatial_elems_for_incr0_incr2",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ]
        _append_table_notes(lines, f"L.{symbol}_filter_table", table_notes)
        _append_word_table(lines, f"L.{symbol}_filter_table", table_values)
        lines.append("")
    lines.append(".text")
    lines.append("L.filter_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $g1,0")
    for index, block in enumerate(blocks):
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append("  wait   ne,$g0")
        lines.append("  copyi  $g0,0")
        lines.append(f"  copyi  $r2,0x{index * 0x10:04X}")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('filter', 'L.f_glb_ps_K1x1_pp_b_be')}")
    lines.append("  copyi  $g1,1")
    lines.append("L.filter_runtime_done:")
    lines.append("  ja     always,$r1,L.filter_runtime_done")
    lines.append("")
    seen_filter_libs: set[str] = set()
    for block in blocks:
        filter_lib = plans_by_name[block.name].filter_lib
        if filter_lib and filter_lib not in seen_filter_libs:
            lines.extend(_resource_text(filter_lib))
            lines.append("")
            seen_filter_libs.add(filter_lib)

    lines.append(".engine post")
    lines.append(".data")
    for block in blocks:
        symbol = _symbol_name(block.name)
        config = plans_by_name[block.name].config
        output_shape = _shape_ints(block.outputs[0].shape)
        spatial_numel = output_shape[2] * output_shape[3]
        post_loop_ctr = max(spatial_numel // 4 - 1, 0)
        table_values = [
            str(config.get("fe_loc", "bank_b")),
            str(config.get("fo_loc", "bank_c")),
            str(post_loop_ctr),
            "0",
            str(config.get("poste_loc", "bank_e")),
            str(config.get("posto_loc", "bank_f")),
            str(output_shape[1]),
            str(output_shape[2]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ]
        _append_table_notes(
            lines,
            f"L.{symbol}_post_table",
            [
                "fe_bank",
                "fo_bank",
                "post_chunk_ctr",
                "reserved",
                "poste_bank",
                "posto_bank",
                "out_channels",
                "out_height",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(lines, f"L.{symbol}_post_table", table_values)
        lines.append("")
    lines.append(".text")
    lines.append("L.post_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    for index, block in enumerate(blocks):
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,0x{index * 0x10:04X}")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('post', 'L.f_post_main_none_be')}")
    lines.append("L.post_runtime_done:")
    lines.append("  ja     always,$r1,L.post_runtime_done")
    lines.append("")
    seen_post_libs: set[str] = set()
    for block in blocks:
        post_lib = plans_by_name[block.name].post_lib
        if post_lib and post_lib not in seen_post_libs:
            lines.extend(_resource_text(post_lib))
            lines.append("")
            seen_post_libs.add(post_lib)

    lines.append(".engine output")
    lines.append(".data")
    for block in blocks:
        symbol = _symbol_name(block.name)
        config = plans_by_name[block.name].config
        output_shape = _shape_ints(block.outputs[0].shape)
        spatial_numel = output_shape[2] * output_shape[3]
        output_addr = block.outputs[0].address or 0
        table_values = [
            str(config.get("poste_loc", "bank_e")),
            str(config.get("posto_loc", "bank_f")),
            f"0x{output_addr:08X}",
            str(_conv_output_loop(symbol, spatial_numel, config.get("output_loop"))),
            str(max(spatial_numel // 8 - 1, 0)),
            str(output_shape[1]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ]
        _append_table_notes(
            lines,
            f"L.{symbol}_output_table",
            [
                "poste_bank",
                "posto_bank",
                "logical_output_addr",
                "output_loop",
                "spatial_loop_ctr",
                "out_channels",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(lines, f"L.{symbol}_output_table", table_values)
        lines.append("")
    lines.append(".text")
    lines.append("L.output_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for index, block in enumerate(blocks):
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        # One $g1 handshake per block.  Filter raises $g1 after *this* block
        # finishes and Output lowers it again, so a multi-block graph advances
        # block by block instead of stalling on a single global flag (the
        # Input engine waits for $g6 once per block, so a global gate deadlocks
        # every graph with more than one conv).
        lines.append("  wait   ne,$g1")
        lines.append("  copyi  $g1,0")
        lines.append(f"  copyi  $r2,0x{index * 0x10:04X}")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('output', 'L.f_output_main_be')}")
        lines.append("  copyi  $g6,1")
    lines.append("L.output_runtime_done:")
    lines.append("  ja     always,$r1,L.output_runtime_done")
    lines.append("")
    seen_output_libs: set[str] = set()
    for block in blocks:
        output_lib = plans_by_name[block.name].output_lib
        if output_lib and output_lib not in seen_output_libs:
            lines.extend(_resource_text(output_lib))
            lines.append("")
            seen_output_libs.add(output_lib)
    return True


def _append_real_pool_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _real_legacy_pool_runtime_blocks(program)
    if not blocks:
        return False

    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    plans_by_name = {
        block.name: choose_legacy_resources(block, op_template_by_name[block.name])
        for block in blocks
    }

    lines.append("#")
    lines.append("# Real legacy maxpool bring-up")
    lines.append("# Selected pool blocks are wired to legacy GSNN libraries so the")
    lines.append("# simulator executes true input/filter/post/output instructions.")
    lines.append("# This path currently targets maxpool2x2 blocks via the legacy")
    lines.append("# is_pool resource chain.")
    lines.append("")

    lines.append(".engine input")
    lines.append(".data")
    lines.append(".balign 64")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        input_shape = _shape_ints(block.inputs[0].shape)
        input_addr = _tensor_address(program, block.inputs[0].name)
        input_bytes = input_shape[1] * input_shape[2] * input_shape[3] * 2
        input_ctr = max(input_bytes // (8 * 32) - 1, 0)
        input_bank = _safe_input_bank_for_chunked_copy(plan.config.get("d_loc", "bank_1"), input_ctr)
        _append_table_notes(
            lines,
            f"L.{symbol}_input_table",
            [
                "reserved",
                "reserved",
                "reserved",
                "logical_input_addr",
                "input_bank_dst",
                "reserved",
                "reserved",
                "input_chunk_ctr",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            f"L.{symbol}_input_table",
            [
                "0",
                "0",
                "0",
                f"0x{input_addr:08X}",
                input_bank,
                "0",
                "0",
                str(input_ctr),
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
            ],
        )
        lines.append(".balign 64")
    lines.append("")
    lines.append(".text")
    lines.append("L.input_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for index, block in enumerate(blocks):
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,L.{symbol}_input_table")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('input', 'L.f_input_pp_data_be')}")
        lines.append("  wait   ne,$g6")
        if index < len(blocks) - 1:
            lines.append("  copyi  $g6,0")
    lines.append("  copyui $g15,0x4000")
    lines.append("L.input_runtime_done:")
    lines.append("  ja     always,$r1,L.input_runtime_done")
    lines.append("")
    seen_input_libs: set[str] = set()
    for block in blocks:
        input_lib = plans_by_name[block.name].input_lib
        if input_lib and input_lib not in seen_input_libs:
            lines.extend(_resource_text(input_lib))
            lines.append("")
            seen_input_libs.add(input_lib)

    lines.append(".engine filter")
    lines.append(".data")
    lines.append(".balign 64")
    for block in blocks:
        symbol = _symbol_name(block.name)
        _append_table_notes(
            lines,
            f"L.{symbol}_filter_table",
            [
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
                "unused_by_f_pool",
            ],
        )
        _append_word_table(lines, f"L.{symbol}_filter_table", ["0"] * 16)
        lines.append(".balign 64")
    lines.append("")
    lines.append(".text")
    lines.append("L.filter_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,L.{symbol}_filter_table")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('filter', 'L.f_pool_be')}")
    lines.append("L.filter_runtime_done:")
    lines.append("  ja     always,$r1,L.filter_runtime_done")
    lines.append("")
    seen_filter_libs: set[str] = set()
    for block in blocks:
        filter_lib = plans_by_name[block.name].filter_lib
        if filter_lib and filter_lib not in seen_filter_libs:
            lines.extend(_resource_text(filter_lib))
            lines.append("")
            seen_filter_libs.add(filter_lib)

    lines.append(".engine post")
    lines.append(".data")
    lines.append(".balign 64")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        input_shape = _shape_ints(block.inputs[0].shape)
        output_shape = _shape_ints(block.outputs[0].shape)
        _append_table_notes(
            lines,
            f"L.{symbol}_post_table",
            [
                "input_bank_src",
                "reserved",
                "input_width_minus_one",
                "reserved",
                "post_bank_dst",
                "reserved",
                "channels",
                "output_width",
                "input_width",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            f"L.{symbol}_post_table",
            [
                str(plan.config.get("d_loc", "bank_1")),
                "0",
                str(max(input_shape[3] - 1, 0)),
                "0",
                str(plan.config.get("post_loc", "bank_c")),
                "0",
                str(input_shape[1]),
                str(output_shape[3]),
                str(input_shape[3]),
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
            ],
        )
        lines.append(".balign 64")
    lines.append("")
    lines.append(".text")
    lines.append("L.post_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,L.{symbol}_post_table")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('post', 'L.f_post_main_pool_max_be')}")
    lines.append("L.post_runtime_done:")
    lines.append("  ja     always,$r1,L.post_runtime_done")
    lines.append("")
    seen_post_libs: set[str] = set()
    for block in blocks:
        post_lib = plans_by_name[block.name].post_lib
        if post_lib and post_lib not in seen_post_libs:
            lines.extend(_resource_text(post_lib))
            lines.append("")
            seen_post_libs.add(post_lib)

    lines.append(".engine output")
    lines.append(".data")
    lines.append(".balign 64")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        output_shape = _shape_ints(block.outputs[0].shape)
        output_addr = block.outputs[0].address or 0
        _append_table_notes(
            lines,
            f"L.{symbol}_output_table",
            [
                "post_bank_src",
                "reserved",
                "logical_output_addr",
                "output_loop",
                "output_width_minus_one",
                "reserved",
                "channels",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            f"L.{symbol}_output_table",
            [
                str(plan.config.get("post_loc", "bank_c")),
                "0",
                f"0x{output_addr:08X}",
                str(plan.config.get("output_loop", 8)),
                str(max(output_shape[3] - 1, 0)),
                "0",
                str(output_shape[1]),
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
            ],
        )
        lines.append(".balign 64")
    lines.append("")
    lines.append(".text")
    lines.append("L.output_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for block in blocks:
        symbol = _symbol_name(block.name)
        plan = plans_by_name[block.name]
        lines.append(f"  copyi  $r2,L.{symbol}_output_table")
        lines.append(f"  calla  $r1,{plan.entry_labels.get('output', 'L.f_output_pool_be')}")
        lines.append("  copyi  $g6,1")
    lines.append("L.output_runtime_done:")
    lines.append("  ja     always,$r1,L.output_runtime_done")
    lines.append("")
    seen_output_libs: set[str] = set()
    for block in blocks:
        output_lib = plans_by_name[block.name].output_lib
        if output_lib and output_lib not in seen_output_libs:
            lines.extend(_resource_text(output_lib))
            lines.append("")
            seen_output_libs.add(output_lib)
    return True


def _append_split_tensor_input_helpers(lines: list[str]) -> None:
    lines.append("L.f_input_split_tensor_be:")
    lines.append("  st     $r1,$r0,0")
    lines.append("  ld     $base1,$r2,0")
    lines.append("  ld     $base0,$r2,1")
    lines.append("  ld     $ctr,$r2,4")
    lines.append("  subi   $r0,$r0,4")
    lines.append("  st     $ctr,$r0,3")
    lines.append("  st     $base0,$r0,2")
    lines.append("  st     $base1,$r0,1")
    lines.append("  calla  $r1,L.f_input_split_slices_be")
    lines.append("  addi   $r0,$r0,4")
    lines.append("  ld     $base1,$r2,2")
    lines.append("  ld     $base0,$r2,3")
    lines.append("  ld     $ctr,$r2,4")
    lines.append("  subi   $r0,$r0,4")
    lines.append("  st     $ctr,$r0,3")
    lines.append("  st     $base0,$r0,2")
    lines.append("  st     $base1,$r0,1")
    lines.append("  calla  $r1,L.f_input_split_slices_be")
    lines.append("  addi   $r0,$r0,4")
    lines.append("L.f_input_split_tensor_en:")
    lines.append("  ld     $r1,$r0,0")
    lines.append("  j      always,$r1,$r1")
    lines.append("L.f_input_split_slices_be:")
    lines.append("  st     $r1,$r0,0")
    lines.append("L.9200_forinit_:")
    lines.append("  copyi  $r7,0")
    lines.append("L.9200_forbegin_:")
    lines.append("  ld     $base0,$r0,2")
    lines.append("  copy   $r3,$r7")
    lines.append("  shli   $r3,$r3,18")
    lines.append("  add    $base0,$base0,$r3")
    lines.append("  copyi  $incr0,32")
    lines.append("  copyi  $incr1,32")
    lines.append("  ld     $ctr,$r0,3")
    lines.append("  inputi fp16,normal,1")
    lines.append("L.9200_forend_:")
    lines.append("  addi   $r7,$r7,1")
    lines.append("  copyi  $r1,8")
    lines.append("  sub    $r1,$r1,$r7")
    lines.append("  ja     gt,$r1,L.9200_forbegin_")
    lines.append("L.f_input_split_slices_en:")
    lines.append("  ld     $r1,$r0,0")
    lines.append("  j      always,$r1,$r1")
    lines.append("")


def _append_split_tensor_input_table(
    lines: list[str],
    label: str,
    input_addr: int,
    total_bytes: int,
    first_bank: str,
    second_bank: str,
) -> None:
    if total_bytes % 2 != 0:
        raise ValueError(f"Expected even byte count for split tensor input, got {total_bytes}")
    half_bytes = total_bytes // 2
    if half_bytes % (8 * 32) != 0:
        raise ValueError(f"Expected half tensor size divisible by 256 bytes, got {half_bytes}")
    chunk_ctr = max(half_bytes // (8 * 32) - 1, 0)
    _append_table_notes(
        lines,
        label,
        [
            "first_half_input_addr",
            "first_half_dst_bank",
            "second_half_input_addr",
            "second_half_dst_bank",
            "half_chunk_ctr",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        label,
        [
            f"0x{input_addr:08X}",
            first_bank,
            f"0x{(input_addr + half_bytes):08X}",
            second_bank,
            str(chunk_ctr),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_real_tensor_copy_runtime(
    lines: list[str],
    runtime_name: str,
    copies: list[dict[str, int | str]],
    post_lib: str,
    post_entry: str,
    output_lib: str,
    output_entry: str,
    post_table_builder,
    output_table_builder,
) -> bool:
    if not copies:
        return False

    lines.append("#")
    lines.append(f"# Real {runtime_name} bring-up")
    lines.append("# Selected blocks are wired through a split-bank input load,")
    lines.append("# a lightweight filter-engine synchronizer, and legacy post/output")
    lines.append("# libraries to exercise real GSNN instructions.")
    lines.append("")

    lines.append(".engine input")
    lines.append(".data")
    lines.append(".balign 64")
    for copy in copies:
        _append_split_tensor_input_table(
            lines,
            str(copy["input_table"]),
            int(copy["input_addr"]),
            int(copy["input_bytes"]),
            str(copy["src_even_bank"]),
            str(copy["src_odd_bank"]),
        )
    lines.append("")
    lines.append(".text")
    lines.append("L.input_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for index, copy in enumerate(copies):
        lines.append(f"  copyi  $r2,{copy['input_table']}")
        lines.append("  calla  $r1,L.f_input_split_tensor_be")
        lines.append("  copyi  $g1,1")
        lines.append("  wait   ne,$g6")
        if index < len(copies) - 1:
            lines.append("  copyi  $g6,0")
    lines.append("  copyui $g15,0x4000")
    lines.append("L.input_runtime_done:")
    lines.append("  ja     always,$r1,L.input_runtime_done")
    lines.append("")
    _append_split_tensor_input_helpers(lines)

    lines.append(".engine filter")
    lines.append(".text")
    lines.append("L.filter_runtime_start:")
    lines.append("  wait   eq,$g15")
    for index, _copy in enumerate(copies):
        lines.append("  wait   ne,$g1")
        lines.append("  copyi  $g1,0")
        lines.append("  copyi  $g2,1")
        lines.append("  copyi  $g3,1")
        lines.append("  wait   ne,$g6")
        if index < len(copies) - 1:
            lines.append("  copyi  $g6,0")
    lines.append("L.filter_runtime_done:")
    lines.append("  ja     always,$r0,L.filter_runtime_done")
    lines.append("")

    lines.append(".engine post")
    lines.append(".data")
    lines.append(".balign 64")
    for copy in copies:
        post_table_builder(lines, copy)
    lines.append("")
    lines.append(".text")
    lines.append("L.post_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    for copy in copies:
        lines.append(f"  copyi  $r2,{copy['post_table']}")
        lines.append(f"  calla  $r1,{post_entry}")
    lines.append("L.post_runtime_done:")
    lines.append("  ja     always,$r1,L.post_runtime_done")
    lines.append("")
    lines.extend(_resource_text(post_lib))
    lines.append("")

    lines.append(".engine output")
    lines.append(".data")
    lines.append(".balign 64")
    for copy in copies:
        output_table_builder(lines, copy)
    lines.append("")
    lines.append(".text")
    lines.append("L.output_runtime_start:")
    lines.append("  wait   eq,$g15")
    lines.append("  copyi  $r0,0x0FF8")
    lines.append("  copyi  $spec,0")
    for copy in copies:
        lines.append(f"  copyi  $r2,{copy['output_table']}")
        lines.append(f"  calla  $r1,{output_entry}")
        lines.append("  copyi  $g6,1")
    lines.append("L.output_runtime_done:")
    lines.append("  ja     always,$r1,L.output_runtime_done")
    lines.append("")
    lines.extend(_resource_text(output_lib))
    lines.append("")
    return True


def _append_copy_post_table(lines: list[str], copy: dict[str, int | str]) -> None:
    if str(copy["copy_kind"]) == "upsample":
        _append_upsample_post_table(lines, copy)
    else:
        _append_pool_passthrough_post_table(lines, copy)


def _append_copy_output_table(lines: list[str], copy: dict[str, int | str]) -> None:
    if str(copy["copy_kind"]) == "upsample":
        _append_upsample_output_table(lines, copy)
    else:
        _append_pool_passthrough_output_table(lines, copy)


def _append_maxpool_input_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["input_table"]),
        [
            "reserved",
            "reserved",
            "reserved",
            "logical_input_addr",
            "input_bank_dst",
            "reserved",
            "reserved",
            "input_chunk_ctr",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["input_table"]),
        [
            str(task["channels"]),
            "0x270f",
            "0",
            f"0x{int(task['input_addr']):08X}",
            str(task["input_bank"]),
            "0x270f",
            "0x270f",
            str(task["input_ctr"]),
            str(task["channels"]),
            "0x270f",
            "0x270f",
            str(task["input_width"]),
            str(int(task["input_width"]) * int(task["input_width"]) * 2),
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_maxpool_filter_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["filter_table"]),
        [
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
            "unused_by_f_pool",
        ],
    )
    width = int(task["input_width"])
    _append_word_table(
        lines,
        str(task["filter_table"]),
        [
            str(task["channels"]),
            str(task["channels"]),
            "0x270f",
            str(task["input_bank"]),
            "0x270f",
            str(width * 2),
            "0x270f",
            "0x270f",
            "0x270f",
            "0x270f",
            str(width),
            str(width * width * 2),
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_maxpool_post_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["post_table"]),
        [
            "input_bank_src",
            "reserved",
            "input_width_minus_one",
            "reserved",
            "post_bank_dst",
            "reserved",
            "channels",
            "output_width",
            "input_width",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["post_table"]),
        [
            str(task["input_bank"]),
            "0x270f",
            str(max(int(task["input_width"]) * int(task["input_width"]) * 2 - 1, 0)),
            "8",
            str(task["post_bank"]),
            "0x270f",
            str(task["channels"]),
            str(task["input_width"]),
            str(task["output_width"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_maxpool_output_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["output_table"]),
        [
            "post_bank_src",
            "reserved",
            "logical_output_addr",
            "output_loop",
            "output_width_minus_one",
            "reserved",
            "channels",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["output_table"]),
        [
            str(task["post_bank"]),
            "bank_e",
            f"0x{int(task['output_addr']):08X}",
            str(task["output_loop"]),
            str(int(task["input_width"]) * int(task["input_width"]) - 1),
            str(task["channels"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv_input_table(lines: list[str], task: dict[str, int | str]) -> None:
    if task.get("wv_mode"):
        # wv layout: slot5 = second weight bank, slot6 = weight chunk ctr,
        # slot8 = out_channels, slot13 = bias transfers - 1,
        # slot14 = out_channels/iterations - 1.
        _append_table_notes(
            lines,
            str(task["input_table"]),
            [
                "in_channels",
                "weight_blob_symbol",
                "weight_bank_dst",
                "input_tensor_addr",
                "input_bank_dst",
                "second_weight_bank_dst",
                "weight_chunk_ctr",
                "slice_load_ctr",
                "out_channels",
                "bias_blob_symbol",
                "bias_bank_dst",
                "reserved",
                "plane_bytes",
                "bias_ctr",
                "channel_step",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            str(task["input_table"]),
            [
                str(task["in_channels"]),
                str(task["weight_symbol"]),
                str(task["weight_bank"]),
                f"0x{int(task['input_addr']):08X}",
                str(task["input_bank"]),
                str(task["wv_w2_bank"]),
                str(task["wv_chunk_ctr"]),
                str(task["slice_load_ctr"]),
                str(task["out_channels"]),
                str(task["bias_symbol"]),
                str(task["bias_bank"]),
                str(int(task["input_row_bytes"]) // 2),
                str(task["plane_bytes"]),
                str(task["wv_s13"]),
                str(task["wv_s14"]),
                "0",
            ],
        )
        lines.append(".balign 64")
        return
    _append_table_notes(
        lines,
        str(task["input_table"]),
        [
            "in_channels",
            "weight_blob_symbol",
            "weight_bank_dst",
            "input_tensor_addr",
            "input_bank_dst",
            "timeout_ctr",
            "weight_load_ctr",
            "slice_load_ctr",
            "out_channels_for_bias",
            "bias_blob_symbol",
            "bias_bank_dst",
            "input_width",
            "plane_bytes",
            "out_channel_ctr",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["input_table"]),
        [
            str(task["in_channels"]),
            str(task["weight_symbol"]),
            str(task["weight_bank"]),
            f"0x{int(task['input_addr']):08X}",
            str(task["input_bank"]),
            "0x270f",
            str(task["weight_load_ctr"]),
            str(task["slice_load_ctr"]),
            str(task["out_channels"]),
            str(task["bias_symbol"]),
            str(task["bias_bank"]),
            str(int(task["input_row_bytes"]) // 2),
            str(task["plane_bytes"]),
            str(max(int(task["out_channels"]) // 8 - 1, 0)),
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv0_input_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["input_table"]),
        [
            "reserved",
            "weight_blob_symbol",
            "weight_bank_dst",
            "logical_input_addr",
            "input_bank_dst",
            "reserved",
            "weight_chunk_ctr",
            "input_plane_chunk_ctr",
            "bias_load_count_raw",
            "bias_blob_symbol",
            "bias_bank_dst",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "bias_load_count_raw_alias",
        ],
    )
    _append_word_table(
        lines,
        str(task["input_table"]),
        [
            str(task["in_channels"]),
            str(task["weight_symbol"]),
            str(task["weight_bank"]),
            f"0x{int(task['input_addr']):08X}",
            str(task["input_bank"]),
            "0x270f",
            str(max(int(task["out_channels"]) - 1, 0)),
            str((8 << 8) | max(int(task["out_channels"]) - 1, 0)),
            str(task["out_channels"]),
            str(task["bias_symbol"]),
            str(task["bias_bank"]),
            str(task["conv_width"]),
            str(int(task["conv_width"]) * int(task["conv_width"]) * 2),
            "1",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv_filter_table(lines: list[str], task: dict[str, int | str]) -> None:
    if task.get("filter_even_tmp_bank"):
        shared_ps_bank = str(task["filter_even_tmp_bank"])
        _append_table_notes(
            lines,
            str(task["filter_table"]),
            [
                "in_channels",
                "out_channels",
                "weight_bank_src",
                "input_bank_src",
                "reserved",
                "even_accum_bank",
                "odd_accum_bank",
                "shared_ps_bank_even_path",
                "shared_ps_bank_odd_path",
                "bias_bank",
                "row_bytes_for_incr0_incr1_incr2",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            str(task["filter_table"]),
            [
                str(task["in_channels"]),
                str(task["out_channels"]),
                str(task["weight_bank"]),
                str(task["input_bank"]),
                "0",
                str(task["fe_bank"]),
                str(task["fo_bank"]),
                shared_ps_bank,
                shared_ps_bank,
                str(task["bias_bank"]),
                str(task["filter_row_bytes"]),
                "0",
                "0",
                "0",
                "0",
                "0",
            ],
        )
    else:
        # Slots 5 and 10 are the element stride the 1x1/3x3 kernels advance per
        # filter tap.  For 1x1 the stride is one *row* (width * 2 bytes), not the
        # whole spatial plane: with spatial_numel the kernel only covered the
        # first 8 of 64 input channels (synthetic 64-channel probe produced 36
        # instead of 2080).  Verified: row bytes = 16 makes the 64-channel probe
        # exact, and 128 channels show the per-call ceiling is 8 slices x 8 = 64.
        use_row_bytes = str(task.get("filter_entry", "")) in {
            "L.f_glb_ps_K3x3_pp_s1_b_be",
            "L.f_glb_ps_K3x3_wv_s1_b_be",
            "L.f_glb_ps_K1x1_pp_b_be",
            "L.f_filter_for_glb_ps_K1x1_pp_b_be",
        }
        stride_value = int(task["filter_row_bytes"]) if use_row_bytes else int(task["spatial_numel"])
        _append_table_notes(
            lines,
            str(task["filter_table"]),
            [
                "spatial_numel",
                "out_channels",
                "weight_bank_src",
                "input_bank_src",
                "reserved",
                "row_bytes_for_incr1_and_loop_count" if use_row_bytes else "spatial_elems_for_incr1_and_loop_count",
                "fe_bank",
                "fo_bank",
                "ps_bank",
                "bias_bank",
                "row_bytes_for_incr0_incr2" if use_row_bytes else "spatial_elems_for_incr0_incr2",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
                "reserved",
            ],
        )
        _append_word_table(
            lines,
            str(task["filter_table"]),
            [
                str(task["in_channels"]),
                str(task["out_channels"]),
                str(task["weight_bank"]),
                str(task["input_bank"]),
                # wv only: bank of the *second* weight half.  The
                # f_3x3_glb_conv14_2_s2_ps_wo_be kernel issues
                # "ld $base1,$r2,4" (instead of slot 2) to fetch its 9 taps,
                # so the input engine's second weight burst (bank_6) must be
                # published here.  Teacher rows 6/7/9/12 all carry 0x18000.
                str(task["wv_w2_bank"]) if task.get("wv_mode") else "0x270f",
                str(stride_value),
                str(task["fe_bank"]),
                str(task["fo_bank"]),
                str(task["ps_bank"]),
                str(task["bias_bank"]),
                str(stride_value),
                str(int(task.get("filter_spatial_numel", task["spatial_numel"])) * 2),
                str(int(task.get("wv_s12", 0))),
                "0",
                "0",
                "0",
            ],
        )
    lines.append(".balign 64")


def _append_conv0_filter_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["filter_table"]),
        [
            "out_channels",
            "out_channels_alias",
            "weight_bank_src",
            "input_bank_src",
            "reserved",
            "input_row_bytes",
            "filter_bank",
            "reserved",
            "reserved",
            "bias_bank",
            "bias_bank_alias",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["filter_table"]),
        [
            str(task["in_channels"]),
            str(task["out_channels"]),
            str(task["weight_bank"]),
            str(task["input_bank"]),
            "0x270f",
            str(task["input_row_bytes"]),
            str(task["filter_bank"]),
            "0x270f",
            "0x270f",
            str(task["bias_bank"]),
            str(task["input_row_bytes"]),
            str(int(task["conv_width"]) * int(task["conv_width"]) * 2),
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv_post_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["post_table"]),
        [
            "fe_bank",
            "fo_bank",
            "post_chunk_ctr",
            "slice_count_minus_one",
            "poste_bank",
            "posto_bank",
            "out_channels",
            "output_width",
            "post_output_width",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["post_table"]),
        [
            str(task["fe_bank"]),
            str(task["fo_bank"]),
            str(task["post_chunk_ctr"]),
            "8",
            str(task["poste_bank"]),
            str(task["posto_bank"]),
            str(task["out_channels"]),
            str(task["output_width"]),
            str(task["post_output_width"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv0_post_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["post_table"]),
        [
            "filter_bank_src",
            "reserved",
            "pooled_width_ctr",
            "reserved",
            "post_bank_dst",
            "reserved",
            "out_channels",
            "pooled_width",
            "conv_width",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["post_table"]),
        [
            str(task["filter_bank"]),
            "0x270f",
            str(max(int(task["pooled_width"]) - 1, 0)),
            "8",
            str(task["post_bank"]),
            "0x270f",
            str(task["out_channels"]),
            str(task["conv_width"]),
            str(task["pooled_width"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv_output_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["output_table"]),
        [
            "poste_bank",
            "posto_bank",
            "logical_output_addr",
            "output_loop",
            "spatial_loop_ctr",
            "out_channels",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["output_table"]),
        [
            str(task["poste_bank"]),
            str(task["posto_bank"]),
            f"0x{int(task['output_addr']):08X}",
            str(task["output_loop"]),
            str(task["spatial_loop_ctr"]),
            str(task["out_channels"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_conv0_output_table(lines: list[str], task: dict[str, int | str]) -> None:
    _append_table_notes(
        lines,
        str(task["output_table"]),
        [
            "post_bank_src",
            "reserved",
            "logical_output_addr",
            "output_loop",
            "spatial_loop_ctr",
            "out_channels",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(task["output_table"]),
        [
            str(task["post_bank"]),
            "0x270f",
            f"0x{int(task['output_addr']):08X}",
            str(task["output_loop"]),
            str(task.get("spatial_loop_ctr_conv0", task["spatial_loop_ctr"])),
            str(task["out_channels"]),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _assign_distinct_conv_output_banks(
    copies: list[dict[str, int | str]],
    *,
    teacher_runtime_style: bool = False,
) -> None:
    # The output engine writes EXM only after the mixed filter runtime finishes.
    # If multiple conv heads share poste/posto banks, a later head can overwrite
    # an earlier head's postprocessed result before output_main dumps it.
    if teacher_runtime_style:
        return

    conv_copies = [copy for copy in copies if str(copy.get("copy_kind")) == "conv"]
    # This rotation exists only for the short validation-head build, where
    # several heads are dumped after the pipeline has gone idle.  In a full
    # network every Output stage drains its bank before Input starts the next
    # layer, and the vendor reference reuses bank_e/bank_f for every Conv.
    # Rotating banks in the full graph makes Post collide with the next
    # Filter/Post owner (POST_RES_COLL).
    if len(conv_copies) <= 2:
        if len(conv_copies) <= 1:
            return
    else:
        return

    bank_pairs = [
        ("bank_e", "bank_f"),
        ("bank_8", "bank_9"),
        ("bank_6", "bank_7"),
        ("bank_4", "bank_5"),
        ("bank_2", "bank_3"),
    ]
    for copy, (poste_bank, posto_bank) in zip(conv_copies, bank_pairs):
        copy["poste_bank"] = poste_bank
        copy["posto_bank"] = posto_bank


def _append_mixed_post_table(lines: list[str], task: dict[str, int | str]) -> None:
    if str(task["copy_kind"]) == "conv":
        _append_conv_post_table(lines, task)
    elif str(task["copy_kind"]) == "conv0_s1":
        _append_conv0_post_table(lines, task)
    elif str(task["copy_kind"]) == "maxpool2x2":
        _append_maxpool_post_table(lines, task)
    else:
        _append_copy_post_table(lines, task)


def _append_mixed_output_table(lines: list[str], task: dict[str, int | str]) -> None:
    if str(task["copy_kind"]) == "conv":
        _append_conv_output_table(lines, task)
    elif str(task["copy_kind"]) == "conv0_s1":
        _append_conv0_output_table(lines, task)
    elif str(task["copy_kind"]) == "maxpool2x2":
        _append_maxpool_output_table(lines, task)
    else:
        _append_copy_output_table(lines, task)


def _append_real_mixed_runtime(lines: list[str], program: LoweredProgram) -> bool:
    op_template_by_name = {op.block_name: op.template_name for op in program.lowered_ops}
    replay_blocks = _requested_skipped_replay_blocks(program)
    preload_only = os.getenv("GSNN_REPLAY_PRELOAD_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
    teacher_runtime_style = _use_teacher_runtime_style()
    teacher_ordered = bool(_teacher_resource_order())
    requested_conv_blocks: dict[str, LegacyResourcePlan] = {}
    for block in _real_legacy_conv_runtime_blocks(program):
        template_name = op_template_by_name.get(block.name)
        if template_name is None:
            continue
        requested_conv_blocks[block.name] = choose_legacy_resources(block, template_name)
    requested_maxpool_blocks: dict[str, LegacyResourcePlan] = {}
    for block in _requested_pool_blocks(program, "GSNN_REAL_POOL_BLOCKS"):
        if op_template_by_name.get(block.name) != "maxpool2x2":
            continue
        plan = choose_legacy_resources(block, "maxpool2x2")
        if plan.input_lib and plan.filter_lib and plan.post_lib and plan.output_lib:
            requested_maxpool_blocks[block.name] = plan
    requested_pool_blocks = {block.name for block in _real_pool_passthrough_runtime_blocks(program)}
    requested_upsample_blocks = {block.name for block in _real_upsample_runtime_blocks(program)}
    requested_concat_blocks = {block.name for block in _real_concat_runtime_blocks(program)}
    concat_alias_by_tensor, aliased_concat_blocks = _direct_concat_alias_overrides(program)
    if not requested_conv_blocks and not requested_maxpool_blocks and not requested_pool_blocks and not requested_upsample_blocks and not requested_concat_blocks and not replay_blocks:
        return False

    copies: list[dict[str, int | str]] = []
    for op in program.lowered_ops:
        block = _find_block(program, op.block_name)
        if isinstance(block, ConvBlock) and block.name in requested_conv_blocks:
            plan = requested_conv_blocks[block.name]
            input_shape = _shape_ints(block.inputs[0].shape)
            output_shape = _shape_ints(block.outputs[0].shape)
            in_channels = input_shape[1]
            out_channels = output_shape[1]
            plane_bytes = input_shape[2] * input_shape[3] * 2
            spatial_numel = output_shape[2] * output_shape[3]
            is_fused_pool = bool(getattr(block, "fused_pool", None))
            # A fused conv+pool block still has to feed the pre-pool 3x3
            # activation to Filter/Post.  Only its Output stage sees the pooled
            # tensor shape, so keep both spatial sizes explicit.
            conv_spatial_numel = (
                input_shape[2] * input_shape[3] if is_fused_pool else spatial_numel
            )
            is_fused_upsample = op.template_name.endswith("_upsample")
            pooled_spatial_numel = spatial_numel
            prepool_width = (
                input_shape[3] if is_fused_pool else output_shape[3]
            )
            # A conv whose Post stage upsamples 2x still hands the Post table the
            # *source* width in slot[7]; slot[8] carries the doubled width.  This
            # is what the reference layer18 record shows (8 -> 16).
            post_slot7_width = input_shape[3] if is_fused_upsample else prepool_width
            symbol = _symbol_name(block.name)
            total_weight_bytes = out_channels * in_channels * max(block.kernel_shape[0] * block.kernel_shape[1], 1) * 2
            conv0_weight_bytes_per_input = (total_weight_bytes + max(in_channels, 1) - 1) // max(in_channels, 1)
            conv0_weight_chunk_ctr = max((conv0_weight_bytes_per_input + 31) // 32 - 1, 0)
            conv0_bias_load_count_raw = max((out_channels * 2 + 15) // 16, 1)
            is_conv0_s1 = str(plan.config.get("im", "")) == "IM_CONV0_S1"
            weight_bytes_per_slice = packed_weight_bytes_per_slice(block, op.template_name)
            if op.template_name in {"conv1x1_bias", "conv1x1_bn_relu", "conv1x1_bn_relu_upsample"}:
                weight_load_ctr = _legacy_k1_weight_load_ctr(in_channels, out_channels)
            elif op.template_name in {"conv3x3_bn_relu", "conv3x3_bn_relu_pool2x2"}:
                weight_load_ctr = _legacy_k3_weight_load_ctr(in_channels, out_channels)
            else:
                weight_load_ctr = max((weight_bytes_per_slice + 31) // 32 - 1, 0)
            check_conv_template_geometry(
                symbol, op.template_name, in_channels, out_channels, plane_bytes,
                spatial_numel=int(conv_spatial_numel),
                spatial_height=0 if is_conv0_s1 else int(input_shape[2]),
                spatial_width=0 if is_conv0_s1 else int(input_shape[3]),
            )
            wv_mode = bool(plan.config.get("wv"))
            wv_chunk_ctr = 0
            wv_s13 = 0
            wv_s14 = 0
            wv_s12 = 0
            wv_w2_bank = str(plan.config.get("w2_loc", "bank_6"))
            if wv_mode:
                per_slice_bytes = out_channels * max((in_channels + 7) // 8, 1) * 32
                iters = 1
                while (per_slice_bytes // (2 * iters)) > 65536 or (out_channels % iters):
                    iters += 1
                chunk_bytes = per_slice_bytes // (2 * iters)
                wv_chunk_ctr = max(chunk_bytes // 32 - 1, 0)
                wv_s13 = max(out_channels // 8 - 1, 0)
                wv_s14 = max(out_channels // iters - 1, 0)
                # filter slot 12 = pass count of the inner L.130213 loop.
                # The outer weight-reload loop advances $r5 by s12*32 and runs
                # while slot[1]==out_channels => s12 = oc/(32*iters).
                # Verified on the four teacher wv layers:
                #   256->512 (iters=4) s12=4 ; 512->1024 (iters=16) s12=2
                #   256->512 (iters=4) s12=4 ; 384->256  (iters=4)  s12=2
                wv_s12 = out_channels // (32 * iters)
            copies.append(
                {
                    "copy_kind": "conv0_s1" if is_conv0_s1 else "conv",
                    "runtime_block": block.name,
                    "input_table": f"L.{symbol}_input_table",
                    "filter_table": f"L.{symbol}_filter_table",
                    "post_table": f"L.{symbol}_post_table",
                    "output_table": f"L.{symbol}_output_table",
                    "input_addr": _tensor_address(program, block.inputs[0].name),
                    "output_addr": concat_alias_by_tensor.get(
                        block.outputs[0].name,
                        _tensor_address(program, block.outputs[0].name),
                    ),
                    "in_channels": in_channels,
                    "out_channels": out_channels,
                    "weight_symbol": f"G.{symbol}_weight",
                    "weight_bank": str(plan.config.get("w_loc", "bank_0")),
                    "bias_symbol": f"G.{symbol}_bias",
                    "bias_bank": str(plan.config.get("b_loc", "bank_a")),
                    "input_bank": str(plan.config.get("filter_input_loc", plan.config.get("d_loc", "bank_1"))),
                    "weight_load_ctr": weight_load_ctr,
                    "slice_load_ctr": max(plane_bytes // 32 - 1, 0),
                    "plane_bytes": plane_bytes,
                    "wv_mode": wv_mode,
                    "wv_w2_bank": wv_w2_bank,
                    "wv_chunk_ctr": wv_chunk_ctr,
                    "wv_s13": wv_s13,
                    "wv_s14": wv_s14,
                    "wv_s12": wv_s12,
                    "spatial_numel": conv_spatial_numel,
                    "filter_spatial_numel": (input_shape[2] * input_shape[3]) if is_fused_upsample else conv_spatial_numel,
                    "fe_bank": str(plan.config.get("fe_loc", "bank_b")),
                    "fo_bank": str(plan.config.get("fo_loc", "bank_c")),
                    "ps_bank": str(plan.config.get("ps_loc", "bank_d")),
                    "filter_even_tmp_bank": str(plan.config.get("filter_even_tmp_loc", "")),
                    "filter_odd_tmp_bank": str(plan.config.get("filter_odd_tmp_loc", "")),
                    "filter_row_bytes": int(plan.config.get(
                        "filter_row_bytes",
                        min(max(int(input_shape[3]) * 2, 16), 32),
                    )),
                    "filter_bank": str(plan.config.get("f_loc", plan.config.get("ps_loc", "bank_d"))),
                    "post_bank": str(plan.config.get("post_loc", plan.config.get("poste_loc", "bank_e"))),
                    "poste_bank": str(plan.config.get("poste_loc", "bank_e")),
                    "posto_bank": str(plan.config.get("posto_loc", "bank_f")),
                    "spatial_loop_ctr": max(pooled_spatial_numel // 8 - 1, 0),
                    "spatial_loop_ctr_conv0": max(pooled_spatial_numel // 16 - 1, 0),
                    "post_chunk_ctr": (
                        max(prepool_width - 1, 0) if is_fused_pool
                        else max(conv_spatial_numel // 4 - 1, 0)
                    ),
                    "out_height": output_shape[2],
                    "output_width": post_slot7_width,
                    "post_output_width": prepool_width // 2 if is_fused_pool else prepool_width,
                    "output_loop": _conv_output_loop(symbol, pooled_spatial_numel, plan.config.get("output_loop")),
                    "input_row_bytes": input_shape[3] * 2,
                    "input_plane_chunk_ctr": max(plane_bytes // 32 - 1, 0),
                    "weight_chunk_ctr": conv0_weight_chunk_ctr,
                    "bias_load_count_raw": conv0_bias_load_count_raw,
                    "conv_width": input_shape[3],
                    "pooled_width": output_shape[3],
                    "pooled_width_ctr": max(output_shape[3] - 2, 0),
                    "conv0_middle_loop_ctr": max(input_shape[3] // 8 - 1, 0),
                    "conv0_co_num_limit": out_channels * 4,
                    "conv0_post_time_ctr": max(spatial_numel // 4 - 1, 0),
                    "conv0_output_time_ctr": max(spatial_numel // 8 - 1, 0),
                    "input_entry": str(plan.entry_labels.get("input", "L.f_input_pp_d_w_b_be")),
                    "filter_entry": str(plan.entry_labels.get("filter", "L.f_glb_ps_K1x1_pp_b_be")),
                    "post_entry": str(plan.entry_labels.get("post", "L.f_post_main_none_be")),
                    "output_entry": str(plan.entry_labels.get("output", "L.f_output_main_be")),
                    "input_lib": str(plan.input_lib),
                    "filter_lib": str(plan.filter_lib),
                    "post_lib": str(plan.post_lib),
                    "output_lib": str(plan.output_lib),
                }
            )
        elif isinstance(block, PoolBlock) and block.name in requested_maxpool_blocks:
            plan = requested_maxpool_blocks[block.name]
            input_shape = _shape_ints(block.inputs[0].shape)
            output_shape = _shape_ints(block.outputs[0].shape)
            input_bytes = input_shape[1] * input_shape[2] * input_shape[3] * 2
            input_ctr = max(input_bytes // (8 * 32) - 1, 0)
            input_bank = _safe_input_bank_for_chunked_copy(plan.config.get("d_loc", "bank_1"), input_ctr)
            input_ctr = _safe_maxpool_input_ctr(input_bank, input_ctr)
            copies.append(
                {
                    "copy_kind": "maxpool2x2",
                    "runtime_block": block.name,
                    "input_table": f"L.{_symbol_name(block.name)}_input_table",
                    "filter_table": f"L.{_symbol_name(block.name)}_filter_table",
                    "post_table": f"L.{_symbol_name(block.name)}_post_table",
                    "output_table": f"L.{_symbol_name(block.name)}_output_table",
                    "input_addr": _tensor_address(program, block.inputs[0].name),
                    "output_addr": _tensor_address(program, block.outputs[0].name),
                    "input_bank": input_bank,
                    "input_ctr": input_ctr,
                    "input_width_minus_one": max(input_shape[3] - 1, 0),
                    "input_width": input_shape[3],
                    "output_width": output_shape[3],
                    "output_width_minus_one": max(output_shape[3] - 1, 0),
                    "channels": input_shape[1],
                    "post_bank": str(plan.config.get("post_loc", "bank_c")),
                    "output_loop": int(plan.config.get("output_loop", 8)),
                    "input_entry": str(plan.entry_labels.get("input", "L.f_input_pp_data_be")),
                    "filter_entry": str(plan.entry_labels.get("filter", "L.f_pool_be")),
                    "post_entry": str(plan.entry_labels.get("post", "L.f_post_main_pool_max_be")),
                    "output_entry": str(plan.entry_labels.get("output", "L.f_output_pool_be")),
                    "input_lib": str(plan.input_lib),
                    "filter_lib": str(plan.filter_lib),
                    "post_lib": str(plan.post_lib),
                    "output_lib": str(plan.output_lib),
                }
            )
        elif isinstance(block, PoolBlock) and block.name in requested_pool_blocks:
            symbol = _symbol_name(block.name)
            input_shape = _shape_ints(block.inputs[0].shape)
            output_shape = _shape_ints(block.outputs[0].shape)
            copies.append(
                {
                    "copy_kind": "pool_passthrough",
                    "runtime_block": block.name,
                    "input_table": f"L.{symbol}_input_table",
                    "post_table": f"L.{symbol}_post_table",
                    "output_table": f"L.{symbol}_output_table",
                    "input_addr": _tensor_address(program, block.inputs[0].name),
                    "output_addr": _tensor_address(program, block.outputs[0].name),
                    "input_bytes": input_shape[1] * input_shape[2] * input_shape[3] * 2,
                    "channels": output_shape[1],
                    "width": output_shape[3],
                    "src_even_bank": "bank_b",
                    "src_odd_bank": "bank_c",
                    "post_even_bank": "bank_e",
                    "post_odd_bank": "bank_f",
                    "input_lib": "",
                    "filter_lib": "",
                    "post_entry": "L.f_post_main_none_be",
                    "output_entry": "L.f_output_main_be",
                    "post_lib": "post_main_none.s",
                    "output_lib": "output_main.s",
                }
            )
        elif isinstance(block, UpsampleBlock) and block.name in requested_upsample_blocks:
            symbol = _symbol_name(block.name)
            input_shape = _shape_ints(block.inputs[0].shape)
            output_shape = _shape_ints(block.outputs[0].shape)
            copies.append(
                {
                    "copy_kind": "upsample",
                    "runtime_block": block.name,
                    "input_table": f"L.{symbol}_input_table",
                    "post_table": f"L.{symbol}_post_table",
                    "output_table": f"L.{symbol}_output_table",
                    "input_addr": _tensor_address(program, block.inputs[0].name),
                    "output_addr": _tensor_address(program, block.outputs[0].name),
                    "input_bytes": input_shape[1] * input_shape[2] * input_shape[3] * 2,
                    "channels": output_shape[1],
                    "input_width": input_shape[3],
                    "src_even_bank": "bank_b",
                    "src_odd_bank": "bank_c",
                    "post_even_bank": "bank_e",
                    "post_odd_bank": "bank_f",
                    "input_lib": "",
                    "filter_lib": "",
                    "post_entry": "L.f_post_main_relu_upsample_be",
                    "output_entry": "L.f_output_main_upsample_be",
                    "post_lib": "post_main_relu_upsample.s",
                    "output_lib": "output_main_upsample.s",
                }
            )
        elif isinstance(block, ConcatBlock) and block.name in requested_concat_blocks:
            if block.name in aliased_concat_blocks:
                continue
            symbol = _symbol_name(block.name)
            output_addr = _tensor_address(program, block.outputs[0].name)
            offset = 0
            for index, tensor in enumerate(block.inputs):
                input_shape = _shape_ints(tensor.shape)
                input_bytes = input_shape[1] * input_shape[2] * input_shape[3] * 2
                copies.append(
                    {
                        "copy_kind": "concat",
                        "runtime_block": f"{block.name}[{index}]",
                        "input_table": f"L.{symbol}_input_table_{index}",
                        "post_table": f"L.{symbol}_post_table_{index}",
                        "output_table": f"L.{symbol}_output_table_{index}",
                        "input_addr": _tensor_address(program, tensor.name),
                        "output_addr": output_addr + offset,
                        "input_bytes": input_bytes,
                        "channels": input_shape[1],
                        "width": input_shape[3],
                        "src_even_bank": "bank_b",
                        "src_odd_bank": "bank_c",
                        "post_even_bank": "bank_e",
                        "post_odd_bank": "bank_f",
                        "input_lib": "",
                        "filter_lib": "",
                        "post_entry": "L.f_post_main_none_be",
                        "output_entry": "L.f_output_main_be",
                        "post_lib": "post_main_none.s",
                        "output_lib": "output_main.s",
                    }
                )
                offset += input_bytes

    if not copies:
        if not replay_blocks:
            return False

    _apply_teacher_resource_order(copies)
    _assign_distinct_conv_output_banks(copies, teacher_runtime_style=teacher_runtime_style)
    idle_jump_reg = "$r1" if copies else "$r0"
    use_legacy_var_tables = _use_legacy_var_tables() and not teacher_ordered
    input_table_operands: dict[str, str] = {}
    filter_table_operands: dict[str, str] = {}
    post_table_operands: dict[str, str] = {}
    output_table_operands: dict[str, str] = {}
    input_start_label = _runtime_start_label(teacher_runtime_style, "L.input_runtime_start")
    filter_start_label = _runtime_start_label(teacher_runtime_style, "L.filter_runtime_start")
    post_start_label = _runtime_start_label(teacher_runtime_style, "L.post_runtime_start")
    output_start_label = _runtime_start_label(teacher_runtime_style, "L.output_runtime_start")
    input_done_label, input_loop_label, input_stop_label = _runtime_done_labels(
        teacher_runtime_style,
        "L.input_runtime_done",
        "L.input_loop_to_death_",
        "L.input_stop",
    )
    filter_done_label, filter_loop_label, filter_stop_label = _runtime_done_labels(
        teacher_runtime_style,
        "L.filter_runtime_done",
        "L.filter_loop_to_death_",
        "L.filter_stop",
    )
    post_done_label, post_loop_label, post_stop_label = _runtime_done_labels(
        teacher_runtime_style,
        "L.post_runtime_done",
        "L.post_loop_to_death_",
        "L.post_stop",
    )
    output_done_label, output_loop_label, output_stop_label = _runtime_done_labels(
        teacher_runtime_style,
        "L.output_runtime_done",
        "L.output_loop_to_death_",
        "L.output_stop",
    )

    lines.append("#")
    lines.append("# Real mixed runtime")
    lines.append("# Selected conv / maxpool / pool passthrough / upsample / concat blocks")
    lines.append("# are emitted into one combined runtime so mixed GSNN stages can")
    lines.append("# coexist in a single build.")
    lines.append("")

    lines.append(".engine input")
    if use_legacy_var_tables:
        input_entries: list[tuple[str, list[str], list[str]]] = []
        for copy in copies:
            if str(copy["copy_kind"]) == "conv":
                notes, values = _capture_table_entry(lambda temp: _append_conv_input_table(temp, copy))
            elif str(copy["copy_kind"]) == "conv0_s1":
                notes, values = _capture_table_entry(lambda temp: _append_conv0_input_table(temp, copy))
            elif str(copy["copy_kind"]) == "maxpool2x2":
                notes, values = _capture_table_entry(lambda temp: _append_maxpool_input_table(temp, copy))
            else:
                notes, values = _capture_table_entry(
                    lambda temp: _append_split_tensor_input_table(
                        temp,
                        str(copy["input_table"]),
                        int(copy["input_addr"]),
                        int(copy["input_bytes"]),
                        str(copy["src_even_bank"]),
                        str(copy["src_odd_bank"]),
                    )
                )
            input_entries.append((str(copy["input_table"]), notes, values))
        for table_name, offset in _append_compact_var_table(lines, input_entries).items():
            input_table_operands[table_name] = f"0x{offset:04X}"
    else:
        lines.append(".data")
        lines.append(".balign 64")
        for copy in copies:
            if str(copy["copy_kind"]) == "conv":
                _append_conv_input_table(lines, copy)
            elif str(copy["copy_kind"]) == "conv0_s1":
                _append_conv0_input_table(lines, copy)
            elif str(copy["copy_kind"]) == "maxpool2x2":
                _append_maxpool_input_table(lines, copy)
            else:
                _append_split_tensor_input_table(
                    lines,
                    str(copy["input_table"]),
                    int(copy["input_addr"]),
                    int(copy["input_bytes"]),
                    str(copy["src_even_bank"]),
                    str(copy["src_odd_bank"]),
                )
    lines.append("")
    lines.append(".text")
    lines.append(f"{input_start_label}:")
    if teacher_runtime_style:
        _append_teacher_common_start(lines)
        _append_teacher_global_frame_init(lines)
        lines.append("  copyi  $g15,1")
        lines.append("  ld     $r15,$r0,2")
        # spec=2 selects the >32-bit address window; the validation board only
        # maps 0x0..0x0FFFFFFF, so the reference image itself is patched to 0.
        lines.append("  copyi  $r15,0")
        lines.append("  copyi  $r2,0")
    else:
        lines.append("  wait   eq,$g15")
        lines.append("  copyi  $r0,0x0FF8")
        lines.append("  copyi  $spec,0")
    for index, copy in enumerate(copies):
        input_table_operand = input_table_operands.get(str(copy["input_table"]), str(copy["input_table"]))
        if teacher_runtime_style:
            if index > 0:
                lines.append("  addi   $r2,$r2,0x10")
        else:
            lines.append(f"  copyi  $r2,{input_table_operand}")
        if teacher_runtime_style and input_table_operand != f"0x{index * 0x10:04X}":
            lines.append(f"  copyi  $r2,{input_table_operand}")
        if str(copy["copy_kind"]) in {"conv", "conv0_s1", "maxpool2x2"}:
            lines.append(f"  calla  $r1,{copy['input_entry']}")
        else:
            lines.append("  calla  $r1,L.f_input_split_tensor_be")
        lines.append("  copyi  $g0,1")
        lines.append("  wait   ne,$g6")
        if index < len(copies) - 1:
            lines.append("  copyi  $g6,0")
    if teacher_runtime_style:
        lines.append(f"{input_done_label}:")
        _append_teacher_done_loop(lines, input_loop_label, input_stop_label, idle_jump_reg)
    else:
        lines.append("  copyui $g15,0x4000")
        lines.append(f"{input_done_label}:")
        lines.append(f"  ja     always,{idle_jump_reg},L.input_runtime_done")
    lines.append("")
    if any(str(copy["copy_kind"]) not in {"conv", "conv0_s1", "maxpool2x2"} for copy in copies):
        _append_split_tensor_input_helpers(lines)
    seen_input_libs: set[str] = set()
    for copy in copies:
        input_lib = str(copy["input_lib"])
        if input_lib and input_lib not in seen_input_libs:
            lines.extend(_resource_text(input_lib))
            lines.append("")
            seen_input_libs.add(input_lib)

    lines.append(".engine filter")
    if any(str(copy["copy_kind"]) in {"conv", "conv0_s1", "maxpool2x2"} for copy in copies):
        if use_legacy_var_tables:
            filter_entries: list[tuple[str, list[str], list[str]]] = []
            for copy in copies:
                if str(copy["copy_kind"]) == "conv":
                    notes, values = _capture_table_entry(lambda temp: _append_conv_filter_table(temp, copy))
                elif str(copy["copy_kind"]) == "conv0_s1":
                    notes, values = _capture_table_entry(lambda temp: _append_conv0_filter_table(temp, copy))
                elif str(copy["copy_kind"]) == "maxpool2x2":
                    notes, values = _capture_table_entry(lambda temp: _append_maxpool_filter_table(temp, copy))
                else:
                    continue
                filter_entries.append((str(copy["filter_table"]), notes, values))
            for table_name, offset in _append_compact_var_table(lines, filter_entries).items():
                filter_table_operands[table_name] = f"0x{offset:04X}"
        else:
            lines.append(".data")
            lines.append(".balign 64")
            for copy in copies:
                if str(copy["copy_kind"]) == "conv":
                    _append_conv_filter_table(lines, copy)
                elif str(copy["copy_kind"]) == "conv0_s1":
                    _append_conv0_filter_table(lines, copy)
                elif str(copy["copy_kind"]) == "maxpool2x2":
                    _append_maxpool_filter_table(lines, copy)
            lines.append("")
    lines.append(".text")
    lines.append(f"{filter_start_label}:")
    # Match the vendor filter driver instruction-for-instruction.  In particular,
    # the per-block stack frame is part of the ABI: $r3 is published in slot 1,
    # $g0 is released only after the template returns, and the current table's
    # remaining-block counter is decremented before advancing to the next row.
    # Omitting those steps leaves the engines numerically close on the first
    # layers but shifts the ping-pong cadence, corrupting the later 3x3/1x1
    # accumulations even though every table is byte-identical to the reference.
    _append_teacher_common_start(lines)
    first_filter_copy = next(
        (
            copy
            for copy in copies
            if str(copy["copy_kind"]) in {"conv", "conv0_s1", "maxpool2x2"}
        ),
        None,
    )
    first_spec_mask = _filter_initial_spec_mask(first_filter_copy)
    lines.append(f"  copyi  $r15,0x{first_spec_mask:04X}")
    for copy in copies:
        lines.append("  wait   ne,$g0")
        if str(copy["copy_kind"]) in {"conv", "conv0_s1", "maxpool2x2"}:
            lines.append("  subi   $r0,$r0,5")
            lines.append("  st     $r3,$r0,1")
            lines.append(f"  calla  $r1,{copy['filter_entry']}")
            lines.append("  addi   $r0,$r0,5")
            lines.append("  copyi  $g0,0")
            lines.append("  ld     $r1,$r0,0")
            lines.append("  subi   $r1,$r1,1")
            lines.append("  st     $r1,$r0,0")
            lines.append("  addi   $r2,$r2,0x10")
            lines.append("  copyi  $r15,0")
        else:
            # Non-conv blocks have no Filter work of their own.  Arm the
            # Post/Output handshakes, but never consume $g6: that signal belongs
            # exclusively to Output->Input.
            lines.append("  copyi  $g2,1")
            lines.append("  copyi  $g3,1")
            lines.append("  copyi  $g0,0")
    lines.append(f"{filter_done_label}:")
    if teacher_runtime_style:
        _append_teacher_done_loop(lines, filter_loop_label, filter_stop_label, "$r0")
    else:
        lines.append("  ja     always,$r0,L.filter_runtime_done")
    lines.append("")
    seen_filter_libs: set[str] = set()
    for copy in copies:
        filter_lib = str(copy["filter_lib"])
        if filter_lib and filter_lib not in seen_filter_libs:
            lines.extend(_resource_text(filter_lib))
            lines.append("")
            seen_filter_libs.add(filter_lib)

    lines.append(".engine post")
    if use_legacy_var_tables:
        post_entries: list[tuple[str, list[str], list[str]]] = []
        for copy in copies:
            notes, values = _capture_table_entry(lambda temp: _append_mixed_post_table(temp, copy))
            post_entries.append((str(copy["post_table"]), notes, values))
        for table_name, offset in _append_compact_var_table(lines, post_entries).items():
            post_table_operands[table_name] = f"0x{offset:04X}"
    else:
        lines.append(".data")
        lines.append(".balign 64")
        for copy in copies:
            _append_mixed_post_table(lines, copy)
        lines.append("")
    lines.append(".text")
    lines.append(f"{post_start_label}:")
    if teacher_runtime_style:
        _append_teacher_common_start(lines)
        lines.append("  copyi  $r2,0")
    else:
        lines.append("  wait   eq,$g15")
        lines.append("  copyi  $r0,0x0FF8")
        lines.append("  copyi  $spec,0")
    for index, copy in enumerate(copies):
        post_table_operand = post_table_operands.get(str(copy["post_table"]), str(copy["post_table"]))
        if teacher_runtime_style:
            if index == 0:
                lines.append("  subi   $r0,$r0,0x2")
                lines.append("  copyi  $r1,1")
                lines.append("  st     $r1,$r0,1")
            else:
                lines.append("  ld     $r1,$r0,0")
                lines.append("  subi   $r1,$r1,1")
                lines.append("  st     $r1,$r0,0")
                lines.append("  addi   $r2,$r2,0x10")
                lines.append("  subi   $r0,$r0,0x2")
                lines.append("  copyi  $r1,1")
                lines.append("  st     $r1,$r0,1")
        else:
            lines.append(f"  copyi  $r2,{post_table_operand}")
        if teacher_runtime_style and post_table_operand != f"0x{index * 0x10:04X}":
            lines.append(f"  copyi  $r2,{post_table_operand}")
        lines.append(f"  calla  $r1,{copy['post_entry']}")
        if teacher_runtime_style:
            lines.append("  addi   $r0,$r0,0x2")
    lines.append(f"{post_done_label}:")
    if teacher_runtime_style:
        _append_teacher_done_loop(lines, post_loop_label, post_stop_label, idle_jump_reg)
    else:
        lines.append(f"  ja     always,{idle_jump_reg},L.post_runtime_done")
    lines.append("")
    seen_post_libs: set[str] = set()
    for copy in copies:
        post_lib = str(copy["post_lib"])
        if post_lib not in seen_post_libs:
            lines.extend(_resource_text(post_lib))
            lines.append("")
            seen_post_libs.add(post_lib)

    lines.append(".engine output")
    if use_legacy_var_tables:
        output_entries: list[tuple[str, list[str], list[str]]] = []
        for block in replay_blocks:
            symbol = _symbol_name(block.name)
            table_name = f"L.{symbol}_replay_output_table"
            notes, values = _capture_table_entry(lambda temp: _append_replay_output_table(temp, block))
            output_entries.append((table_name, notes, values))
        for copy in copies:
            notes, values = _capture_table_entry(lambda temp: _append_mixed_output_table(temp, copy))
            output_entries.append((str(copy["output_table"]), notes, values))
        for table_name, offset in _append_compact_var_table(lines, output_entries).items():
            output_table_operands[table_name] = f"0x{offset:04X}"
    else:
        lines.append(".data")
        lines.append(".balign 64")
        for block in replay_blocks:
            _append_replay_output_table(lines, block)
        for copy in copies:
            _append_mixed_output_table(lines, copy)
        lines.append("")
    lines.append(".text")
    lines.append(f"{output_start_label}:")
    if teacher_runtime_style:
        _append_teacher_common_start(lines)
        _append_teacher_global_frame_init(lines)
        lines.append("  copyi  $g6,1")
        lines.append("  copyi  $r15,0")
        lines.append("  copyi  $r2,0")
    else:
        lines.append("  wait   eq,$g15")
        lines.append("  copyi  $r0,0x0FF8")
        lines.append("  copyi  $spec,0")
    if copies or replay_blocks:
        # The replay/preload path keeps the single global gate; the per-copy
        # path below handshakes $g1 once per block (Filter raises it after each
        # conv), matching Input's per-block $g6 wait.
        if preload_only or replay_blocks:
            lines.append("  wait   ne,$g1")
    if preload_only:
        for _block in replay_blocks:
            lines.append("  copyi  $g6,1")
    else:
        for block_index, block in enumerate(replay_blocks):
            symbol = _symbol_name(block.name)
            replay_table_name = f"L.{symbol}_replay_output_table"
            replay_table_operand = output_table_operands.get(replay_table_name, replay_table_name)
            if teacher_runtime_style:
                if block_index > 0:
                    lines.append("  addi   $r2,$r2,0x10")
            else:
                lines.append(f"  copyi  $r2,{replay_table_operand}")
            if teacher_runtime_style and replay_table_operand != f"0x{block_index * 0x10:04X}":
                lines.append(f"  copyi  $r2,{replay_table_operand}")
            lines.append("  ld     $base1,$r2,0")
            lines.append("  ld     $base0,$r2,1")
            lines.append("  ld     $ctr,$r2,2")
            lines.append("  copyi  $incr0,0x0010")
            lines.append("  copyi  $incr1,0x0010")
            lines.append("  outputi fp16")
            lines.append("  copyi  $g6,1")
    for index, copy in enumerate(copies):
        output_table_operand = output_table_operands.get(str(copy["output_table"]), str(copy["output_table"]))
        if teacher_runtime_style:
            base_index = len(replay_blocks) + index
            lines.append("  wait   eq,$g6")
            if base_index == 0:
                lines.append("  subi   $r0,$r0,0x2")
                lines.append("  copyi  $r1,1")
                lines.append("  st     $r1,$r0,1")
            else:
                lines.append("  ld     $r1,$r0,0")
                lines.append("  subi   $r1,$r1,1")
                lines.append("  st     $r1,$r0,0")
                lines.append("  addi   $r2,$r2,0x10")
                lines.append("  subi   $r0,$r0,0x2")
                lines.append("  copyi  $r1,1")
                lines.append("  st     $r1,$r0,1")
        else:
            # Mixed output templates synchronize through $g4/$g5 themselves.
            # $g1 is Input's pool-data-ready flag; consuming it here steals the
            # handshake from f_pool_be and deadlocks the first maxpool block.
            lines.append(f"  copyi  $r2,{output_table_operand}")
        if teacher_runtime_style and output_table_operand != f"0x{(len(replay_blocks) + index) * 0x10:04X}":
            lines.append(f"  copyi  $r2,{output_table_operand}")
        lines.append(f"  calla  $r1,{copy['output_entry']}")
        if teacher_runtime_style:
            lines.append("  addi   $r0,$r0,0x2")
        lines.append("  copyi  $g6,1")
    lines.append(f"{output_done_label}:")
    if teacher_runtime_style:
        _append_teacher_done_loop(lines, output_loop_label, output_stop_label, idle_jump_reg)
    else:
        lines.append(f"  ja     always,{idle_jump_reg},L.output_runtime_done")
    lines.append("")
    seen_output_libs: set[str] = set()
    for copy in copies:
        output_lib = str(copy["output_lib"])
        if output_lib not in seen_output_libs:
            lines.extend(_resource_text(output_lib))
            lines.append("")
            seen_output_libs.add(output_lib)
    return True


def _append_pool_passthrough_post_table(lines: list[str], copy: dict[str, int | str]) -> None:
    width = int(copy["width"])
    channels = int(copy["channels"])
    _append_table_notes(
        lines,
        str(copy["post_table"]),
        [
            "fe_bank",
            "fo_bank",
            "spatial_loop_ctr",
            "reserved",
            "poste_bank",
            "posto_bank",
            "channels",
            "width",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(copy["post_table"]),
        [
            str(copy["src_even_bank"]),
            str(copy["src_odd_bank"]),
            str(max((width * width) // 4 - 1, 0)),
            "0",
            str(copy["post_even_bank"]),
            str(copy["post_odd_bank"]),
            str(channels),
            str(width),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_pool_passthrough_output_table(lines: list[str], copy: dict[str, int | str]) -> None:
    width = int(copy["width"])
    channels = int(copy["channels"])
    _append_table_notes(
        lines,
        str(copy["output_table"]),
        [
            "poste_bank",
            "posto_bank",
            "logical_output_addr",
            "output_loop",
            "spatial_loop_ctr",
            "channels",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(copy["output_table"]),
        [
            str(copy["post_even_bank"]),
            str(copy["post_odd_bank"]),
            f"0x{int(copy['output_addr']):08X}",
            "8",
            str(max((width * width) // 8 - 1, 0)),
            str(channels),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_real_pool_passthrough_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _real_pool_passthrough_runtime_blocks(program)
    if not blocks:
        return False

    copies: list[dict[str, int | str]] = []
    for block in blocks:
        symbol = _symbol_name(block.name)
        input_shape = _shape_ints(block.inputs[0].shape)
        output_shape = _shape_ints(block.outputs[0].shape)
        copies.append(
            {
                "input_table": f"L.{symbol}_input_table",
                "post_table": f"L.{symbol}_post_table",
                "output_table": f"L.{symbol}_output_table",
                "input_addr": _tensor_address(program, block.inputs[0].name),
                "output_addr": _tensor_address(program, block.outputs[0].name),
                "input_bytes": input_shape[1] * input_shape[2] * input_shape[3] * 2,
                "channels": output_shape[1],
                "width": output_shape[3],
                "src_even_bank": "bank_b",
                "src_odd_bank": "bank_c",
                "post_even_bank": "bank_e",
                "post_odd_bank": "bank_f",
            }
        )
    return _append_real_tensor_copy_runtime(
        lines,
        "pool1x1 passthrough",
        copies,
        "post_main_none.s",
        "L.f_post_main_none_be",
        "output_main.s",
        "L.f_output_main_be",
        _append_pool_passthrough_post_table,
        _append_pool_passthrough_output_table,
    )


def _append_upsample_post_table(lines: list[str], copy: dict[str, int | str]) -> None:
    in_width = int(copy["input_width"])
    channels = int(copy["channels"])
    _append_table_notes(
        lines,
        str(copy["post_table"]),
        [
            "fe_bank",
            "fo_bank",
            "reserved",
            "reserved",
            "poste_bank",
            "posto_bank",
            "channels",
            "input_width",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(copy["post_table"]),
        [
            str(copy["src_even_bank"]),
            str(copy["src_odd_bank"]),
            "0",
            "0",
            str(copy["post_even_bank"]),
            str(copy["post_odd_bank"]),
            str(channels),
            str(in_width),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_upsample_output_table(lines: list[str], copy: dict[str, int | str]) -> None:
    channels = int(copy["channels"])
    _append_table_notes(
        lines,
        str(copy["output_table"]),
        [
            "poste_bank",
            "posto_bank",
            "logical_output_addr",
            "output_loop",
            "unused_controller_slot",
            "channels",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
            "reserved",
        ],
    )
    _append_word_table(
        lines,
        str(copy["output_table"]),
        [
            str(copy["post_even_bank"]),
            str(copy["post_odd_bank"]),
            f"0x{int(copy['output_addr']):08X}",
            "8",
            "0",
            str(channels),
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
        ],
    )
    lines.append(".balign 64")


def _append_real_upsample_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _real_upsample_runtime_blocks(program)
    if not blocks:
        return False

    copies: list[dict[str, int | str]] = []
    for block in blocks:
        symbol = _symbol_name(block.name)
        input_shape = _shape_ints(block.inputs[0].shape)
        output_shape = _shape_ints(block.outputs[0].shape)
        copies.append(
            {
                "input_table": f"L.{symbol}_input_table",
                "post_table": f"L.{symbol}_post_table",
                "output_table": f"L.{symbol}_output_table",
                "input_addr": _tensor_address(program, block.inputs[0].name),
                "output_addr": _tensor_address(program, block.outputs[0].name),
                "input_bytes": input_shape[1] * input_shape[2] * input_shape[3] * 2,
                "channels": output_shape[1],
                "input_width": input_shape[3],
                "src_even_bank": "bank_b",
                "src_odd_bank": "bank_c",
                "post_even_bank": "bank_e",
                "post_odd_bank": "bank_f",
            }
        )
    return _append_real_tensor_copy_runtime(
        lines,
        "upsample",
        copies,
        "post_main_relu_upsample.s",
        "L.f_post_main_relu_upsample_be",
        "output_main_upsample.s",
        "L.f_output_main_upsample_be",
        _append_upsample_post_table,
        _append_upsample_output_table,
    )


def _append_real_concat_runtime(lines: list[str], program: LoweredProgram) -> bool:
    blocks = _real_concat_runtime_blocks(program)
    if not blocks:
        return False

    copies: list[dict[str, int | str]] = []
    for block in blocks:
        symbol = _symbol_name(block.name)
        output_addr = _tensor_address(program, block.outputs[0].name)
        offset = 0
        for index, tensor in enumerate(block.inputs):
            input_shape = _shape_ints(tensor.shape)
            input_bytes = input_shape[1] * input_shape[2] * input_shape[3] * 2
            copies.append(
                {
                    "input_table": f"L.{symbol}_input_table_{index}",
                    "post_table": f"L.{symbol}_post_table_{index}",
                    "output_table": f"L.{symbol}_output_table_{index}",
                    "input_addr": _tensor_address(program, tensor.name),
                    "output_addr": output_addr + offset,
                    "input_bytes": input_bytes,
                    "channels": input_shape[1],
                    "width": input_shape[3],
                    "src_even_bank": "bank_b",
                    "src_odd_bank": "bank_c",
                    "post_even_bank": "bank_e",
                    "post_odd_bank": "bank_f",
                }
            )
            offset += input_bytes
    return _append_real_tensor_copy_runtime(
        lines,
        "concat",
        copies,
        "post_main_none.s",
        "L.f_post_main_none_be",
        "output_main.s",
        "L.f_output_main_be",
        _append_pool_passthrough_post_table,
        _append_pool_passthrough_output_table,
    )


def _append_conv_template(lines: list[str], block: ConvBlock, template_name: str) -> None:
    symbol = _symbol_name(block.name)
    input_shape = "x".join(str(dim) for dim in block.inputs[0].shape)
    output_shape = "x".join(str(dim) for dim in block.outputs[0].shape)
    legacy = choose_legacy_resources(block, template_name)

    lines.append(f"# ---- {template_name} template: {block.name} ----")
    if legacy.input_lib or legacy.filter_lib or legacy.post_lib or legacy.output_lib:
        lines.append("# legacy-resource-plan:")
        if legacy.input_lib:
            lines.append(f"#   input_lib:  aitools/resource/{legacy.input_lib}")
        if legacy.filter_lib:
            lines.append(f"#   filter_lib: aitools/resource/{legacy.filter_lib}")
        if legacy.post_lib:
            lines.append(f"#   post_lib:   aitools/resource/{legacy.post_lib}")
        if legacy.output_lib:
            lines.append(f"#   output_lib: aitools/resource/{legacy.output_lib}")
        if legacy.config:
            lines.append(f"#   config:     {legacy.config}")
        if legacy.entry_labels:
            lines.append(f"#   entries:    {legacy.entry_labels}")
        if legacy.bridge_examples:
            lines.append(f"#   bridge_examples: {legacy.bridge_examples}")
        if legacy.bridge_includes:
            lines.append(f"#   bridge_includes: {legacy.bridge_includes}")
        for reason in legacy.rationale:
            lines.append(f"#   note:       {reason}")
    lines.append(".engine input")
    lines.append(".data")
    lines.append(f"L.{symbol}_weight_ptr: .word G.{symbol}_weight")
    if block.materialized_bias_path:
        lines.append(f"L.{symbol}_bias_ptr:   .word G.{symbol}_bias")
    lines.append(f"L.{symbol}_out_addr:   .word 0x{(block.outputs[0].address or 0):08X}")
    lines.append("")
    lines.append(".text")
    lines.append(f"L.{symbol}_input_setup:")
    lines.append(f"  # block: {block.name}")
    lines.append(f"  # input : {input_shape}")
    lines.append(f"  # output: {output_shape}")
    lines.append(f"  # weight: G.{symbol}_weight")
    if block.materialized_bias_path:
        lines.append(f"  # bias  : G.{symbol}_bias")
    lines.append(f"  # TODO: emit input-engine moves for {block.name}")
    lines.append("")
    lines.append(".engine filter")
    lines.append(".text")
    lines.append(f"L.{symbol}_filter_core:")
    lines.append(f"  # template={template_name}")
    lines.append(f"  # kernel={block.kernel_shape} stride={block.strides} pad={block.pads}")
    lines.append(f"  # channels={block.weight_shape}")
    if block.fused_pool:
        lines.append(f"  # fused_pool={block.fused_pool} kernel={block.pool_kernel_shape} stride={block.pool_strides}")
    lines.append(f"  # TODO: emit filter-engine convolution for {block.name}")
    lines.append("")
    lines.append(".engine post")
    lines.append(".text")
    lines.append(f"L.{symbol}_post_core:")
    if block.activation:
        lines.append(f"  # Fused activation: {block.activation}")
    else:
        lines.append(f"  # No activation fused for {block.name}")
    lines.append(f"  # TODO: emit post-engine stage for {block.name}")
    lines.append("")
    lines.append(".engine output")
    lines.append(".text")
    lines.append(f"L.{symbol}_output_core:")
    lines.append(f"  # logical_out_addr=0x{(block.outputs[0].address or 0):08X}")
    lines.append(f"  # TODO: emit output-engine writeback for {block.name}")
    lines.append("")


def _append_pool_template(lines: list[str], block: PoolBlock, template_name: str) -> None:
    symbol = _symbol_name(block.name)
    legacy = choose_legacy_resources(block, template_name)
    lines.append(f"# ---- pool template: {block.name} ----")
    if legacy.input_lib or legacy.filter_lib or legacy.post_lib or legacy.output_lib:
        lines.append("# legacy-resource-plan:")
        if legacy.input_lib:
            lines.append(f"#   input_lib:  aitools/resource/{legacy.input_lib}")
        if legacy.filter_lib:
            lines.append(f"#   filter_lib: aitools/resource/{legacy.filter_lib}")
        if legacy.post_lib:
            lines.append(f"#   post_lib:   aitools/resource/{legacy.post_lib}")
        if legacy.output_lib:
            lines.append(f"#   output_lib: aitools/resource/{legacy.output_lib}")
        if legacy.config:
            lines.append(f"#   config:     {legacy.config}")
        if legacy.entry_labels:
            lines.append(f"#   entries:    {legacy.entry_labels}")
        if legacy.bridge_examples:
            lines.append(f"#   bridge_examples: {legacy.bridge_examples}")
        if legacy.bridge_includes:
            lines.append(f"#   bridge_includes: {legacy.bridge_includes}")
        for reason in legacy.rationale:
            lines.append(f"#   note:       {reason}")
    lines.append(".engine post")
    lines.append(".text")
    lines.append(f"L.{symbol}_pool_core:")
    lines.append(f"  # template={template_name}")
    lines.append(f"  # kernel={block.kernel_shape} stride={block.strides} pad={block.pads}")
    lines.append(f"  # input ={block.inputs[0].shape}")
    lines.append(f"  # output={block.outputs[0].shape}")
    lines.append(f"  # TODO: emit pooling stage for {block.name}")
    lines.append("")


def _append_upsample_template(lines: list[str], block: UpsampleBlock) -> None:
    symbol = _symbol_name(block.name)
    legacy = choose_legacy_resources(block, "upsample_nearest_x2")
    lines.append(f"# ---- upsample template: {block.name} ----")
    if legacy.post_lib or legacy.output_lib:
        lines.append("# legacy-resource-plan:")
        if legacy.post_lib:
            lines.append(f"#   post_lib:   aitools/resource/{legacy.post_lib}")
        if legacy.output_lib:
            lines.append(f"#   output_lib: aitools/resource/{legacy.output_lib}")
        if legacy.bridge_examples:
            lines.append(f"#   bridge_examples: {legacy.bridge_examples}")
        if legacy.bridge_includes:
            lines.append(f"#   bridge_includes: {legacy.bridge_includes}")
        for reason in legacy.rationale:
            lines.append(f"#   note:       {reason}")
    lines.append(".engine post")
    lines.append(".text")
    lines.append(f"L.{symbol}_upsample_core:")
    lines.append(f"  # mode={block.mode}")
    lines.append(f"  # scales={block.scales}")
    lines.append(f"  # input ={block.inputs[0].shape}")
    lines.append(f"  # output={block.outputs[0].shape}")
    lines.append(f"  # TODO: emit upsample stage for {block.name}")
    lines.append("")


def _append_concat_template(lines: list[str], block: ConcatBlock) -> None:
    symbol = _symbol_name(block.name)
    lines.append(f"# ---- concat template: {block.name} ----")
    lines.append(".engine output")
    lines.append(".text")
    lines.append(f"L.{symbol}_concat_core:")
    lines.append(f"  # axis={block.axis}")
    lines.append(f"  # inputs={[tensor.shape for tensor in block.inputs]}")
    lines.append(f"  # output={block.outputs[0].shape}")
    lines.append(f"  # TODO: emit concat stage for {block.name}")
    lines.append("")


def _append_eltwise_template(lines: list[str], block: EltwiseBlock) -> None:
    symbol = _symbol_name(block.name)
    legacy = choose_legacy_resources(block, "eltwise_add" if block.operation == "sum" else "eltwise_generic")
    lines.append(f"# ---- eltwise template: {block.name} ----")
    if legacy.rationale:
        lines.append("# legacy-resource-plan:")
        for reason in legacy.rationale:
            lines.append(f"#   note:       {reason}")
    lines.append(".engine post")
    lines.append(".text")
    lines.append(f"L.{symbol}_eltwise_core:")
    lines.append(f"  # operation={block.operation}")
    lines.append(f"  # inputs={[tensor.shape for tensor in block.inputs]}")
    lines.append(f"  # output={block.outputs[0].shape}")
    lines.append(f"  # TODO: emit eltwise stage for {block.name}")
    lines.append("")


def emit_asm(program: LoweredProgram) -> str:
    ddr_base = _metadata_int(program, "ddr_base", 0x000000)
    ddr_weight_offset = _metadata_int(program, "ddr_weight_offset", 0x000000)
    ddr_input_offset = _metadata_int(program, "ddr_input_offset", 0x000000)
    ddr_input_num = _metadata_int(program, "ddr_input_num", 1)
    ddr_output_offset = _metadata_int(program, "ddr_output_offset", 0x000000)
    ddr_output_num = _metadata_int(program, "ddr_output_num", 0)
    ddr_temp_offset = _metadata_int(program, "ddr_temp_offset", 0x000000)
    lines: list[str] = []
    lines.append(f"# GSNN assembly skeleton for {program.model_name}")
    lines.append("#")
    lines.append("# This file is intentionally a first-pass skeleton.")
    lines.append("# It captures the lowered block order, tensor layout, and template")
    lines.append("# hints so the real per-engine code generator can be filled in next.")
    lines.append("")
    lines.append(f".def ddr_base,0x{ddr_base:06x}")
    lines.append(f".def ddr_weight_offset,0x{ddr_weight_offset:06x}")
    lines.append(f".def ddr_input_offset,0x{ddr_input_offset:06x}")
    lines.append(f".def ddr_input_num,{ddr_input_num}")
    lines.append(f".def ddr_output_offset,0x{ddr_output_offset:06x}")
    lines.append(f".def ddr_output_num,{ddr_output_num}")
    lines.append(f".def ddr_temp_offset,0x{ddr_temp_offset:06x}")
    lines.append(".def bank_0,0x00000")
    lines.append(".def bank_1,0x04000")
    lines.append(".def bank_2,0x08000")
    lines.append(".def bank_3,0x0C000")
    lines.append(".def bank_4,0x10000")
    lines.append(".def bank_5,0x14000")
    lines.append(".def bank_6,0x18000")
    lines.append(".def bank_7,0x1C000")
    lines.append(".def bank_8,0x20000")
    lines.append(".def bank_9,0x24000")
    lines.append(".def bank_a,0x28000")
    lines.append(".def bank_b,0x2C000")
    lines.append(".def bank_c,0x30000")
    lines.append(".def bank_d,0x34000")
    lines.append(".def bank_e,0x38000")
    lines.append(".def bank_f,0x3C000")
    lines.append(".initial $g0,0")
    lines.append(".initial $g1,0")
    lines.append(".initial $g2,0")
    lines.append(".initial $g3,0")
    lines.append(".initial $g4,0")
    lines.append(".initial $g5,0")
    lines.append(".initial $g6,0")
    lines.append(".initial $g7,0")
    lines.append(".initial $g8,ddr_base")
    lines.append(".initial $g9,ddr_weight_offset")
    lines.append(".initial $g10,ddr_input_offset")
    lines.append(".initial $g11,ddr_input_num")
    lines.append(".initial $g12,ddr_temp_offset")
    lines.append(".initial $g13,ddr_output_offset")
    lines.append(".initial $g14,ddr_output_num")
    lines.append(".initial $ctl,0xfc")
    # The weight/bias data bundle already opened the single canonical
    # ".memory" region; opening another one here produced a non-standard
    # multi-block image that the vendor gsnn-as misplaces (see HANDOFF).
    lines.append("# .memory owned by weights_bundle.s")
    lines.append("")
    lines.append("# Lowered block summary")
    for op in program.lowered_ops:
        lines.append(f"# {op.block_name}: {op.template_name} engines={','.join(op.engine_plan)}")
        note_texts = [str(note) for note in op.notes]
        block = _find_block(program, op.block_name)
        if (
            block
            and hasattr(block, "materialized_weight_path")
            and getattr(block, "materialized_weight_path")
            and not any(note.startswith("weight_pack=") for note in note_texts)
        ):
            note_texts.append("weight_pack=none")
        for note in note_texts:
            lines.append(f"#   note: {note}")
        if block and hasattr(block, "materialized_weight_path") and getattr(block, "materialized_weight_path"):
            lines.append(f"#   weight: {getattr(block, 'materialized_weight_path')}")
        if block and hasattr(block, "materialized_bias_path") and getattr(block, "materialized_bias_path"):
            lines.append(f"#   bias:   {getattr(block, 'materialized_bias_path')}")
        if block:
            lines.append(f"#   symbol: {_symbol_name(block.name)}")
    lines.append("")
    lines.append("# Tensor layout summary")
    for entry in program.layout:
        lines.append(
            f"# {entry.tensor_name}: addr=0x{entry.address:08x} size={entry.size_bytes} storage={entry.storage_size_bytes or entry.size_bytes} bank={entry.bank} shape={entry.shape}"
        )
    lines.append("")

    has_reference_replay_runtime = _append_reference_replay_runtime(lines, program)
    has_real_mixed_runtime = False
    if not has_reference_replay_runtime:
        has_real_mixed_runtime = _append_real_mixed_runtime(lines, program)

    if has_reference_replay_runtime:
        lines.append("#")
        lines.append("# Skeleton block bodies omitted in replay build.")
        lines.append("# Reason: replay mode uses a dedicated output-engine validation path.")
        lines.append("")
    elif has_real_mixed_runtime:
        lines.append("#")
        lines.append("# Skeleton block bodies omitted in this build.")
        lines.append("# Reason: the selected mixed runtime already emits real GSNN")
        lines.append("# input/post/output instructions.")
        lines.append("")
    else:
        for op in program.lowered_ops:
            block = _find_block(program, op.block_name)
            if isinstance(block, ConvBlock):
                _append_conv_template(lines, block, op.template_name)
            elif isinstance(block, PoolBlock):
                _append_pool_template(lines, block, op.template_name)
            elif isinstance(block, UpsampleBlock):
                _append_upsample_template(lines, block)
            elif isinstance(block, ConcatBlock):
                _append_concat_template(lines, block)
            elif isinstance(block, EltwiseBlock):
                _append_eltwise_template(lines, block)

    if (
        not has_reference_replay_runtime
        and not has_real_mixed_runtime
    ):
        lines.append(".engine input")
        lines.append(".text")
        lines.append("L.input_idle:")
        lines.append("  wait  eq,$g15")
        lines.append("  copyui $g15,0x4000")
        lines.append("  ja    L.input_idle")
        lines.append("")
        lines.append(".engine filter")
        lines.append(".text")
        lines.append("L.filter_idle:")
        lines.append("  wait  ne,$g1")
        lines.append("  ja    L.filter_idle")
        lines.append("")
        lines.append(".engine post")
        lines.append(".text")
        lines.append("L.post_idle:")
        lines.append("  wait  ne,$g2")
        lines.append("  ja    L.post_idle")
        lines.append("")
        lines.append(".engine output")
        lines.append(".text")
        lines.append("L.output_idle:")
        lines.append("  wait  ne,$g3")
        lines.append("  ja    L.output_idle")
        lines.append("")
    return "\n".join(lines)
