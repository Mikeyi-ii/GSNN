from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from compiler.gsnn_ir import (
    BlockBase,
    ConcatBlock,
    ConvBlock,
    LayoutEntry,
    LoweredOp,
    LoweredProgram,
    TensorSpec,
)


@dataclass(frozen=True)
class SpatialTile:
    """One hardware-sized patch and its valid output core.

    The current legacy convolution templates operate on a 16x16 spatial tile.
    For a 3x3 convolution, only the central 14x14 region is independent of the
    out-of-patch neighbours.  Tiles therefore overlap by one halo element on
    each side and advance by the 14x14 core.
    """

    index: int
    core_y: int
    core_x: int
    core_h: int
    core_w: int
    patch_y: int
    patch_x: int
    patch_h: int
    patch_w: int
    core_offset_y: int
    core_offset_x: int


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _shape_ints(shape: list[int | str]) -> list[int]:
    result: list[int] = []
    for dim in shape:
        if not isinstance(dim, int):
            raise ValueError(f"spatial tiling requires static integer shapes, got {shape!r}")
        result.append(dim)
    return result


def plan_spatial_tiles(
    height: int,
    width: int,
    *,
    tile_size: int = 16,
    halo: int = 1,
) -> list[SpatialTile]:
    if height <= 0 or width <= 0:
        raise ValueError(f"spatial dimensions must be positive, got {height}x{width}")
    if tile_size <= 2 * halo:
        raise ValueError(
            f"tile_size={tile_size} must be greater than 2*halo={2 * halo}"
        )
    core_size = tile_size - 2 * halo
    tiles: list[SpatialTile] = []
    index = 0
    for core_y in range(0, height, core_size):
        core_h = min(core_size, height - core_y)
        for core_x in range(0, width, core_size):
            core_w = min(core_size, width - core_x)
            max_patch_y = max(height - tile_size, 0)
            max_patch_x = max(width - tile_size, 0)
            patch_y = min(max(core_y - halo, 0), max_patch_y)
            patch_x = min(max(core_x - halo, 0), max_patch_x)
            tiles.append(
                SpatialTile(
                    index=index,
                    core_y=core_y,
                    core_x=core_x,
                    core_h=core_h,
                    core_w=core_w,
                    patch_y=patch_y,
                    patch_x=patch_x,
                    patch_h=tile_size,
                    patch_w=tile_size,
                    core_offset_y=core_y - patch_y,
                    core_offset_x=core_x - patch_x,
                )
            )
            index += 1
    return tiles


def tile_plan_to_dict(
    tiles: list[SpatialTile],
    *,
    tile_size: int,
    halo: int,
    height: int,
    width: int,
) -> dict[str, Any]:
    return {
        "layout": "tile_major_patch",
        "tile_size": tile_size,
        "halo": halo,
        "core_size": tile_size - 2 * halo,
        "logical_height": height,
        "logical_width": width,
        "tile_count": len(tiles),
        "tiles": [
            {
                "index": tile.index,
                "core_y": tile.core_y,
                "core_x": tile.core_x,
                "core_h": tile.core_h,
                "core_w": tile.core_w,
                "patch_y": tile.patch_y,
                "patch_x": tile.patch_x,
                "patch_h": tile.patch_h,
                "patch_w": tile.patch_w,
                "core_offset_y": tile.core_offset_y,
                "core_offset_x": tile.core_offset_x,
            }
            for tile in tiles
        ],
    }


def pack_nchw_tiles(
    array: np.ndarray,
    tiles: list[SpatialTile],
    *,
    tile_size: int = 16,
) -> np.ndarray:
    """Convert an NCHW tensor to contiguous tile-major 16x16 patches."""

    values = np.asarray(array)
    if values.ndim == 4:
        if values.shape[0] != 1:
            raise ValueError(f"expected N=1 input, got shape {values.shape}")
        values = values[0]
    if values.ndim != 3:
        raise ValueError(f"expected CHW or NCHW input, got shape {values.shape}")
    channels, height, width = values.shape
    packed = np.zeros((len(tiles), channels, tile_size, tile_size), dtype=values.dtype)
    for tile in tiles:
        src_y0 = max(0, tile.patch_y)
        src_y1 = min(height, tile.patch_y + tile_size)
        src_x0 = max(0, tile.patch_x)
        src_x1 = min(width, tile.patch_x + tile_size)
        if src_y0 >= src_y1 or src_x0 >= src_x1:
            continue
        dst_y0 = src_y0 - tile.patch_y
        dst_y1 = src_y1 - tile.patch_y
        dst_x0 = src_x0 - tile.patch_x
        dst_x1 = src_x1 - tile.patch_x
        packed[
            tile.index,
            :,
            dst_y0:dst_y1,
            dst_x0:dst_x1,
        ] = values[:, src_y0:src_y1, src_x0:src_x1]
    return packed


def unpack_tiled_cores(
    patched: np.ndarray,
    tiles: list[SpatialTile],
    *,
    height: int,
    width: int,
    halo: int = 1,
) -> np.ndarray:
    """Reassemble valid core regions from tile-major patches into NCHW."""

    values = np.asarray(patched)
    if values.ndim != 4:
        raise ValueError(f"expected [tile,channel,h,w], got {values.shape}")
    if values.shape[0] != len(tiles):
        raise ValueError(f"expected {len(tiles)} tiles, got {values.shape[0]}")
    channel_count = values.shape[1]
    result = np.zeros((1, channel_count, height, width), dtype=values.dtype)
    for tile in tiles:
        result[
            0,
            :,
            tile.core_y:tile.core_y + tile.core_h,
            tile.core_x:tile.core_x + tile.core_w,
        ] = values[
            tile.index,
            :,
            tile.core_offset_y:tile.core_offset_y + tile.core_h,
            tile.core_offset_x:tile.core_offset_x + tile.core_w,
        ]
    return result


def _block_is_3x3(block: BlockBase) -> bool:
    return isinstance(block, ConvBlock) and [int(v) for v in block.kernel_shape] == [3, 3]


def _validate_supported_graph(program: LoweredProgram) -> None:
    producers: dict[str, BlockBase] = {
        tensor.name: block for block in program.blocks for tensor in block.outputs
    }
    consumers: dict[str, list[BlockBase]] = {}
    for block in program.blocks:
        for tensor in block.inputs:
            consumers.setdefault(tensor.name, []).append(block)

    for block in program.blocks:
        if not isinstance(block, (ConvBlock, ConcatBlock)):
            raise ValueError(
                "spatial tiling currently supports Conv and terminal Concat blocks; "
                f"got {type(block).__name__} for {block.name!r}"
            )
        if _block_is_3x3(block):
            for tensor in block.outputs:
                for consumer in consumers.get(tensor.name, []):
                    if isinstance(consumer, ConvBlock):
                        raise ValueError(
                            "spatial tiling cannot safely feed a 3x3 tile boundary into "
                            f"another convolution: {block.name!r} -> {consumer.name!r}"
                        )

    concat_blocks = [block for block in program.blocks if isinstance(block, ConcatBlock)]
    for concat in concat_blocks:
        for tensor in concat.outputs:
            if any(isinstance(consumer, ConvBlock) for consumer in consumers.get(tensor.name, [])):
                raise ValueError(
                    f"only terminal concat is supported by the first tiling pass: {concat.name!r}"
                )


def _tile_name(name: str, index: int) -> str:
    return f"{name}/spatial_tile_{index:02d}"


def _tensor_channels(tensor: TensorSpec) -> int:
    shape = _shape_ints(tensor.shape)
    if len(shape) != 4:
        raise ValueError(f"spatial tiling expects NCHW tensors, got {tensor.shape!r}")
    return shape[1]


def tile_spatial_program(
    program: LoweredProgram,
    *,
    tile_size: int = 16,
    halo: int = 1,
    arena_base: int | None = None,
    input_base: int | None = None,
) -> LoweredProgram:
    """Tile a static spatial program into hardware-sized 16x16 patches.

    This first implementation is deliberately conservative.  It supports
    Conv-only chains and a terminal channel concat, and rejects any path where
    a 3x3 tile boundary could be consumed by another convolution.  Fire2 fits
    this contract because its 3x3 branch ends at concat.
    """

    _validate_supported_graph(program)
    conv_blocks = [block for block in program.blocks if isinstance(block, ConvBlock)]
    if not conv_blocks:
        raise ValueError("spatial tiling needs at least one convolution block")

    first_shape = _shape_ints(conv_blocks[0].inputs[0].shape)
    if len(first_shape) != 4:
        raise ValueError(f"expected NCHW input, got {first_shape!r}")
    height, width = first_shape[2], first_shape[3]
    tiles = plan_spatial_tiles(height, width, tile_size=tile_size, halo=halo)

    tensor_shapes: dict[str, list[int | str]] = {
        program.input_tensor.name: list(program.input_tensor.shape)
    }
    tensor_order: list[str] = []
    for block in program.blocks:
        for tensor in block.inputs + block.outputs:
            if tensor.name not in tensor_shapes:
                tensor_shapes[tensor.name] = list(tensor.shape)
                tensor_order.append(tensor.name)

    output_names = [tensor.name for tensor in program.output_tensors]
    output_name_set = set(output_names)
    non_input_order = [name for name in tensor_order if name != program.input_tensor.name]

    bases: dict[str, int] = {}
    cursor = _align_up(int(arena_base if arena_base is not None else (program.input_tensor.address or 0x00800000)), 32)
    for name in non_input_order:
        if name in output_name_set:
            continue
        channels = int(tensor_shapes[name][1])
        slot_bytes = channels * tile_size * tile_size * 2
        bases[name] = cursor
        cursor = _align_up(cursor + len(tiles) * slot_bytes, 32)
    for name in output_names:
        channels = int(tensor_shapes[name][1])
        slot_bytes = channels * tile_size * tile_size * 2
        bases[name] = cursor
        cursor = _align_up(cursor + len(tiles) * slot_bytes, 32)

    input_address = int(input_base if input_base is not None else (program.input_tensor.address or 0))
    input_channels = int(tensor_shapes[program.input_tensor.name][1])
    input_slot_bytes = input_channels * tile_size * tile_size * 2

    layout: list[LayoutEntry] = []
    entry_by_tile: dict[tuple[str, int], LayoutEntry] = {}

    def add_tensor_layout(name: str, base: int, bank: str) -> None:
        shape = _shape_ints(tensor_shapes[name])
        channels = shape[1]
        slot_bytes = channels * tile_size * tile_size * 2
        for tile in tiles:
            tile_name = _tile_name(name, tile.index)
            entry = LayoutEntry(
                tensor_name=tile_name,
                shape=[1, channels, tile_size, tile_size],
                address=base + tile.index * slot_bytes,
                size_bytes=slot_bytes,
                bank=bank,
                storage_size_bytes=slot_bytes,
            )
            layout.append(entry)
            entry_by_tile[(name, tile.index)] = entry

    add_tensor_layout(program.input_tensor.name, input_address, program.input_tensor.bank or "bank_0")
    for name, base in bases.items():
        add_tensor_layout(name, base, "bank_3")

    def clone_tensor(tensor: TensorSpec, tile: SpatialTile) -> TensorSpec:
        entry = entry_by_tile[(tensor.name, tile.index)]
        return TensorSpec(
            name=entry.tensor_name,
            shape=list(entry.shape),
            elem_type=tensor.elem_type,
            address=entry.address,
            bank=entry.bank,
        )

    tiled_blocks: list[BlockBase] = []
    tiled_ops: list[LoweredOp] = []
    op_by_name = {op.block_name: op for op in program.lowered_ops}
    for tile in tiles:
        for original in program.blocks:
            block = deepcopy(original)
            block.name = f"{original.name}/spatial_tile_{tile.index:02d}"
            block.inputs = [clone_tensor(tensor, tile) for tensor in original.inputs]
            block.outputs = [clone_tensor(tensor, tile) for tensor in original.outputs]
            block.notes = list(block.notes) + [
                f"spatial_tile={tile.index}",
                f"tile_core={tile.core_y},{tile.core_x},{tile.core_h},{tile.core_w}",
            ]
            tiled_blocks.append(block)
            original_op = op_by_name.get(original.name)
            if original_op is not None:
                op = deepcopy(original_op)
                op.block_name = block.name
                op.engine_plan = list(op.engine_plan)
                op.notes = list(op.notes) + [
                    f"spatial_tile={tile.index}",
                    f"tile_core={tile.core_y},{tile.core_x},{tile.core_h},{tile.core_w}",
                ]
                tiled_ops.append(op)

    tiled_outputs: list[TensorSpec] = []
    original_output_by_name = {tensor.name: tensor for tensor in program.output_tensors}
    for tile in tiles:
        for original in program.output_tensors:
            tiled_outputs.append(clone_tensor(original, tile))

    metadata = deepcopy(program.metadata)
    metadata.pop("fused_blocks", None)
    tiling = tile_plan_to_dict(
        tiles,
        tile_size=tile_size,
        halo=halo,
        height=height,
        width=width,
    )
    tiling.update(
        {
            "input_name": program.input_tensor.name,
            "input_address": input_address,
            "input_slot_bytes": input_slot_bytes,
            "output_names": {name: original_output_by_name[name].name for name in output_names},
            "output_addresses": {
                _tile_name(name, tile.index): entry_by_tile[(name, tile.index)].address
                for name in output_names
                for tile in tiles
            },
            "output_slot_bytes": {
                name: int(tensor_shapes[name][1]) * tile_size * tile_size * 2
                for name in output_names
            },
        }
    )
    metadata["spatial_tiling"] = tiling
    metadata["supported_block_kinds"] = ["conv", "concat"]

    return LoweredProgram(
        model_name=program.model_name,
        input_tensor=TensorSpec(
            name=program.input_tensor.name,
            shape=list(program.input_tensor.shape),
            elem_type=program.input_tensor.elem_type,
            address=input_address,
            bank=program.input_tensor.bank,
        ),
        output_tensors=tiled_outputs,
        blocks=tiled_blocks,
        layout=layout,
        lowered_ops=tiled_ops,
        metadata=metadata,
    )