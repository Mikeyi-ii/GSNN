import numpy as np
import pytest

from compiler.gsnn_ir import (
    ConcatBlock,
    ConvBlock,
    LoweredOp,
    LoweredProgram,
    TensorSpec,
)
from compiler.passes import fuse_terminal_channel_concat
from compiler.spatial_tiling import (
    pack_nchw_tiles,
    plan_spatial_tiles,
    tile_spatial_program,
    unpack_tiled_cores,
)


def test_24x78_uses_twelve_overlapping_16x16_patches():
    tiles = plan_spatial_tiles(24, 78, tile_size=16, halo=1)

    assert len(tiles) == 12
    assert {(tile.core_y, tile.core_x) for tile in tiles} == {
        (y, x) for y in (0, 14) for x in (0, 14, 28, 42, 56, 70)
    }
    assert sum(tile.core_h * tile.core_w for tile in tiles) == 24 * 78
    assert all(tile.patch_h == 16 and tile.patch_w == 16 for tile in tiles)
    assert tiles[-1].core_h == 10
    assert tiles[-1].core_w == 8


def test_pack_and_unpack_restore_core_regions_and_zero_pad_halo():
    tiles = plan_spatial_tiles(24, 78, tile_size=16, halo=1)
    source = np.arange(2 * 24 * 78, dtype=np.float32).reshape(1, 2, 24, 78)

    patched = pack_nchw_tiles(source, tiles, tile_size=16)
    restored = unpack_tiled_cores(patched, tiles, height=24, width=78, halo=1)

    assert patched.shape == (12, 2, 16, 16)
    assert np.array_equal(restored, source)
    # Edge patches clamp their origin to the image, so no fake in-image HALO
    # is produced at the global top/left boundary.
    assert (tiles[0].patch_y, tiles[0].patch_x) == (0, 0)
    assert (tiles[0].core_offset_y, tiles[0].core_offset_x) == (0, 0)
    # Interior patches keep a one-pixel halo around their valid 14x14 core.
    assert (tiles[1].patch_y, tiles[1].patch_x) == (0, 13)
    assert (tiles[1].core_offset_y, tiles[1].core_offset_x) == (0, 1)
    # Bottom/right patches clamp to the last full hardware tile.
    assert (tiles[-1].patch_y, tiles[-1].patch_x) == (8, 62)
    assert (tiles[-1].core_offset_y, tiles[-1].core_offset_x) == (6, 8)


def test_small_images_are_zero_padded_to_one_hardware_patch():
    tiles = plan_spatial_tiles(8, 10, tile_size=16, halo=1)
    source = np.ones((1, 2, 8, 10), dtype=np.float32)

    patched = pack_nchw_tiles(source, tiles, tile_size=16)
    restored = unpack_tiled_cores(patched, tiles, height=8, width=10, halo=1)

    assert len(tiles) == 1
    assert patched.shape == (1, 2, 16, 16)
    assert np.count_nonzero(patched[0, :, :8, :10]) == 2 * 8 * 10
    assert np.count_nonzero(patched[0, :, 8:, :]) == 0
    assert np.count_nonzero(patched[0, :, :, 10:]) == 0
    assert np.array_equal(restored, source)

def _dummy_program() -> LoweredProgram:
    input_tensor = TensorSpec(name="input", shape=[1, 16, 24, 78], address=0x00A00000)
    squeeze = TensorSpec(name="squeeze", shape=[1, 16, 24, 78], bank="bank_0")
    expand1 = TensorSpec(name="expand1", shape=[1, 16, 24, 78], bank="bank_3")
    expand3 = TensorSpec(name="expand3", shape=[1, 16, 24, 78], bank="bank_3")
    concat = TensorSpec(name="concat", shape=[1, 32, 24, 78], bank="bank_3")
    blocks = [
        ConvBlock(
            kind="conv",
            name="squeeze",
            inputs=[input_tensor],
            outputs=[squeeze],
            weight_shape=[16, 16, 1, 1],
            kernel_shape=[1, 1],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            activation="relu",
        ),
        ConvBlock(
            kind="conv",
            name="expand1",
            inputs=[squeeze],
            outputs=[expand1],
            weight_shape=[16, 16, 1, 1],
            kernel_shape=[1, 1],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            activation="relu",
        ),
        ConvBlock(
            kind="conv",
            name="expand3",
            inputs=[squeeze],
            outputs=[expand3],
            weight_shape=[16, 16, 3, 3],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            activation="relu",
        ),
        ConcatBlock(
            kind="concat",
            name="concat",
            inputs=[expand1, expand3],
            outputs=[concat],
            axis=1,
        ),
    ]
    templates = ["conv1x1_bn_relu", "conv1x1_bn_relu", "conv3x3_bn_relu", "concat_channels"]
    ops = [
        LoweredOp(
            block_name=block.name,
            block_kind=block.kind,
            template_name=template,
            engine_plan=["input", "filter", "post", "output"] if block.kind == "conv" else ["output"],
        )
        for block, template in zip(blocks, templates)
    ]
    return LoweredProgram(
        model_name="dummy_fire",
        input_tensor=input_tensor,
        output_tensors=[concat],
        blocks=blocks,
        layout=[],
        lowered_ops=ops,
    )


def test_program_is_tiled_and_terminal_concat_can_fuse_each_tile():
    tiled = tile_spatial_program(
        _dummy_program(),
        tile_size=16,
        halo=1,
        arena_base=0x00800000,
        input_base=0x00A00000,
    )

    assert len(tiled.blocks) == 4 * 12
    assert len(tiled.lowered_ops) == 4 * 12
    assert len(tiled.output_tensors) == 12
    assert all(tensor.shape == [1, 32, 16, 16] for tensor in tiled.output_tensors)
    assert tiled.metadata["spatial_tiling"]["tile_count"] == 12

    while fuse_terminal_channel_concat(tiled):
        pass

    concat_blocks = [block for block in tiled.blocks if isinstance(block, ConcatBlock)]
    assert len(concat_blocks) == 12
    assert all("fused=terminal_concat_direct_output" in block.notes for block in concat_blocks)

    layout = {entry.tensor_name: entry for entry in tiled.layout}
    for block in concat_blocks:
        first, second = block.inputs
        output = block.outputs[0]
        assert layout[first.name].address == layout[output.name].address
        assert layout[second.name].address == layout[first.name].address + layout[first.name].size_bytes


def test_3x3_output_cannot_feed_another_convolution_in_first_tiling_pass():
    program = _dummy_program()
    expand3 = program.blocks[2]
    second = ConvBlock(
        kind="conv",
        name="second3x3",
        inputs=[expand3.outputs[0]],
        outputs=[TensorSpec(name="second", shape=[1, 16, 24, 78])],
        weight_shape=[16, 16, 3, 3],
        kernel_shape=[3, 3],
        strides=[1, 1],
        pads=[1, 1, 1, 1],
        dilations=[1, 1],
        activation="relu",
    )
    program.blocks.append(second)
    program.lowered_ops.append(
        LoweredOp(
            block_name="second3x3",
            block_kind="conv",
            template_name="conv3x3_bn_relu",
            engine_plan=["input", "filter", "post", "output"],
        )
    )

    with pytest.raises(ValueError, match="cannot safely feed"):
        tile_spatial_program(program)