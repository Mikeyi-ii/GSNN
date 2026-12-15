from __future__ import annotations

import os
from math import ceil

from compiler.gsnn_ir import ConvBlock


def _kernel_elems(block: ConvBlock) -> int:
    if len(block.kernel_shape) != 2:
        return 1
    return max(int(block.kernel_shape[0]), 1) * max(int(block.kernel_shape[1]), 1)


def _template_slice_geometry(block: ConvBlock, template_name: str | None) -> tuple[int, int]:
    in_channels = int(block.weight_shape[1]) if len(block.weight_shape) > 1 else 0
    if in_channels <= 0:
        return 1, 0

    if template_name == "conv3x3_bn_relu_pool2x2":
        # The 3-channel entry layer uses the special conv0 path (one channel
        # per slice).  Every later fused conv+pool layer still uses the normal
        # eight-slice striping.
        if in_channels < 8:
            return in_channels, 1
        slice_count = 8
        return slice_count, int(ceil(in_channels / slice_count))

    if template_name in {"conv3x3_bn_relu", "conv1x1_bn_relu", "conv1x1_bias", "conv1x1_bn_relu_upsample"}:
        if (
            template_name == "conv3x3_bn_relu"
            and _use_teacher_weight_layout()
            and in_channels < 8
        ):
            return in_channels, 1
        slice_count = 8
        channels_per_slice = ceil(in_channels / slice_count)
        return slice_count, channels_per_slice

    return 1, in_channels


def _use_teacher_weight_layout() -> bool:
    flag = os.getenv("GSNN_TEACHER_WEIGHT_LAYOUT", "").strip().lower()
    return flag in {"1", "true", "yes", "on", "teacher", "legacy"}


def _teacher_storage_out_channels(block: ConvBlock, template_name: str | None) -> int:
    out_channels = int(block.weight_shape[0]) if len(block.weight_shape) > 0 else 0
    return out_channels


def _teacher_halfwords_per_kernel(block: ConvBlock) -> int:
    if len(block.weight_shape) != 4:
        return 0
    kernel_h = int(block.weight_shape[2])
    kernel_w = int(block.weight_shape[3])
    if kernel_h == 3 and kernel_w == 3:
        return 16
    if kernel_h == 1 and kernel_w == 1:
        return 2
    return kernel_h * kernel_w


def packed_weight_bytes_per_slice(block: ConvBlock, template_name: str | None) -> int:
    if len(block.weight_shape) < 2:
        return 0
    _, channels_per_slice = _template_slice_geometry(block, template_name)
    if _use_teacher_weight_layout():
        out_channels = _teacher_storage_out_channels(block, template_name)
        return out_channels * channels_per_slice * _teacher_halfwords_per_kernel(block) * 2
    out_channels = int(block.weight_shape[0])
    return out_channels * channels_per_slice * _kernel_elems(block) * 2


def _pack_conv_weights_default(
    block: ConvBlock,
    values: list[float],
    *,
    slice_count: int,
    channels_per_slice: int,
) -> list[float]:
    out_channels = int(block.weight_shape[0])
    in_channels = int(block.weight_shape[1])
    kernel_h = int(block.weight_shape[2])
    kernel_w = int(block.weight_shape[3])

    def weight_at(out_channel: int, in_channel: int, ky: int, kx: int) -> float:
        index = (((out_channel * in_channels) + in_channel) * kernel_h + ky) * kernel_w + kx
        return float(values[index])

    packed: list[float] = []
    for slice_index in range(slice_count):
        for out_channel in range(out_channels):
            for local_channel in range(channels_per_slice):
                # Legacy GSNN slice loaders stripe channels across 8 slices:
                # slice0 -> 0,8,16..., slice1 -> 1,9,17..., ...
                in_channel = local_channel * slice_count + slice_index
                if in_channel >= in_channels:
                    packed.extend(0.0 for _ in range(kernel_h * kernel_w))
                    continue
                for ky in range(kernel_h):
                    for kx in range(kernel_w):
                        packed.append(weight_at(out_channel, in_channel, ky, kx))
    return packed


def _pack_conv_weights_teacher(
    block: ConvBlock,
    values: list[float],
    template_name: str | None,
    *,
    slice_count: int,
    channels_per_slice: int,
) -> list[float]:
    out_channels = int(block.weight_shape[0])
    in_channels = int(block.weight_shape[1])
    kernel_h = int(block.weight_shape[2])
    kernel_w = int(block.weight_shape[3])
    storage_out_channels = _teacher_storage_out_channels(block, template_name)
    teacher_halfwords = _teacher_halfwords_per_kernel(block)

    def weight_at(out_channel: int, in_channel: int, ky: int, kx: int) -> float:
        index = (((out_channel * in_channels) + in_channel) * kernel_h + ky) * kernel_w + kx
        return float(values[index])

    packed: list[float] = []
    for slice_index in range(slice_count):
        for out_channel in range(storage_out_channels):
            for local_channel in range(channels_per_slice):
                in_channel = local_channel * slice_count + slice_index
                valid_weight = out_channel < out_channels and in_channel < in_channels

                if kernel_h == 3 and kernel_w == 3:
                    if valid_weight:
                        for ky in range(kernel_h):
                            for kx in range(kernel_w):
                                packed.append(weight_at(out_channel, in_channel, ky, kx))
                    else:
                        packed.extend(0.0 for _ in range(kernel_h * kernel_w))
                    packed.extend(0.0 for _ in range(teacher_halfwords - (kernel_h * kernel_w)))
                    continue

                if kernel_h == 1 and kernel_w == 1:
                    packed.append(weight_at(out_channel, in_channel, 0, 0) if valid_weight else 0.0)
                    continue

                if valid_weight:
                    for ky in range(kernel_h):
                        for kx in range(kernel_w):
                            packed.append(weight_at(out_channel, in_channel, ky, kx))
                else:
                    packed.extend(0.0 for _ in range(kernel_h * kernel_w))
    if kernel_h == 3 and kernel_w == 3:
        packed.extend(0.0 for _ in range(len(packed)))
    if kernel_h == 1 and kernel_w == 1:
        packed.extend(0.0 for _ in range(len(packed)))
    return packed


def pack_conv_biases_teacher(block: ConvBlock, values: list[float], template_name: str | None) -> list[float]:
    """Pack the vendor bias blob used by the legacy input templates.

    Each output-channel bias is replicated once per slice (8x), then the whole
    blob is padded to a 16-halfword (32 B) boundary.  Deep 3x3 layers
    (in_channels >= 256) additionally stripe output channels across slices:
    slice s stores output channels s, s+8, s+16, ...

    The resulting layout was checked byte-for-byte against the reference GNX
    for layers 1/3/5/7/9/11/12/13/14/15/18/21/22.
    """
    out_channels = int(block.weight_shape[0]) if block.weight_shape else len(values)
    base = [float(value) for value in values[:out_channels]]
    if len(base) < out_channels:
        base.extend(0.0 for _ in range(out_channels - len(base)))
    # The reference GNX replicates every bias value once per slice (8x) and only
    # then pads to a 32-byte boundary; layer1 therefore stores
    # [b0 x8, b1 x8, ...] rather than a flat per-channel vector.
    #
    # Deep 3x3 layers (in_channels >= 256) additionally stripe the *output*
    # channels across the eight slices: slice s stores out-channels s, s+8, ...
    # Verified byte-exact for layers 11/12/14/21; shallower layers and the 1x1
    # templates keep the flat order.
    packed: list[float] = []
    in_channels = int(block.weight_shape[1]) if len(block.weight_shape) > 1 else 0
    striped = (
        template_name is not None
        and template_name.startswith("conv3x3")
        and in_channels >= 256
        and out_channels % 8 == 0
    )
    if striped:
        for slice_index in range(8):
            for local in range(out_channels // 8):
                value = base[local * 8 + slice_index]
                packed.extend(value for _ in range(8))
    else:
        for value in base:
            packed.extend(value for _ in range(8))
    packed.extend(0.0 for _ in range((-len(packed)) % 16))
    return packed


def pack_conv_weights(block: ConvBlock, values: list[float], template_name: str | None) -> list[float]:
    if len(block.weight_shape) != 4:
        return values

    out_channels = int(block.weight_shape[0])
    in_channels = int(block.weight_shape[1])
    kernel_h = int(block.weight_shape[2])
    kernel_w = int(block.weight_shape[3])
    expected = out_channels * in_channels * kernel_h * kernel_w
    if len(values) != expected:
        raise ValueError(
            f"Packed-weight source size mismatch for {block.name}: expected {expected} values, got {len(values)}"
        )

    # The source tensor is in ONNX's contiguous [out][in][ky][kx] order.  The
    # on-device blob is striped by input channel so slice s owns in-channels
    # s, s+8, s+16, ...; the eight slices then accumulate through global mode.
    # Verified byte-exact against the vendor GNX for layers 13/15/18/22.
    if kernel_h == 1 and kernel_w == 1:
        slice_count = min(8, in_channels)
        channels_per_slice = max((in_channels + slice_count - 1) // slice_count, 1)
        packed: list[float] = []
        for slice_index in range(slice_count):
            for o in range(out_channels):
                for local in range(channels_per_slice):
                    c = local * slice_count + slice_index
                    packed.append(float(values[o * in_channels + c]) if c < in_channels else 0.0)
        # The vendor 1x1 blob also carries an equal-sized zero shadow region.
        # The filter template's final ``wt9`` read can advance past the real
        # weights; without this guard the bias blob is interpreted as weights.
        # Teacher layer13 (256x1024) and layer18 (128x256) both show the same
        # data-size zero region before bias starts.
        packed.extend(0.0 for _ in range(len(packed)))
        return packed

    if kernel_h == 3 and kernel_w == 3:
        # Vendor 3x3 layout, derived from the reference GNX:
        #   * 32 B per kernel (16 half-words = 9 taps + 7 zeros), because the
        #     template advances its weight cursor with `addi ,,32`;
        #   * sliced by INPUT channel (slice s owns in-channels s, s+8, ...),
        #     because global filter mode sums the eight slices.
        # conv0 (3 input channels) only occupies three slices; padding the blob
        # out to eight slices shifts every later kernel and the bias block.
        slice_count = min(8, in_channels)
        channels_per_slice = max((in_channels + slice_count - 1) // slice_count, 1)
        rows = kernel_h * kernel_w

        def weight_at(o: int, c: int, ky: int, kx: int) -> float:
            index = (((o * in_channels) + c) * kernel_h + ky) * kernel_w + kx
            return float(values[index])

        packed: list[float] = []
        for slice_index in range(slice_count):
            for o in range(out_channels):
                for local in range(channels_per_slice):
                    c = local * slice_count + slice_index
                    if c < in_channels:
                        for ky in range(kernel_h):
                            for kx in range(kernel_w):
                                packed.append(weight_at(o, c, ky, kx))
                    else:
                        packed.extend(0.0 for _ in range(rows))
                    packed.extend(0.0 for _ in range(16 - rows))
        # Teacher rule for 3x3 layers: the blob is followed by an equal-sized
        # zero region, and only then does the bias start (verified on
        # layers 3/5/7/9/11: bias offset == 2x weight-data size, and the whole
        # second half is zero).  Without it, any weight cursor overrun reads the
        # bias blob instead of zeros and turns into garbage contributions.
        packed.extend(0.0 for _ in range(len(packed)))
        return packed

    return list(values)