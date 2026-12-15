from __future__ import annotations

from compiler.gsnn_ir import ConcatBlock, LoweredProgram


_FUSED_NOTE = "fused=terminal_concat_direct_output"


def fuse_terminal_channel_concat(program: LoweredProgram) -> bool:
    """Make terminal channel-concat producers write directly to output ranges.

    The generic concat copy path is intentionally conservative and currently
    cannot preserve all physical channel orders.  A terminal channel concat is
    safely removable, however: each branch can write its NCHW result directly
    into the corresponding contiguous byte range of the concatenated output.

    The pass is deliberately limited to equal-spatial, 16-channel-aligned
    branches whose values are consumed only by the concat.  These conditions
    keep the rewrite independent of model names and avoid changing graphs with
    later consumers or physical padding inside a branch.
    """

    output_names = {tensor.name for tensor in program.output_tensors}
    layout_by_name = {entry.tensor_name: entry for entry in program.layout}
    blocks_by_output = {
        tensor.name: block
        for block in program.blocks
        for tensor in block.outputs
    }
    consumers: dict[str, int] = {}
    for block in program.blocks:
        for tensor in block.inputs:
            consumers[tensor.name] = consumers.get(tensor.name, 0) + 1

    for concat in program.blocks:
        if not isinstance(concat, ConcatBlock) or concat.axis != 1:
            continue
        if len(concat.outputs) != 1 or concat.outputs[0].name not in output_names:
            continue
        if any(_FUSED_NOTE in note for note in concat.notes):
            continue

        out_shape = concat.outputs[0].shape
        if len(out_shape) != 4 or not all(isinstance(dim, int) for dim in out_shape):
            continue
        out_channels = int(out_shape[1])
        out_entry = layout_by_name.get(concat.outputs[0].name)
        if out_entry is None:
            continue

        branch_shapes = []
        valid = True
        for tensor in concat.inputs:
            shape = tensor.shape
            if len(shape) != 4 or not all(isinstance(dim, int) for dim in shape):
                valid = False
                break
            channels = int(shape[1])
            if channels % 16 != 0:
                valid = False
                break
            if shape[0] != out_shape[0] or shape[2] != out_shape[2] or shape[3] != out_shape[3]:
                valid = False
                break
            if consumers.get(tensor.name, 0) != 1:
                valid = False
                break
            producer = blocks_by_output.get(tensor.name)
            entry = layout_by_name.get(tensor.name)
            if producer is None or entry is None:
                valid = False
                break
            if int(entry.storage_size_bytes or entry.size_bytes) != int(entry.size_bytes):
                valid = False
                break
            branch_shapes.append((tensor.name, channels, entry))
        if not valid or sum(channels for _name, channels, _entry in branch_shapes) != out_channels:
            continue

        cursor = int(out_entry.address)
        planned: list[tuple[str, int, object]] = []
        for name, _channels, entry in branch_shapes:
            planned.append((name, cursor, entry))
            cursor += int(entry.size_bytes)
        if cursor > int(out_entry.address) + int(out_entry.storage_size_bytes or out_entry.size_bytes):
            continue

        addresses: dict[str, int] = {}
        for name, address, entry in planned:
            entry.address = address
            entry.bank = out_entry.bank
            addresses[name] = address
        for block in program.blocks:
            for tensor in block.inputs:
                if tensor.name in addresses:
                    tensor.address = addresses[tensor.name]
                    tensor.bank = out_entry.bank
            for tensor in block.outputs:
                if tensor.name in addresses:
                    tensor.address = addresses[tensor.name]
                    tensor.bank = out_entry.bank
        concat.notes.append(_FUSED_NOTE)
        program.metadata.setdefault("fused_blocks", []).append(
            {
                "block": concat.name,
                "kind": "terminal_channel_concat",
                "branches": [name for name, _channels, _entry in branch_shapes],
                "output": concat.outputs[0].name,
            }
        )
        return True
    return False
