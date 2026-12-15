from __future__ import annotations

from compiler.gsnn_ir import LayoutEntry, NetworkIR


BANK_NAMES = [
    "bank_0",
    "bank_1",
    "bank_2",
    "bank_3",
    "bank_4",
    "bank_5",
    "bank_6",
    "bank_7",
    "bank_8",
    "bank_9",
    "bank_a",
    "bank_b",
    "bank_c",
    "bank_d",
    "bank_e",
    "bank_f",
]

BANK_SIZE = 0x4000
ELEM_SIZE_BYTES = 2


def _shape_size_bytes(shape: list[int | str]) -> int:
    size = 1
    for dim in shape:
        if not isinstance(dim, int):
            raise ValueError(f"Dynamic dimension {dim!r} is not supported in the first layout pass")
        size *= dim
    return size * ELEM_SIZE_BYTES


def _storage_size_bytes(shape: list[int | str]) -> int:
    """Return the physical arena size for a tensor.

    The GSNN filter/output paths operate on 16 output channels per group.
    Reserving storage in the same granularity prevents the output engine's
    padding lanes from overwriting the next tensor in a multi-layer graph.
    """
    logical = _shape_size_bytes(shape)
    if len(shape) == 4:
        batch, channels, height, width = shape
        if all(isinstance(dim, int) for dim in (batch, channels, height, width)):
            padded_channels = ((int(channels) + 15) // 16) * 16
            return int(batch) * padded_channels * int(height) * int(width) * ELEM_SIZE_BYTES
    return ((logical + 15) // 16) * 16


def assign_layout(network: NetworkIR) -> list[LayoutEntry]:
    entries: list[LayoutEntry] = []
    next_address = 0
    bank_index = 0

    seen: set[str] = {network.input_tensor.name}
    for block in network.blocks:
        for tensor in block.outputs:
            if tensor.name in seen:
                continue
            size_bytes = _shape_size_bytes(tensor.shape)
            storage_size_bytes = _storage_size_bytes(tensor.shape)
            address = next_address
            bank = BANK_NAMES[bank_index % len(BANK_NAMES)]
            tensor.address = address
            tensor.bank = bank
            entries.append(
                LayoutEntry(
                    tensor_name=tensor.name,
                    shape=tensor.shape,
                    address=address,
                    size_bytes=size_bytes,
                    bank=bank,
                    storage_size_bytes=storage_size_bytes,
                )
            )
            next_address += storage_size_bytes
            bank_index += 1
            seen.add(tensor.name)

    return entries

def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def relocate_tensor_arena(
    program,
    *,
    arena_base: int,
    input_address: int,
    weight_limit: int = 0,
    alignment: int = 32,
) -> None:
    """Assign deterministic non-overlapping addresses for a bring-up model.

    Weight/bias blobs live in the low memory region produced by the existing
    data emitter.  This helper relocates every intermediate tensor into a
    separate arena and places the model input after the arena tensors.
    """
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    if arena_base < weight_limit or input_address < weight_limit:
        raise ValueError("tensor arena must not overlap the weight region")
    if arena_base % alignment or input_address % alignment:
        raise ValueError("arena base and input address must be aligned")

    cursor = _align_up(arena_base, alignment)
    name_to_address: dict[str, int] = {}
    occupied: list[tuple[int, int, str]] = []

    for entry in program.layout:
        cursor = _align_up(cursor, alignment)
        entry.address = cursor
        name_to_address[entry.tensor_name] = cursor
        storage_bytes = int(entry.storage_size_bytes or entry.size_bytes)
        occupied.append((cursor, cursor + storage_bytes, entry.tensor_name))
        cursor += storage_bytes

    def update_tensor(tensor) -> None:
        if tensor.name in name_to_address:
            tensor.address = name_to_address[tensor.name]

    program.input_tensor.address = input_address
    update_tensor(program.input_tensor)
    for tensor in program.output_tensors:
        update_tensor(tensor)
    for block in program.blocks:
        for tensor in block.inputs:
            update_tensor(tensor)
        for tensor in block.outputs:
            update_tensor(tensor)

    input_bytes = _shape_size_bytes(program.input_tensor.shape)
    occupied.append((input_address, input_address + input_bytes, program.input_tensor.name))
    occupied.sort()
    for previous, current in zip(occupied, occupied[1:]):
        if previous[1] > current[0]:
            raise ValueError(f"tensor address overlap: {previous} vs {current}")
