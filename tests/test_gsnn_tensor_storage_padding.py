from compiler.gsnn_ir import ConvBlock, NetworkIR, TensorSpec
from compiler.tensor_layout import assign_layout


def _conv(name: str, output_shape: list[int]) -> ConvBlock:
    return ConvBlock(
        kind="conv",
        name=name,
        inputs=[TensorSpec(name="input", shape=[1, 512, 8, 8])],
        outputs=[TensorSpec(name=name, shape=output_shape)],
    )


def test_output_storage_is_padded_to_16_channel_groups():
    network = NetworkIR(
        model_name="padding",
        input_tensor=TensorSpec(name="input", shape=[1, 512, 8, 8]),
        output_tensors=[],
        blocks=[
            _conv("head_a", [1, 18, 8, 8]),
            _conv("head_b", [1, 18, 8, 8]),
        ],
    )

    layout = {entry.tensor_name: entry for entry in assign_layout(network)}

    first = layout["head_a"]
    second = layout["head_b"]

    # 18 logical channels -> 32 physical channels; 8x8 fp16.
    assert first.size_bytes == 18 * 8 * 8 * 2
    assert first.storage_size_bytes == 32 * 8 * 8 * 2
    assert second.address == first.storage_size_bytes
    assert second.storage_size_bytes == 32 * 8 * 8 * 2


def test_storage_padding_leaves_multiple_of_16_unchanged():
    network = NetworkIR(
        model_name="padding_exact",
        input_tensor=TensorSpec(name="input", shape=[1, 512, 8, 8]),
        output_tensors=[],
        blocks=[_conv("head16", [1, 16, 8, 8])],
    )

    entry = assign_layout(network)[0]

    assert entry.size_bytes == 16 * 8 * 8 * 2
    assert entry.storage_size_bytes == entry.size_bytes
