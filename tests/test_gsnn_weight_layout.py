from compiler.gsnn_ir import ConvBlock, TensorSpec
from compiler.weight_packing import pack_conv_biases_teacher, pack_conv_weights


def _block(weight_shape: list[int]) -> ConvBlock:
    return ConvBlock(
        kind="conv",
        name="conv",
        inputs=[TensorSpec(name="input", shape=[1, weight_shape[1], 8, 8])],
        outputs=[TensorSpec(name="output", shape=[1, weight_shape[0], 8, 8])],
        weight_shape=weight_shape,
        kernel_shape=weight_shape[2:],
    )


def test_1x1_weights_are_striped_across_eight_input_slices():
    values = [float(i) for i in range(2 * 3)]
    block = _block([2, 3, 1, 1])

    packed = pack_conv_weights(block, values, "conv1x1_bias")

    # slice 0 owns ic 0, slice 1 owns ic 1, slice 2 owns ic 2.
    assert packed == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_3x3_weights_are_32_byte_kernels_striped_by_input_channel():
    values = [float(i) for i in range(2 * 3 * 3 * 3)]
    block = _block([2, 3, 3, 3])

    packed = pack_conv_weights(block, values, "conv3x3_bn_relu")

    # Three slices x two output channels x one local input channel x 16 words.
    # Each kernel is exactly nine taps followed by seven zero half-words.
    assert len(packed) == 192
    assert packed[0:9] == values[0:9]
    assert packed[9:16] == [0.0] * 7
    assert packed[16:25] == values[27:36]
    assert packed[25:32] == [0.0] * 7
    assert packed[32:41] == values[9:18]
    assert packed[48:57] == values[36:45]
    assert packed[64:73] == values[18:27]
    assert packed[80:89] == values[45:54]

    # The vendor places an equal-sized zero safety region before the bias blob.
    assert packed[96:] == [0.0] * 96


def test_bias_values_are_replicated_once_per_slice_and_padded():
    values = [10.0, 20.0, 30.0]
    block = _block([3, 64, 1, 1])

    packed = pack_conv_biases_teacher(block, values, "conv1x1_bn_relu")

    assert packed[:24] == [value for value in values for _ in range(8)]
    assert packed[24:] == [0.0] * 8


def test_deep_3x3_biases_are_striped_across_output_slices():
    values = [float(i) for i in range(16)]
    block = _block([16, 256, 3, 3])

    packed = pack_conv_biases_teacher(block, values, "conv3x3_bn_relu")

    assert len(packed) == 128
    # Slice 0 owns output channels 0, 8, 16, ...; each value is repeated 8x.
    assert packed[0:8] == [0.0] * 8
    assert packed[8:16] == [8.0] * 8
    assert packed[16:24] == [1.0] * 8
