from __future__ import annotations

import struct

from compiler.weight_folding import fold_conv_bn_python


def _half_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def test_conv_bn_fold_computes_inv_std_before_multiplying_gamma() -> None:
    # Regression case from the Caffe YOLO layer5 fold.  The algebraically
    # equivalent ``gamma / sqrt(var + eps)`` produces 0xA751 here, while the
    # vendor reference produces 0xA752 by rounding 1/sqrt first and then
    # multiplying by gamma.
    folded_weight, _ = fold_conv_bn_python(
        weight=[-0.1503659337759018],
        out_channels=1,
        kernel_volume=1,
        gamma=[0.9567793011665344],
        beta=[-0.08573094010353088],
        mean=[-8.553068161010742],
        var=[25.32647705078125],
        epsilon=1e-5,
        bias=[0.0],
    )

    assert _half_bits(folded_weight[0]) == 0xA752