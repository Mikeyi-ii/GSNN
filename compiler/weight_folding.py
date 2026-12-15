from __future__ import annotations

import math
import struct
from typing import Any


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def fold_conv_bn(
    weight: Any,
    gamma: Any,
    beta: Any,
    mean: Any,
    var: Any,
    epsilon: float = 1e-5,
    bias: Any | None = None,
) -> tuple[Any, Any]:
    """Fold BatchNorm into Conv weights.

    The function intentionally accepts Any to keep the module import-light.
    It expects numpy arrays at runtime.
    """

    import numpy as np  # type: ignore

    if bias is None:
        bias = np.zeros(weight.shape[0], dtype=weight.dtype)

    epsilon_value = np.asarray(epsilon, dtype=weight.dtype)
    inv_std = 1.0 / np.sqrt(var + epsilon_value)
    scale = gamma * inv_std
    reshape_dims = (weight.shape[0],) + (1,) * (weight.ndim - 1)
    folded_weight = weight * scale.reshape(reshape_dims)
    folded_bias = beta + (bias - mean) * scale
    return folded_weight, folded_bias


def fold_conv_bn_python(
    weight: list[float],
    out_channels: int,
    kernel_volume: int,
    gamma: list[float],
    beta: list[float],
    mean: list[float],
    var: list[float],
    epsilon: float = 1e-5,
    bias: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    if bias is None:
        bias = [0.0] * out_channels

    if not all(len(values) == out_channels for values in [gamma, beta, mean, var, bias]):
        raise ValueError("BatchNorm fold inputs must all match out_channels")

    epsilon32 = _float32(epsilon)
    scale: list[float] = []
    for index in range(out_channels):
        gamma32 = _float32(gamma[index])
        var32 = _float32(var[index])
        denom32 = _float32(math.sqrt(_float32(var32 + epsilon32)))
        inv_std32 = _float32(1.0 / denom32)
        scale.append(_float32(gamma32 * inv_std32))

    folded_weight = [0.0] * len(weight)
    for out_channel in range(out_channels):
        factor = scale[out_channel]
        base = out_channel * kernel_volume
        for offset in range(kernel_volume):
            weight32 = _float32(weight[base + offset])
            folded_weight[base + offset] = _float32(weight32 * factor)

    folded_bias: list[float] = []
    for index in range(out_channels):
        beta32 = _float32(beta[index])
        bias32 = _float32(bias[index])
        mean32 = _float32(mean[index])
        delta32 = _float32(bias32 - mean32)
        scaled32 = _float32(delta32 * scale[index])
        folded_bias.append(_float32(beta32 + scaled32))
    return folded_weight, folded_bias
