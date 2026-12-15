from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any


def _numel(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _cast_scalar(value: Any, elem_type: str) -> Any:
    if elem_type in {"f32", "f16"}:
        return float(value)
    if elem_type in {"i64", "i32"}:
        return int(value)
    if elem_type == "i1":
        return bool(value)
    return value


def _nest(values: list[Any], shape: list[int]) -> Any:
    if not shape:
        return values[0]
    if len(shape) == 1:
        return list(values)
    stride = _numel(shape[1:])
    nested = []
    for index in range(int(shape[0])):
        start = index * stride
        nested.append(_nest(values[start : start + stride], shape[1:]))
    return nested


def _flatten_nested(value: Any, elem_type: str) -> list[Any]:
    if isinstance(value, list):
        flat: list[Any] = []
        for item in value:
            flat.extend(_flatten_nested(item, elem_type))
        return flat
    return [_cast_scalar(value, elem_type)]


@dataclass
class TensorData:
    values: list[Any]
    shape: list[int]
    elem_type: str

    @property
    def size(self) -> int:
        return len(self.values)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def reshape(self, *target_shape: int | list[int]) -> "TensorData":
        if len(target_shape) == 1 and isinstance(target_shape[0], list):
            requested = list(target_shape[0])
        else:
            requested = [int(dim) for dim in target_shape]

        if not requested:
            requested = []

        unknown_index = None
        known_product = 1
        for index, dim in enumerate(requested):
            if int(dim) == -1:
                if unknown_index is not None:
                    raise ValueError("Only one inferred reshape dimension is supported")
                unknown_index = index
            else:
                known_product *= int(dim)

        if unknown_index is not None:
            if known_product == 0 or self.size % known_product != 0:
                raise ValueError(f"Cannot reshape tensor of size {self.size} into {requested}")
            requested[unknown_index] = self.size // known_product

        if requested and _numel([int(dim) for dim in requested]) != self.size:
            raise ValueError(f"Cannot reshape tensor of size {self.size} into {requested}")
        if not requested and self.size != 1:
            raise ValueError(f"Cannot reshape tensor of size {self.size} into scalar")

        return TensorData(list(self.values), [int(dim) for dim in requested], self.elem_type)

    def astype(self, target: Any) -> "TensorData":
        target_name = str(target).lower()
        if "float32" in target_name or target_name.endswith("f4"):
            elem_type = "f32"
        elif "float16" in target_name or target_name.endswith("f2"):
            elem_type = "f16"
        elif "int64" in target_name or target_name.endswith("i8"):
            elem_type = "i64"
        elif "int32" in target_name or target_name.endswith("i4"):
            elem_type = "i32"
        elif "bool" in target_name:
            elem_type = "i1"
        else:
            elem_type = self.elem_type
        return TensorData([_cast_scalar(value, elem_type) for value in self.values], list(self.shape), elem_type)

    def tolist(self) -> Any:
        return _nest(self.values, self.shape)

    def item(self) -> Any:
        if self.size != 1:
            raise ValueError("Tensor does not contain exactly one item")
        return self.values[0]

    @classmethod
    def from_scalar(cls, value: Any, elem_type: str) -> "TensorData":
        return cls([_cast_scalar(value, elem_type)], [], elem_type)

    @classmethod
    def from_nested(cls, value: Any, shape: list[int], elem_type: str) -> "TensorData":
        return cls(_flatten_nested(value, elem_type), list(shape), elem_type)

    @classmethod
    def full(cls, shape: list[int], value: Any, elem_type: str) -> "TensorData":
        count = _numel(shape)
        return cls([_cast_scalar(value, elem_type)] * count, list(shape), elem_type)

    @classmethod
    def from_bytes(cls, raw: bytes, elem_type: str, shape: list[int]) -> "TensorData":
        if elem_type == "f32":
            values = [item[0] for item in struct.iter_unpack("<f", raw)]
        elif elem_type == "f16":
            values = [item[0] for item in struct.iter_unpack("<e", raw)]
        elif elem_type == "i64":
            values = [item[0] for item in struct.iter_unpack("<q", raw)]
        elif elem_type == "i32":
            values = [item[0] for item in struct.iter_unpack("<i", raw)]
        elif elem_type == "i1":
            values = [bool(byte) for byte in raw]
        else:
            raise ValueError(f"Unsupported element type {elem_type!r}")

        inferred_shape = list(shape)
        if not inferred_shape:
            inferred_shape = [] if len(values) == 1 else [len(values)]
        tensor = cls([_cast_scalar(value, elem_type) for value in values], inferred_shape, elem_type)
        if shape:
            return tensor.reshape(shape)
        return tensor
