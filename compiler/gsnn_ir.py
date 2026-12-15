from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


Shape = list[int | str]


@dataclass
class TensorSpec:
    name: str
    shape: Shape
    elem_type: str = "fp16"
    address: int | None = None
    bank: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BlockBase:
    kind: str
    name: str
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    source_nodes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConvBlock(BlockBase):
    weight_name: str = ""
    weight_shape: Shape = field(default_factory=list)
    bias_name: str | None = None
    bias_shape: Shape | None = None
    materialized_weight_path: str | None = None
    materialized_bias_path: str | None = None
    kernel_shape: list[int] = field(default_factory=list)
    strides: list[int] = field(default_factory=list)
    pads: list[int] = field(default_factory=list)
    dilations: list[int] = field(default_factory=list)
    groups: int = 1
    fused_bn: bool = False
    bn_epsilon: float | None = None
    activation: str | None = None
    fused_pool: str | None = None
    pool_kernel_shape: list[int] = field(default_factory=list)
    pool_strides: list[int] = field(default_factory=list)
    pool_pads: list[int] = field(default_factory=list)


@dataclass
class PoolBlock(BlockBase):
    pool_mode: str = "max"
    kernel_shape: list[int] = field(default_factory=list)
    strides: list[int] = field(default_factory=list)
    pads: list[int] = field(default_factory=list)
    ceil_mode: int = 0
    fused_pad: bool = False
    global_pooling: bool = False


@dataclass
class UpsampleBlock(BlockBase):
    mode: str = "nearest"
    coordinate_transformation_mode: str = ""
    nearest_mode: str = ""
    scales: list[float] = field(default_factory=list)


@dataclass
class ConcatBlock(BlockBase):
    axis: int = 1


@dataclass
class EltwiseBlock(BlockBase):
    operation: str = "sum"


@dataclass
class LayoutEntry:
    tensor_name: str
    shape: Shape
    address: int
    size_bytes: int
    bank: str
    # Physical bytes reserved in the tensor arena.  The GSNN output engine
    # writes channels in 16-channel groups, so C=18 needs 32 channels of
    # storage even though only 18 are logically valid.
    storage_size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoweredOp:
    block_name: str
    block_kind: str
    template_name: str
    engine_plan: list[str]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NetworkIR:
    model_name: str
    input_tensor: TensorSpec
    output_tensors: list[TensorSpec]
    blocks: list[BlockBase]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "input_tensor": self.input_tensor.to_dict(),
            "output_tensors": [tensor.to_dict() for tensor in self.output_tensors],
            "blocks": [block.to_dict() for block in self.blocks],
            "metadata": self.metadata,
        }


@dataclass
class LoweredProgram:
    model_name: str
    input_tensor: TensorSpec
    output_tensors: list[TensorSpec]
    blocks: list[BlockBase]
    layout: list[LayoutEntry]
    lowered_ops: list[LoweredOp]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "input_tensor": self.input_tensor.to_dict(),
            "output_tensors": [tensor.to_dict() for tensor in self.output_tensors],
            "blocks": [block.to_dict() for block in self.blocks],
            "layout": [entry.to_dict() for entry in self.layout],
            "lowered_ops": [op.to_dict() for op in self.lowered_ops],
            "metadata": self.metadata,
        }
