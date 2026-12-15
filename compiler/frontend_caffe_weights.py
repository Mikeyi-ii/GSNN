from __future__ import annotations

import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from compiler.gsnn_ir import ConvBlock, NetworkIR
from compiler.weight_folding import fold_conv_bn_python


def _default_batch_norm_eps() -> float:
    value = os.getenv("GSNN_CAFFE_BN_EPSILON", "").strip()
    if value:
        return float(value)
    return 1e-5


@dataclass
class CaffeBlob:
    shape: list[int]
    data: list[float]


@dataclass
class CaffeLayer:
    name: str
    layer_type: str
    bottoms: list[str]
    tops: list[str]
    blobs: list[CaffeBlob]


def _shape_numel(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def _write_f32le(path: Path, values: list[float]) -> None:
    with path.open("wb") as handle:
        for value in values:
            handle.write(struct.pack("<f", float(value)))


def _artifact_stem(name: str) -> str:
    chars = []
    for char in name:
        chars.append(char if char.isalnum() or char in {"_", "-", "."} else "_")
    return "".join(chars)


def _protobuf_modules() -> tuple[Any, Any, Any]:
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ModuleNotFoundError:
        pydeps = Path(__file__).resolve().parents[1] / "build" / "pydeps"
        if pydeps.exists():
            sys.path.insert(0, str(pydeps))
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    return descriptor_pb2, descriptor_pool, message_factory


def _message_class(message_factory_module: Any, descriptor: Any) -> Any:
    if hasattr(message_factory_module, "GetMessageClass"):
        return message_factory_module.GetMessageClass(descriptor)
    factory = message_factory_module.MessageFactory()
    return factory.GetPrototype(descriptor)


def _build_caffe_net_message() -> Any:
    descriptor_pb2, descriptor_pool, message_factory = _protobuf_modules()

    file_desc = descriptor_pb2.FileDescriptorProto()
    file_desc.name = "caffe_dynamic.proto"
    file_desc.package = "caffe"
    file_desc.syntax = "proto2"

    blob_shape = file_desc.message_type.add()
    blob_shape.name = "BlobShape"
    field = blob_shape.field.add()
    field.name = "dim"
    field.number = 1
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_INT64
    field.options.packed = True

    blob_proto = file_desc.message_type.add()
    blob_proto.name = "BlobProto"
    for name, number, field_type, label, type_name, packed in [
        ("num", 1, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None, False),
        ("channels", 2, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None, False),
        ("height", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None, False),
        ("width", 4, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None, False),
        ("data", 5, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None, True),
        ("diff", 6, descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None, True),
        ("shape", 7, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, ".caffe.BlobShape", False),
        ("double_data", 8, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None, True),
        ("double_diff", 9, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None, True),
    ]:
        field = blob_proto.field.add()
        field.name = name
        field.number = number
        field.label = label
        field.type = field_type
        if type_name:
            field.type_name = type_name
        if packed:
            field.options.packed = True

    layer_param = file_desc.message_type.add()
    layer_param.name = "LayerParameter"
    for name, number, field_type, label, type_name in [
        ("name", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None),
        ("type", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None),
        ("bottom", 3, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None),
        ("top", 4, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, None),
        # Darknet-to-Caffe exports in this repo serialize trained blobs on field 7.
        ("blobs", 7, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, ".caffe.BlobProto"),
    ]:
        field = layer_param.field.add()
        field.name = name
        field.number = number
        field.label = label
        field.type = field_type
        if type_name:
            field.type_name = type_name

    net_param = file_desc.message_type.add()
    net_param.name = "NetParameter"
    for name, number, field_type, label, type_name in [
        ("name", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL, None),
        ("layers", 2, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, ".caffe.LayerParameter"),
        ("layer", 100, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED, ".caffe.LayerParameter"),
    ]:
        field = net_param.field.add()
        field.name = name
        field.number = number
        field.label = label
        field.type = field_type
        if type_name:
            field.type_name = type_name

    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_desc)
    return _message_class(message_factory, pool.FindMessageTypeByName("caffe.NetParameter"))


def load_caffe_layers(caffemodel_path: str) -> dict[str, CaffeLayer]:
    net_message = _build_caffe_net_message()()
    net_message.ParseFromString(Path(caffemodel_path).read_bytes())
    layer_messages = list(net_message.layer) if len(net_message.layer) else list(net_message.layers)

    layers: dict[str, CaffeLayer] = {}
    for layer in layer_messages:
        blobs: list[CaffeBlob] = []
        for blob in layer.blobs:
            if len(blob.shape.dim):
                shape = [int(dim) for dim in blob.shape.dim]
            else:
                shape = [int(dim) for dim in [blob.num, blob.channels, blob.height, blob.width] if int(dim) > 0]
                if not shape and (len(blob.data) or len(blob.double_data)):
                    shape = [len(blob.data) or len(blob.double_data)]
            data = [float(value) for value in (blob.data or blob.double_data)]
            blobs.append(CaffeBlob(shape=shape, data=data))
        layers[layer.name] = CaffeLayer(
            name=layer.name,
            layer_type=layer.type,
            bottoms=list(layer.bottom),
            tops=list(layer.top),
            blobs=blobs,
        )
    return layers


def _require_blob_count(layer: CaffeLayer, expected_min: int) -> None:
    if len(layer.blobs) < expected_min:
        raise ValueError(
            f"Layer {layer.name!r} ({layer.layer_type}) has {len(layer.blobs)} blobs, expected at least {expected_min}"
        )


def _find_source_layer(layers: dict[str, CaffeLayer], source_nodes: list[str], expected_type: str) -> CaffeLayer | None:
    for name in source_nodes:
        layer = layers.get(name)
        if layer and layer.layer_type == expected_type:
            return layer
    return None


def _find_named_sibling_layer(
    layers: dict[str, CaffeLayer],
    block_name: str,
    expected_type: str,
) -> CaffeLayer | None:
    if not block_name.endswith("-conv"):
        return None
    stem = block_name[: -len("-conv")]
    suffix = "-bn" if expected_type == "BatchNorm" else "-scale" if expected_type == "Scale" else None
    if suffix is None:
        return None
    layer = layers.get(f"{stem}{suffix}")
    if layer and layer.layer_type == expected_type:
        return layer
    return None


def materialize_caffe_parameters(
    network: NetworkIR,
    caffemodel_path: str,
    artifacts_dir: str,
) -> NetworkIR:
    layers = load_caffe_layers(caffemodel_path)
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for block in network.blocks:
        if not isinstance(block, ConvBlock):
            continue

        conv_layer = layers.get(block.name)
        if conv_layer is None:
            raise ValueError(f"Missing Caffe layer for conv block {block.name!r}")
        _require_blob_count(conv_layer, 1)

        conv_weight = conv_layer.blobs[0].data
        expected_weight_count = _shape_numel([int(dim) for dim in block.weight_shape])
        if len(conv_weight) != expected_weight_count:
            raise ValueError(
                f"Weight size mismatch for {block.name!r}: expected {expected_weight_count}, got {len(conv_weight)}"
            )

        out_channels = int(block.weight_shape[0])
        kernel_volume = expected_weight_count // max(out_channels, 1)
        weight_values = list(conv_weight)

        if len(conv_layer.blobs) >= 2:
            bias_values: list[float] | None = list(conv_layer.blobs[1].data)
        elif block.bias_shape:
            bias_values = [0.0] * int(block.bias_shape[0])
        else:
            bias_values = None

        bn_layer = _find_source_layer(layers, block.source_nodes, "BatchNorm")
        scale_layer = _find_source_layer(layers, block.source_nodes, "Scale")
        bn_inferred = False
        if bn_layer is None:
            bn_layer = _find_named_sibling_layer(layers, block.name, "BatchNorm")
            bn_inferred = bn_layer is not None
        if scale_layer is None:
            scale_layer = _find_named_sibling_layer(layers, block.name, "Scale")
            bn_inferred = bn_inferred or scale_layer is not None

        if bn_layer is not None and scale_layer is not None:
            _require_blob_count(bn_layer, 3)
            _require_blob_count(scale_layer, 1)

            scale_factor = float(bn_layer.blobs[2].data[0]) if bn_layer.blobs[2].data else 1.0
            if math.isclose(scale_factor, 0.0):
                scale_factor = 1.0

            mean = [float(value) / scale_factor for value in bn_layer.blobs[0].data]
            var = [float(value) / scale_factor for value in bn_layer.blobs[1].data]
            gamma = [float(value) for value in scale_layer.blobs[0].data]
            beta = [float(value) for value in scale_layer.blobs[1].data] if len(scale_layer.blobs) >= 2 else [0.0] * out_channels
            epsilon = float(block.bn_epsilon) if block.bn_epsilon is not None else _default_batch_norm_eps()
            if math.isclose(epsilon, 0.0, abs_tol=1e-12):
                epsilon = _default_batch_norm_eps()

            weight_values, bias_values = fold_conv_bn_python(
                weight=weight_values,
                out_channels=out_channels,
                kernel_volume=kernel_volume,
                gamma=gamma,
                beta=beta,
                mean=mean,
                var=var,
                epsilon=epsilon,
                bias=bias_values,
            )
            block.bn_epsilon = epsilon
            block.notes.append("materialized=caffe_folded_conv_bn_scale")
            if bn_inferred:
                block.notes.append("caffe_bn_source=inferred_from_conv_name")
        else:
            block.notes.append("materialized=caffe_conv")

        artifact_stem = _artifact_stem(block.name)
        weight_path = out_dir / f"{artifact_stem}.weight.f32bin"
        _write_f32le(weight_path, weight_values)
        block.materialized_weight_path = str(weight_path)

        if bias_values is not None:
            if len(bias_values) != out_channels:
                raise ValueError(
                    f"Bias size mismatch for {block.name!r}: expected {out_channels}, got {len(bias_values)}"
                )
            bias_path = out_dir / f"{artifact_stem}.bias.f32bin"
            _write_f32le(bias_path, bias_values)
            block.materialized_bias_path = str(bias_path)

    network.metadata["artifacts_dir"] = str(out_dir)
    network.metadata["caffemodel_path"] = str(Path(caffemodel_path).resolve())
    network.metadata["materialization"] = "caffemodel"
    return network


def materialize_manifest_caffe_parameters(
    network: NetworkIR,
    caffemodel_path: str,
    artifacts_dir: str,
) -> NetworkIR:
    return materialize_caffe_parameters(network, caffemodel_path, artifacts_dir)
