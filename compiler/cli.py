from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from compiler.emit_gsnn_data import emit_data_includes
from compiler.emit_asm import emit_asm
from compiler.frontend_caffe_weights import materialize_caffe_parameters
from compiler.frontend_manifest import load_manifest_model
from compiler.frontend_mlir import load_mlir_model
from compiler.frontend_onnx import load_onnx_model
from compiler.graph_fusion import fuse_model
from compiler.lower_to_gsnn import lower_network
from compiler.materialize_weights import materialize_conv_parameters
from compiler.passes import fuse_terminal_channel_concat
from compiler.spatial_tiling import tile_spatial_program
from compiler.tensor_layout import relocate_tensor_arena


@contextmanager
def _temporary_env(values: dict[str, str]) -> Iterator[None]:
    old = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _override_output_tensors(network, output_names: list[str]) -> None:
    tensor_shapes: dict[str, list[int | str]] = {
        network.input_tensor.name: list(network.input_tensor.shape),
    }
    for tensor in network.output_tensors:
        tensor_shapes[tensor.name] = list(tensor.shape)
    for block in network.blocks:
        for tensor in block.inputs + block.outputs:
            tensor_shapes.setdefault(tensor.name, list(tensor.shape))

    overridden = []
    missing: list[str] = []
    tensor_type = type(network.input_tensor)
    for name in output_names:
        shape = tensor_shapes.get(name)
        if not shape:
            missing.append(name)
            continue
        overridden.append(tensor_type(name=name, shape=list(shape)))

    if missing:
        raise KeyError(
            "Requested output tensors were not found in the fused network: "
            + ", ".join(missing)
        )

    network.output_tensors = overridden


def _assemble_gnx(asm_text: str, asm_out: Path, inc_out_dir: str, gnx_out: str) -> Path:
    weights_bundle = Path(inc_out_dir) / "weights_bundle.s"
    if not weights_bundle.is_file():
        raise FileNotFoundError(f"missing generated weight bundle: {weights_bundle}")
    full_asm_path = asm_out.with_suffix(".full.s")
    full_asm_path.write_text(
        weights_bundle.read_text(encoding="utf-8") + "\n" + asm_text,
        encoding="utf-8",
    )
    assembler = Path(__file__).resolve().parents[1] / "gsnn_loader" / "tools" / "as.py"
    subprocess.run(
        [sys.executable, str(assembler), "-o", gnx_out, str(full_asm_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    return full_asm_path


def compile_model(
    model_path: str,
    json_out: str,
    asm_out: str,
    artifacts_dir: str,
    inc_out_dir: str,
    input_format: str,
    caffemodel_path: str | None = None,
    output_tensors: list[str] | None = None,
    *,
    tile_spatial: bool = False,
    tile_size: int = 16,
    halo: int = 1,
    arena_base: int | None = None,
    input_address: int | None = None,
    weight_limit: int = 0,
    alignment: int = 32,
    emit_real_runtime: bool = False,
    gnx_out: str | None = None,
) -> None:
    if input_format == "onnx":
        parsed = load_onnx_model(model_path, load_values=True)
        fused = fuse_model(parsed)
        if caffemodel_path:
            fused = materialize_caffe_parameters(fused, caffemodel_path, artifacts_dir)
        else:
            fused = materialize_conv_parameters(parsed, fused, artifacts_dir)
    elif input_format == "mlir":
        parsed = load_mlir_model(model_path)
        fused = fuse_model(parsed)
        if caffemodel_path:
            fused = materialize_caffe_parameters(fused, caffemodel_path, artifacts_dir)
        else:
            fused = materialize_conv_parameters(parsed, fused, artifacts_dir)
    elif input_format == "manifest":
        fused = load_manifest_model(model_path)
        if caffemodel_path:
            fused = materialize_caffe_parameters(fused, caffemodel_path, artifacts_dir)
    else:
        raise ValueError(f"Unsupported input format {input_format!r}")
    if output_tensors:
        _override_output_tensors(fused, output_tensors)
    lowered = lower_network(fused)

    if arena_base is not None:
        if input_address is None:
            raise ValueError("input_address is required when arena_base is set")
        relocate_tensor_arena(
            lowered,
            arena_base=arena_base,
            input_address=input_address,
            weight_limit=weight_limit,
            alignment=alignment,
        )
    if tile_spatial:
        if arena_base is None or input_address is None:
            raise ValueError("spatial tiling requires arena_base and input_address")
        lowered = tile_spatial_program(
            lowered,
            tile_size=tile_size,
            halo=halo,
            arena_base=arena_base,
            input_base=input_address,
        )
        while fuse_terminal_channel_concat(lowered):
            pass

    include_files = emit_data_includes(lowered, inc_out_dir)

    _write_json(Path(json_out), lowered.to_dict())
    asm_path = Path(asm_out)
    asm_path.parent.mkdir(parents=True, exist_ok=True)
    if emit_real_runtime:
        with _temporary_env({
            "GSNN_REAL_CONV_BLOCKS": "all",
            "GSNN_REAL_CONCAT_BLOCKS": "all",
            "GSNN_LEGACY_VAR_TABLES": "1",
        }):
            asm_text = emit_asm(lowered)
    else:
        asm_text = emit_asm(lowered)
    asm_path.write_text(asm_text, encoding="utf-8")

    full_asm_path = None
    if gnx_out:
        full_asm_path = _assemble_gnx(asm_text, asm_path, inc_out_dir, gnx_out)

    print(f"Wrote JSON IR: {json_out}")
    print(f"Wrote ASM: {asm_out}")
    if full_asm_path is not None:
        print(f"Wrote full ASM: {full_asm_path}")
    print(f"Wrote weight artifacts: {artifacts_dir}")
    print(f"Wrote GSNN include files: {len(include_files)} into {inc_out_dir}")
    if gnx_out:
        print(f"Wrote GNX: {gnx_out}")
    print(f"Blocks: {len(lowered.blocks)}")
    print("Output heads:", ", ".join(tensor.name for tensor in lowered.output_tensors))


def _int_auto(text: str) -> int:
    return int(text, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="GSNN compiler skeleton")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", help="Path to the ONNX model")
    source.add_argument("--mlir", help="Path to the ONNX MLIR model")
    source.add_argument("--manifest", help="Path to the Caffe-derived manifest JSON")
    parser.add_argument(
        "--caffemodel",
        help="Optional Caffe model weights used to materialize/fold conv parameters",
    )
    parser.add_argument(
        "--json-out",
        default="build/gsnn_ir.json",
        help="Path for the lowered JSON IR output",
    )
    parser.add_argument(
        "--asm-out",
        default="build/gsnn_skeleton.s",
        help="Path for the assembly output",
    )
    parser.add_argument(
        "--gnx-out",
        help="Optional path for assembling the generated code into a runtime GNX",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="build/artifacts",
        help="Directory for materialized folded weights and bias tensors",
    )
    parser.add_argument(
        "--inc-out-dir",
        default="build/inc",
        help="Directory for generated GSNN weight/bias include files",
    )
    parser.add_argument(
        "--output-tensors",
        nargs="+",
        help="Optional explicit output tensor names. Useful for SSD builds that stop at raw prediction heads.",
    )
    parser.add_argument(
        "--tile-spatial",
        action="store_true",
        help="Apply the generic fixed-tile spatial tiling pass before code emission",
    )
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--halo", type=int, default=1)
    parser.add_argument("--arena-base", type=_int_auto)
    parser.add_argument("--input-address", type=_int_auto)
    parser.add_argument("--weight-limit", type=_int_auto, default=0)
    parser.add_argument("--alignment", type=int, default=32)
    parser.add_argument(
        "--emit-real-runtime",
        action="store_true",
        help="Emit real legacy engine runtimes for every supported block instead of skeleton TODO bodies",
    )
    args = parser.parse_args()

    model_path = args.onnx or args.mlir or args.manifest
    input_format = "onnx" if args.onnx else "mlir" if args.mlir else "manifest"
    compile_model(
        model_path,
        args.json_out,
        args.asm_out,
        args.artifacts_dir,
        args.inc_out_dir,
        input_format,
        caffemodel_path=args.caffemodel,
        output_tensors=args.output_tensors,
        tile_spatial=args.tile_spatial,
        tile_size=args.tile_size,
        halo=args.halo,
        arena_base=args.arena_base,
        input_address=args.input_address,
        weight_limit=args.weight_limit,
        alignment=args.alignment,
        emit_real_runtime=args.emit_real_runtime,
        gnx_out=args.gnx_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
