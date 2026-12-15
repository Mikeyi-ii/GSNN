#!/usr/bin/env python3
"""Summarize compiler/deployment artifact facts used by the paper."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

HEADER_SIZE = 20
SECTION_SIZE = 24
DTYPE_BYTES = {"fp16": 2, "float16": 2, "fp32": 4, "float32": 4, "int8": 1}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gnx_section_count(path: Path) -> int:
    with path.open("rb") as handle:
        header = handle.read(16)
        if len(header) != 16 or header[:4] != b"\x7fGNF":
            raise ValueError(f"{path}: not a GNX file")
        version, file_type, header_size, section_count = struct.unpack("<IHHH", header[4:14])
        if version != 1 or file_type != 2 or header_size != HEADER_SIZE:
            raise ValueError(f"{path}: unsupported GNX header")
        return section_count


def inspect_lowered_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    blocks = data.get("blocks", [])
    kinds = Counter(block.get("kind", "unknown") for block in blocks)
    outputs = []
    for tensor in data.get("output_tensors", []):
        shape = [int(dim) for dim in tensor.get("shape", [])]
        elements = math.prod(shape) if shape else 0
        elem_type = str(tensor.get("elem_type", "")).lower()
        byte_width = DTYPE_BYTES.get(elem_type)
        outputs.append(
            {
                "name": tensor.get("name"),
                "shape": shape,
                "elem_type": elem_type,
                "elements": elements,
                "bytes": elements * byte_width if byte_width is not None else None,
                "address": f"0x{int(tensor.get('address', 0)):08X}",
            }
        )
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "block_count": len(blocks),
        "block_kinds": dict(sorted(kinds.items())),
        "output_count": len(outputs),
        "output_elements_total": sum(item["elements"] for item in outputs),
        "output_bytes_total": sum(item["bytes"] or 0 for item in outputs),
        "outputs": outputs,
    }


def summarize_params(directory: Path) -> dict:
    files = sorted(path for path in directory.glob("*") if path.suffix == ".f32bin")
    return {
        "materialized_f32bin_files": len(files),
        "materialized_f32bin_bytes": sum(path.stat().st_size for path in files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lowered-json", required=True, type=Path)
    parser.add_argument("--params-dir", required=True, type=Path)
    parser.add_argument("--gnx", required=True, type=Path)
    parser.add_argument("--asm", type=Path, help="optional GSNN assembly file")
    parser.add_argument("--rebuild-gnx", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = {
        "lowered_ir": inspect_lowered_json(args.lowered_json),
        "materialized_parameters": summarize_params(args.params_dir),
        "deployment_gnx": {
            "bytes": args.gnx.stat().st_size,
            "sha256": sha256(args.gnx),
            "section_count": gnx_section_count(args.gnx),
        },
    }
    if args.asm:
        report["asm"] = {
            "bytes": args.asm.stat().st_size,
            "sha256": sha256(args.asm),
        }
    if args.rebuild_gnx:
        report["rebuild_gnx"] = {
            "bytes": args.rebuild_gnx.stat().st_size,
            "sha256": sha256(args.rebuild_gnx),
            "section_count": gnx_section_count(args.rebuild_gnx),
            "byte_identical_to_deployment_gnx": args.rebuild_gnx.read_bytes() == args.gnx.read_bytes(),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"ARTIFACT_SUMMARY blocks={report['lowered_ir']['block_count']} "
        f"params={report['materialized_parameters']['materialized_f32bin_files']} "
        f"heads={report['lowered_ir']['output_count']} "
        f"gnx_bytes={report['deployment_gnx']['bytes']} "
        f"sections={report['deployment_gnx']['section_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
