from __future__ import annotations

import argparse
import json
from pathlib import Path


def _align_up(value: int, alignment: int) -> int:
    return -(-value // alignment) * alignment


def derive_layout_from_bundle_metadata(
    metadata_path: str | Path, *, region_alignment: int = 1 << 20
) -> dict[str, int]:
    if region_alignment <= 0 or region_alignment & (region_alignment - 1):
        raise ValueError("region_alignment must be a positive power of two")

    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if "constant_memory_end" not in payload:
        raise ValueError("bundle metadata is missing constant_memory_end")
    constant_memory_end = payload["constant_memory_end"]
    if isinstance(constant_memory_end, bool) or not isinstance(constant_memory_end, int):
        raise ValueError("constant_memory_end must be an integer")
    if constant_memory_end < 0:
        raise ValueError("constant_memory_end must be non-negative")

    tensor_base = _align_up(constant_memory_end, region_alignment)
    return {
        "weight_limit": constant_memory_end,
        "arena_base": tensor_base,
        "input_address": tensor_base,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Derive GSNN tensor layout options from weight-bundle metadata"
    )
    parser.add_argument("--metadata", required=True, help="Bundle metadata JSON")
    parser.add_argument("--region-alignment", type=int, default=1 << 20)
    args = parser.parse_args()

    layout = derive_layout_from_bundle_metadata(
        args.metadata, region_alignment=args.region_alignment
    )
    print(f"WEIGHT_LIMIT={layout['weight_limit']}")
    print(f"ARENA_BASE={layout['arena_base']}")
    print(f"INPUT_ADDRESS={layout['input_address']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
