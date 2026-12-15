from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.fixed_yolo_memory import write_fixed_yolo_memory_bundle


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Expand a compact YOLO256 weight bundle into the fixed memory ABI"
    )
    parser.add_argument("--compact-bundle", required=True)
    parser.add_argument("--input-fixture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-out", required=True)
    parser.add_argument("--source-metadata")
    args = parser.parse_args()

    compact = Path(args.compact_bundle)
    fixture = Path(args.input_fixture)
    output = Path(args.output)
    metadata_path = Path(args.metadata_out)
    if not compact.is_file():
        raise FileNotFoundError(f"missing compact weight bundle: {compact}")
    if not fixture.is_file():
        raise FileNotFoundError(f"missing input fixture: {fixture}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with compact.open("r", encoding="utf-8") as source, temporary.open(
            "w", encoding="utf-8", newline="\n"
        ) as destination:
            stats = write_fixed_yolo_memory_bundle(
                source, fixture.read_bytes(), destination
            )
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    metadata = {
        "memory_layout": "fixed_yolo256",
        "compact_bundle": str(compact.resolve()),
        "compact_bundle_bytes": compact.stat().st_size,
        "compact_bundle_sha256": sha256_file(compact),
        "input_fixture": str(fixture.resolve()),
        "input_fixture_bytes": fixture.stat().st_size,
        "input_fixture_sha256": sha256_file(fixture),
        "output": str(output.resolve()),
        "output_bytes": output.stat().st_size,
        "output_sha256": sha256_file(output),
        **stats,
    }
    if args.source_metadata:
        source_metadata = Path(args.source_metadata)
        metadata["source_metadata"] = str(source_metadata.resolve())
        metadata["source_metadata_sha256"] = sha256_file(source_metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"FIXED_MEMORY_OUTPUT={output.resolve()}")
    print(f"FIXED_MEMORY_BYTES={metadata['output_bytes']}")
    print(f"FIXED_MEMORY_SHA256={metadata['output_sha256']}")
    print(f"MEMORY_START=0x{metadata['memory_start']:08X}")
    print(f"MEMORY_END=0x{metadata['memory_end']:08X}")
    print(f"TOTAL_SYMBOLS={metadata['total_symbols']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
