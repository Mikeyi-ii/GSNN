import json
from pathlib import Path

import pytest

from tools.derive_gsnn_layout import derive_layout_from_bundle_metadata


def test_bundle_end_drives_weight_arena_and_input_addresses(tmp_path: Path) -> None:
    metadata_path = tmp_path / "weights.json"
    metadata_path.write_text(
        json.dumps({"constant_memory_end": 0x039E2D40}), encoding="utf-8"
    )

    layout = derive_layout_from_bundle_metadata(metadata_path)

    assert layout == {
        "weight_limit": 0x039E2D40,
        "arena_base": 0x03A00000,
        "input_address": 0x03A00000,
    }


def test_bundle_end_must_be_non_negative_and_alignment_must_be_power_of_two(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "weights.json"
    metadata_path.write_text(json.dumps({"constant_memory_end": -1}), encoding="utf-8")

    with pytest.raises(ValueError, match="constant_memory_end must be non-negative"):
        derive_layout_from_bundle_metadata(metadata_path)

    metadata_path.write_text(json.dumps({"constant_memory_end": 0x100}), encoding="utf-8")
    with pytest.raises(ValueError, match="alignment must be a positive power of two"):
        derive_layout_from_bundle_metadata(metadata_path, region_alignment=24)
