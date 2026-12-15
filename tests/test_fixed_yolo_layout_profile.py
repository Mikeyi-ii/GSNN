from __future__ import annotations

from pathlib import Path

from compiler.teacher_layout import TEACHER_MEMORY_SYMBOL_ADDRS


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "mlir" / "profiles" / "fixed_yolo256.layout"


def _profile_entries() -> dict[str, tuple[int, ...]]:
    entries: dict[str, tuple[int, ...]] = {}
    for raw in PROFILE.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        entries[fields[0]] = tuple(int(value, 0) for value in fields[1:])
    return entries


def test_fixed_yolo_layout_profile_matches_reverse_engineered_memory_symbols() -> None:
    entries = _profile_entries()

    assert entries["input"] == (
        TEACHER_MEMORY_SYMBOL_ADDRS["G.d_data"],
        0x000C0000,
    )
    expected_tensors = {
        "layer1-conv": "G.d_layer2_maxpool",
        "layer3-conv": "G.d_layer4_maxpool",
        "layer5-conv": "G.d_layer6_maxpool",
        "layer7-conv": "G.d_layer8_maxpool",
        "layer9-conv": "G.d_layer9_conv",
        "layer10-maxpool": "G.d_layer10_maxpool",
        "layer11-conv": "G.d_layer11_conv",
        "layer12-conv": "G.d_layer12_conv",
        "layer13-conv": "G.d_layer13_conv",
        "layer14-conv": "G.d_layer14_conv",
        "layer15-conv": "G.d_layer15_conv",
        "layer18-conv": "G.d_layer19_upsample",
        "layer19-concat": "G.d_layer19_upsample",
        "layer21-conv": "G.d_layer21_conv",
        "layer22-conv": "G.d_layer22_conv",
    }
    assert set(entries) == {"input", *expected_tensors}
    for tensor, symbol in expected_tensors.items():
        assert entries[tensor] == (TEACHER_MEMORY_SYMBOL_ADDRS[symbol],)
