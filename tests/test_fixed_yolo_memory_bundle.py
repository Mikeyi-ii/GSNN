from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from compiler.fixed_yolo_memory import expand_fixed_yolo_memory_bundle
from compiler.teacher_layout import (
    TEACHER_MEMORY_END_ADDR,
    TEACHER_MEMORY_SYMBOL_ADDRS,
    TEACHER_MEMORY_SYMBOL_NAMES,
)


def _compact_bundle() -> str:
    lines = ["# compact weights", ".memory", ""]
    for internal in sorted(TEACHER_MEMORY_SYMBOL_NAMES):
        if internal == "G.d_data" or not internal.startswith("G.layer"):
            continue
        lines.extend([f".= 0x00000000", f"{internal}:", ".hword 0x1234", ""])
    return "\n".join(lines)


def test_expand_fixed_yolo_memory_bundle_exposes_only_teacher_symbols() -> None:
    output = expand_fixed_yolo_memory_bundle(_compact_bundle(), b"\x01\x02" * 8)

    labels = re.findall(r"^(G\.[A-Za-z0-9_]+):$", output, flags=re.MULTILINE)
    expected_names = {TEACHER_MEMORY_SYMBOL_NAMES[name] for name in TEACHER_MEMORY_SYMBOL_NAMES}
    assert len(labels) == 41
    assert set(labels) == expected_names
    assert len(labels) == len(set(labels))

    assert output.startswith("# Fixed YOLO256 memory bundle\n.memory\n")
    assert ".= 0x06411000\nG.d_data:" in output
    assert ".symalias G.layer1_conv_weight,G.wt_layer1_conv_relu_pooling" in output
    assert f".= 0x{TEACHER_MEMORY_SYMBOL_ADDRS['G.d_layer2_maxpool']:08X}\nG.d_layer2_maxpool:\n.fill 0x20000,0x00000000" in output
    assert f".= 0x{TEACHER_MEMORY_END_ADDR - 0xA600:08X}\nG.d_layer22_conv:\n.fill 0x2980,0x00000000" in output


def test_expand_fixed_yolo_memory_bundle_rejects_missing_weight_symbol() -> None:
    compact = _compact_bundle().replace("G.layer22_conv_bias:", "G.unexpected_label:")

    with pytest.raises(ValueError, match="missing compact weight/bias symbols: G.layer22_conv_bias"):
        expand_fixed_yolo_memory_bundle(compact, b"\x00\x00")


def test_fixed_yolo_memory_bundle_cli_writes_assembly_and_metadata(tmp_path: Path) -> None:
    compact = tmp_path / "compact.s"
    fixture = tmp_path / "input.bin"
    output = tmp_path / "fixed.s"
    metadata = tmp_path / "fixed.json"
    compact.write_text(_compact_bundle(), encoding="utf-8")
    fixture.write_bytes(b"\x01\x02" * 8)

    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "tools" / "build_fixed_yolo_memory_bundle.py"),
            "--compact-bundle",
            str(compact),
            "--input-fixture",
            str(fixture),
            "--output",
            str(output),
            "--metadata-out",
            str(metadata),
        ],
        text=True,
        capture_output=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert output.is_file()
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert payload["memory_start"] == 0x06411000
    assert payload["memory_end"] == TEACHER_MEMORY_END_ADDR
    assert payload["total_symbols"] == 41
    assert payload["input_bytes"] == 16
    assert payload["output_sha256"]
