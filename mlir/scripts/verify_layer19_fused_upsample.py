from __future__ import annotations

import argparse
import re
from pathlib import Path


def attrs(line: str) -> dict[str, int | str]:
    values: dict[str, int | str] = {}
    for name, value in re.findall(r"gsnn\.([a-z_]+) = (\"[^\"]*\"|\d+)", line):
        values[name] = value.strip('"') if value.startswith('"') else int(value)
    return values


def table_words(text: str, label: str, width: int = 16) -> list[str]:
    body = text.split(label + ":", 1)[1]
    ends = [position for position in (body.find(".balign"), body.find("\n.text")) if position >= 0]
    if ends:
        body = body[: min(ends)]
    words = re.findall(r"^\s*\.word\s+(.+?)\s*$", body, re.M)
    if len(words) > width:
        raise AssertionError(f"{label}: {len(words)} words exceeds table width {width}")
    return words + ["0"] * (width - len(words))


def concat_address(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if "gsnnisa.concat" in line:
            return int(attrs(line)["address"])
    raise AssertionError(f"no gsnnisa.concat in {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("assembly", type=Path)
    args = parser.parse_args()

    pipeline = args.pipeline.read_text(encoding="utf-8")
    assert "gsnn.resize_nearest_2x" not in pipeline
    assert "gsnn.fused_upsample" in pipeline
    assert 'gsnn.template_name = "conv1x1_bn_relu_upsample"' in pipeline

    text = args.assembly.read_text(encoding="utf-8")
    target = concat_address(args.pipeline)
    required = [
        "# resource: post_main_relu_upsample.s",
        "# resource: output_main_upsample.s",
        "L.f_post_main_relu_upsample_be:",
        "L.f_output_main_upsample_be:",
    ]
    for marker in required:
        assert marker in text, f"missing marker: {marker}"

    conv_input_tables = re.findall(
        r"^L\.(?:layer19_branch_a_conv|layer19_branch_b_conv|layer19_tail_conv)_spatial_tile_00_input_table:$",
        text,
        re.M,
    )
    copy_input_tables = re.findall(
        r"^L\.layer19_branch_concat_spatial_tile_00_[01]_input_table:$", text, re.M
    )
    output_tables = re.findall(r"^L\..*_output_table:$", text, re.M)
    assert len(conv_input_tables) == 3, len(conv_input_tables)
    assert len(copy_input_tables) == 0, len(copy_input_tables)
    assert len(output_tables) == 3, len(output_tables)

    post = table_words(
        text, "L.layer19_branch_a_conv_spatial_tile_00_post_table"
    )
    assert len(post) == 16, len(post)
    assert int(post[2], 0) == 63, post[2]
    assert int(post[6], 0) == 128, post[6]
    assert int(post[7], 0) == 8, post[7]
    assert int(post[8], 0) == 16, post[8]

    output = table_words(
        text, "L.layer19_branch_a_conv_spatial_tile_00_output_table"
    )
    assert len(output) == 16, len(output)
    assert int(output[2], 0) == target, (target, output[2])
    assert int(output[3], 0) == 8, output[3]
    assert int(output[4], 0) == 31, output[4]
    assert int(output[5], 0) == 128, output[5]

    branch_b = table_words(
        text, "L.layer19_branch_b_conv_spatial_tile_00_output_table"
    )
    assert int(branch_b[2], 0) == target + 0x10000, (
        target + 0x10000,
        branch_b[2],
    )
    tail = table_words(text, "L.layer19_tail_conv_spatial_tile_00_input_table")
    assert int(tail[3], 0) == target, (target, tail[3])

    print("fused_upsample_pipeline=1")
    print("conv_input_tables=3")
    print("concat_copy_tables=0")
    print("output_tables=3")
    print("fused_input_spatial_numel=64")
    print("fused_output_spatial_numel=256")
    print("fused_post_slot7=8")
    print("fused_post_slot8=16")
    print("fused_output_loop=8")
    print("fused_output_last=31")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
