#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fnmatch
import re
import sys
from pathlib import Path

ENGINES = ("input", "filter", "post", "output")


def engine_instructions(text: str, engine: str) -> list[str]:
    active = False
    instructions: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith(".engine "):
            active = line == f".engine {engine}"
            continue
        if not active or not line or line.startswith(("#", ".", "L.")):
            continue
        line = line.split("#", 1)[0].strip()
        if re.match(r"^[a-z][a-z0-9]*\s+", line):
            instructions.append(canonical_instruction(line))
    return instructions


def first_input_channels(text: str) -> int | None:
    match = re.search(
        r"^L\..*_input_table:\n\s*\.word\s+([^\s#]+)",
        text,
        re.MULTILINE,
    )
    if match is None:
        match = re.search(
            r"^\.engine input\n\.data\n"
            r"(?:\.balign 64\n)?"
            r"(?:L\.var_table:\n)?"
            r"(?:# task-table L\..*_input_table\n)?"
            r"\s*\.word\s+([^\s#]+)",
            text,
            re.MULTILINE,
        )
    if match is None:
        return None
    try:
        return int(match.group(1), 0)
    except ValueError:
        return None


def canonical_instruction(line: str) -> str:
    line = re.sub(r"\s+", " ", line)
    pieces = line.split(" ")
    canonical: list[str] = []
    for piece in pieces:
        segments = piece.split(",")
        normalized = [
            f"0x{int(segment, 0):x}"
            if re.fullmatch(r"(?:0x[0-9a-fA-F]+|\d+)", segment)
            else segment
            for segment in segments
        ]
        canonical.append(",".join(normalized))
    return " ".join(canonical)


def expected_startup_teacher(engine: str, first_input_channels: int | None = None) -> list[str]:
    result = ["wait eq,$g15"]
    result.extend(f"copyi $r{index},0x0" for index in range(16))
    result.extend(f"copyui $r{index},0x0" for index in range(16))
    result.append("copyi $r0,0xff8")
    if engine == "input":
        result.extend(
            [
                "copyi $r2,0x0",
                "st $g14,$r0,7",
                "st $g13,$r0,6",
                "st $g12,$r0,5",
                "st $g11,$r0,4",
                "st $g10,$r0,3",
                "st $g8,$r0,2",
                "st $g9,$r0,1",
                "copyi $g15,0x1",
                "ld $r15,$r0,2",
                "copyi $r15,0x2",
            ]
        )
    elif engine == "filter":
        result.append(
            "copyi $r15,0xf8"
            if first_input_channels is not None and first_input_channels <= 3
            else "copyi $r15,0x0"
        )
    elif engine == "output":
        result.extend(
            [
                "copyi $r2,0x0",
                "st $g14,$r0,7",
                "st $g13,$r0,6",
                "st $g12,$r0,5",
                "st $g11,$r0,4",
                "st $g10,$r0,3",
                "st $g8,$r0,2",
                "st $g9,$r0,1",
                "copyi $g6,0x1",
                "ld $r15,$r0,2",
                "copyi $r15,0x2",
            ]
        )
    return result


def expected_dispatch_teacher(engine: str, count: int) -> list[str]:
    expected: list[str] = []
    for index in range(count):
        last = index + 1 == count
        if engine == "input":
            expected.extend(["wait ne,$g6", "copyi $g6,0x0"])
            if index == 0:
                expected.extend(
                    ["subi $r0,$r0,0x2", "copyi $r1,0x1", "st $r1,$r0,1"]
                )
            else:
                expected.extend(
                    [
                        "ld $r1,$r0,0",
                        "subi $r1,$r1,0x1",
                        "st $r1,$r0,0",
                        "addi $r2,$r2,0x10",
                        "subi $r0,$r0,0x6",
                        "st $r3,$r0,5",
                        "st $r3,$r0,4",
                        "st $r8,$r0,3",
                        "st $r9,$r0,2",
                        "st $r10,$r0,1",
                    ]
                )
            expected.append("calla $r1,*")
            expected.append("addi $r0,$r0,0x2" if last else "addi $r0,$r0,0x6")
            expected.append("copyi $g0,0x1")
        elif engine == "filter":
            expected.extend(
                ["wait ne,$g0", "subi $r0,$r0,0x5", "st $r3,$r0,1", "calla $r1,*", "addi $r0,$r0,0x5", "copyi $g0,0x0"]
            )
            if not last:
                expected.extend(
                    [
                        "ld $r1,$r0,0",
                        "subi $r1,$r1,0x1",
                        "st $r1,$r0,0",
                        "addi $r2,$r2,0x10",
                        "copyi $r15,0x0",
                    ]
                )
        elif engine == "post":
            expected.extend(
                ["subi $r0,$r0,0x2", "copyi $r1,0x1", "st $r1,$r0,1", "calla $r1,*", "addi $r0,$r0,0x2"]
            )
            if not last:
                expected.extend(
                    ["ld $r1,$r0,0", "subi $r1,$r1,0x1", "st $r1,$r0,0", "addi $r2,$r2,0x10"]
                )
        elif engine == "output":
            expected.extend(
                ["wait eq,$g6", "subi $r0,$r0,0x2", "copyi $r1,0x1", "st $r1,$r0,1", "calla $r1,*", "addi $r0,$r0,0x2"]
            )
            if not last:
                expected.extend(
                    ["copyi $g6,0x1", "ld $r1,$r0,0", "subi $r1,$r1,0x1", "st $r1,$r0,0", "addi $r2,$r2,0x10"]
                )
        else:
            raise AssertionError(engine)
    return expected


def expected_startup_legacy(engine: str) -> list[str]:
    result = ["wait eq,$g15"]
    if engine == "filter":
        result.extend(f"copyi $r{index},0x0" for index in range(16))
        result.extend(f"copyui $r{index},0x0" for index in range(16))
    result.append("copyi $r0,0xff8")
    result.append("copyi $r15,0x0" if engine == "filter" else "copyi $spec,0")
    return result


def expected_dispatch_legacy(engine: str, count: int) -> list[str]:
    expected: list[str] = []
    for index in range(count):
        last = index + 1 == count
        if engine == "input":
            expected.extend(
                [
                    "copyi $r2,L.*_input_table",
                    "calla $r1,L.*",
                    "copyi $g0,0x1",
                    "wait ne,$g6",
                ]
            )
            if not last:
                expected.append("copyi $g6,0x0")
        elif engine == "filter":
            expected.extend(
                [
                    "wait ne,$g0",
                    "subi $r0,$r0,0x5",
                    "st $r3,$r0,1",
                    "calla $r1,L.*",
                    "addi $r0,$r0,0x5",
                    "copyi $g0,0x0",
                    "ld $r1,$r0,0",
                    "subi $r1,$r1,0x1",
                    "st $r1,$r0,0",
                    "addi $r2,$r2,0x10",
                    "copyi $r15,0x0",
                ]
            )
        elif engine == "post":
            expected.extend(["copyi $r2,L.*_post_table", "calla $r1,L.*"])
        elif engine == "output":
            expected.extend(
                ["copyi $r2,L.*_output_table", "calla $r1,L.*", "copyi $g6,0x1"]
            )
        else:
            raise AssertionError(engine)
    return expected


def check_dispatch(
    engine: str,
    actual: list[str],
    startup_size: int,
    task_count: int,
    style: str,
) -> str | None:
    generator = (
        expected_dispatch_legacy if style == "legacy" else expected_dispatch_teacher
    )
    expected = [canonical_instruction(line) for line in generator(engine, task_count)]
    begin = startup_size
    got = actual[begin : begin + len(expected)]
    for index, (actual_line, expected_line) in enumerate(zip(got, expected)):
        if not fnmatch.fnmatchcase(actual_line, expected_line):
            return (
                f"index={begin + index} got={actual_line!r} "
                f"expected={expected_line!r}"
            )
    if len(got) != len(expected):
        return f"missing dispatch instructions: got={len(got)} expected={len(expected)}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("assembly", type=Path)
    parser.add_argument("--tasks", type=int, default=0)
    args = parser.parse_args()

    text = args.assembly.read_text(encoding="utf-8")
    input_channels = first_input_channels(text)
    failures = 0
    for engine in ENGINES:
        actual = engine_instructions(text, engine)
        candidates = (
            ("legacy", [canonical_instruction(line) for line in expected_startup_legacy(engine)]),
            (
                "teacher",
                [
                    canonical_instruction(line)
                    for line in expected_startup_teacher(engine, input_channels)
                ],
            ),
        )
        startup_matches = [
            (style, expected)
            for style, expected in candidates
            if actual[: len(expected)] == expected
        ]
        if not startup_matches:
            failures += 1
            expected = candidates[0][1]
            mismatch = next(
                (index for index, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                min(len(actual), len(expected)),
            )
            got = actual[mismatch] if mismatch < len(actual) else "<missing>"
            want = expected[mismatch] if mismatch < len(expected) else "<end>"
            print(
                f"ENGINE={engine} STARTUP_FAIL index={mismatch} "
                f"got={got!r} expected={want!r}"
            )
            continue
        task_count = args.tasks or len(
            re.findall(
                rf"^# task-table L\..*_{engine}_table$",
                text,
                re.MULTILINE,
            )
        )
        if task_count == 0:
            task_count = len(
                re.findall(rf"^L\..*_{engine}_table:$", text, re.MULTILINE)
            )
        if task_count == 0:
            task_count = sum(
                line.startswith("calla $r1,L.f_") for line in actual
            )
        if task_count == 0:
            failures += 1
            print(f"ENGINE={engine} DISPATCH_FAIL missing task tables")
            continue
        matched_style = None
        dispatch_errors: list[tuple[str, str]] = []
        for style, expected in startup_matches:
            dispatch_error = check_dispatch(
                engine, actual, len(expected), task_count, style
            )
            if dispatch_error is None:
                matched_style = style
                break
            dispatch_errors.append((style, dispatch_error))
        if matched_style is None:
            failures += 1
            style, dispatch_error = dispatch_errors[0]
            print(f"ENGINE={engine} DISPATCH_FAIL style={style} {dispatch_error}")
            continue
        print(f"ENGINE={engine} STARTUP=PASS DISPATCH=PASS STYLE={matched_style}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
