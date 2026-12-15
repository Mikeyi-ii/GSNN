#!/usr/bin/env python3
"""Verify cross-engine table contracts in emitted GSNN assembly."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def table_words(text: str, label: str) -> list[str]:
    marker = f"{label}:\n"
    start = text.find(marker)
    if start < 0:
        marker = f"# task-table {label}\n"
        start = text.find(marker)
    if start < 0:
        raise ValueError(f"missing table {label}")
    start += len(marker)
    ends = [position for position in (text.find(".balign", start), text.find("\n.text", start)) if position >= 0]
    if not ends:
        raise ValueError(f"missing section end after {label}")
    end = min(ends)
    return re.findall(r"^\s*\.word\s+(.+?)\s*$", text[start:end], re.M)


def padded_words(words: list[str], width: int = 16) -> list[str]:
    if len(words) > width:
        raise ValueError(f"table has {len(words)} words, expected <= {width}")
    return words + ["0"] * (width - len(words))


def defined_task_table_prefixes(text: str, engine: str) -> list[str]:
    prefixes = set(re.findall(rf"^L\.(.+?)_{engine}_table:$", text, re.M))
    prefixes.update(
        re.findall(
            rf"^# task-table L\.(.+?)_{engine}_table$",
            text,
            re.M,
        )
    )
    return sorted(prefixes)


def normalize_teacher_runtime_labels(text: str) -> str:
    for engine in ("input", "filter", "post", "output"):
        section_start = text.find(f".engine {engine}\n")
        if section_start < 0:
            continue
        next_engine = text.find("\n.engine ", section_start + 1)
        section_end = len(text) if next_engine < 0 else next_engine
        section = text[section_start:section_end]
        section = section.replace(
            "L._start:", f"L.{engine}_runtime_start:", 1
        )
        if engine == "output":
            section = re.sub(
                r"(^[ \t]*ja\s+always,\$r0,L\.f_end_end[ \t]*\n)",
                r"\1L.output_runtime_done:\n",
                section,
                count=1,
                flags=re.M,
            )
        else:
            section = section.replace(
                "L.l_loop_to_death_:",
                f"L.{engine}_runtime_done:",
                1,
            )
        text = text[:section_start] + section + text[section_end:]
    return text


def verify_task(text: str, prefix: str) -> None:
    input_words = padded_words(table_words(text, f"L.{prefix}_input_table"))
    post_words = padded_words(table_words(text, f"L.{prefix}_post_table"))
    output_words = padded_words(table_words(text, f"L.{prefix}_output_table"))
    for name, words in (
        ("input", input_words),
        ("post", post_words),
        ("output", output_words),
    ):
        if len(words) != 16:
            raise ValueError(f"{prefix}: {name} table has {len(words)} words")

    try:
        filter_words = table_words(text, f"L.{prefix}_filter_table")
    except ValueError:
        filter_words = []
    if filter_words:
        filter_words = padded_words(filter_words)

    if post_words[6] != output_words[5]:
        raise ValueError(
            f"{prefix}: post.out_channels={post_words[6]} "
            f"!= output.out_channels={output_words[5]}"
        )

    if filter_words:
        if input_words[0] != filter_words[0]:
            raise ValueError(
                f"{prefix}: input.in_channels={input_words[0]} "
                f"!= filter.in_channels={filter_words[0]}"
            )
        if filter_words[1] != post_words[6]:
            raise ValueError(
                f"{prefix}: filter.out_channels={filter_words[1]} "
                f"!= post.out_channels={post_words[6]}"
            )

    if filter_words and filter_words[6] == "0x270f":
        if filter_words[3] != post_words[0]:
            raise ValueError(
                f"{prefix}: pool filter output bank={filter_words[3]} "
                f"!= post input bank={post_words[0]}"
            )
    elif filter_words:
        if filter_words[6:8] != post_words[0:2]:
            raise ValueError(
                f"{prefix}: filter output banks={filter_words[6:8]} "
                f"!= post input banks={post_words[0:2]}"
            )

    if post_words[5] == "0x270f" and output_words[1] != "0x270f":
        if post_words[4] != output_words[0]:
            raise ValueError(
                f"{prefix}: post output bank={post_words[4]} "
                f"!= output input bank={output_words[0]}"
            )
    elif post_words[4:6] != output_words[0:2]:
        raise ValueError(
            f"{prefix}: post output banks={post_words[4:6]} "
            f"!= output input banks={output_words[0:2]}"
        )


def verify_assembly_syntax(text: str) -> None:
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = re.sub(r"\s+", " ", raw_line.split("#", 1)[0].strip())
        if not line.startswith(("ja ", "calla ")):
            continue
        if re.search(r",L\.[^,\s]+:$", line):
            raise ValueError(
                f"branch target contains label terminator at line {line_number}: {line}"
            )


def runtime_lines(text: str, start_label: str, end_label: str) -> list[str]:
    start = text.find(start_label)
    end = text.find(end_label, start)
    if start < 0 or end < 0:
        raise ValueError(f"missing runtime labels {start_label}/{end_label}")
    return [re.sub(r"\s+", " ", line.strip()) for line in text[start:end].splitlines() if line.strip()]


def engine_task_calls(lines: list[str], engine: str) -> list[int]:
    calls = [
        index
        for index, line in enumerate(lines)
        if line.startswith(f"calla $r1,L.f_{engine}")
        or line.startswith("calla $r1,L.f_patch_copy")
    ]
    if not calls:
        raise ValueError(f"{engine} runtime has no {engine} task calls")
    return calls


def pre_call_segments(lines: list[str], calls: list[int]) -> list[list[str]]:
    return [
        lines[(calls[index - 1] + 1) if index else 0 : call]
        for index, call in enumerate(calls)
    ]


def direct_table_reference(segment: list[str], engine: str) -> str | None:
    pattern = re.compile(rf"copyi \$r2,(L\..+_{engine}_table)")
    references = [match.group(1) for line in segment if (match := pattern.fullmatch(line))]
    if len(references) > 1:
        raise ValueError(f"{engine} task has multiple explicit table labels: {references}")
    return references[0] if references else None


def dispatch_style(segments: list[list[str]], engine: str) -> str:
    direct = [direct_table_reference(segment, engine) for segment in segments]
    return "stable" if any(reference is not None for reference in direct) else "pointer"


def verify_task_table_inventory(
    text: str,
    engine: str,
    referenced: list[str],
    task_count: int,
) -> None:
    defined = re.findall(rf"^L\.(.+?)_{engine}_table:$", text, re.M)
    if len(defined) != task_count:
        raise ValueError(
            f"{engine} task table count={len(defined)} != runtime task count={task_count}"
        )
    expected = sorted(f"L.{prefix}_{engine}_table" for prefix in defined)
    if sorted(referenced) != expected:
        missing = sorted(set(expected) - set(referenced))
        extra = sorted(set(referenced) - set(expected))
        raise ValueError(
            f"{engine} stable table inventory mismatch missing={missing} extra={extra}"
        )


def verify_input_handshake(text: str) -> int:
    text = normalize_teacher_runtime_labels(text)
    lines = runtime_lines(text, "L.input_runtime_start:", "L.input_runtime_done:")
    calls = engine_task_calls(lines, "input")
    segments = pre_call_segments(lines, calls)
    style = dispatch_style(segments, "input")

    referenced: list[str] = []
    for task_index, (call_index, segment) in enumerate(zip(calls, segments)):
        next_call = calls[task_index + 1] if task_index + 1 < len(calls) else len(lines)
        after_call = lines[call_index + 1 : next_call]

        if style == "stable":
            label = direct_table_reference(segment, "input")
            if label is None:
                raise ValueError(f"input task {task_index} missing stable table label")
            referenced.append(label)
            if "copyi $g0,1" not in after_call:
                raise ValueError(f"input task {task_index} must signal $g0=1 after call")
            if task_index + 1 < len(calls):
                if not any(re.fullmatch(r"wait\s+ne,\$g6", line) for line in after_call):
                    raise ValueError(f"input task {task_index} missing wait ne,$g6")
                if "copyi $g6,0" not in after_call:
                    raise ValueError(f"input task {task_index} must clear $g6")
        else:
            if not any(re.fullmatch(r"wait\s+ne,\$g6", line) for line in segment):
                raise ValueError(f"input task {task_index} missing wait ne,$g6")
            if "copyi $g6,0" not in segment:
                raise ValueError(f"input task {task_index} must clear $g6")
            if task_index == 0:
                if not any(re.fullmatch(r"copyi \$r2,(?:0|0x0+)", line) for line in segment):
                    raise ValueError("input runtime missing initial table pointer")
            elif not any(re.fullmatch(r"addi \$r2,\$r2,0x10", line) for line in segment):
                raise ValueError(f"input task {task_index} missing table pointer increment")
            if "copyi $g0,1" not in after_call:
                raise ValueError(f"input task {task_index} must signal $g0=1 after call")

    if style == "stable":
        runtime_text = "\n".join(lines)
        if re.search(r"^addi\s+\$r2,\$r2,0x10$", runtime_text, re.M):
            raise ValueError("input stable dispatch mixes table pointer increments")
        verify_task_table_inventory(text, "input", referenced, len(calls))
    else:
        defined = defined_task_table_prefixes(text, "input")
        if len(defined) != len(calls):
            raise ValueError(
                f"input task table count={len(defined)} != runtime task count={len(calls)}"
            )
    return len(calls)


def verify_post_dispatch(text: str) -> int:
    text = normalize_teacher_runtime_labels(text)
    lines = runtime_lines(text, "L.post_runtime_start:", "L.post_runtime_done:")
    calls = engine_task_calls(lines, "post")
    segments = pre_call_segments(lines, calls)
    style = dispatch_style(segments, "post")
    referenced: list[str] = []

    for task_index, segment in enumerate(segments):
        if style == "stable":
            label = direct_table_reference(segment, "post")
            if label is None:
                raise ValueError(f"post task {task_index} missing stable table label")
            referenced.append(label)
        else:
            if task_index == 0:
                if not any(re.fullmatch(r"copyi \$r2,(?:0|0x0+)", line) for line in segment):
                    raise ValueError("post runtime missing initial table pointer")
            elif not any(re.fullmatch(r"addi \$r2,\$r2,0x10", line) for line in segment):
                raise ValueError(f"post task {task_index} missing table pointer increment")

    if style == "stable":
        runtime_text = "\n".join(lines)
        if re.search(r"^addi\s+\$r2,\$r2,0x10$", runtime_text, re.M):
            raise ValueError("post stable dispatch mixes table pointer increments")
        verify_task_table_inventory(text, "post", referenced, len(calls))
    else:
        defined = defined_task_table_prefixes(text, "post")
        if len(defined) != len(calls):
            raise ValueError(
                f"post task table count={len(defined)} != runtime task count={len(calls)}"
            )
    return len(calls)


def verify_output_handshake(text: str) -> int:
    text = normalize_teacher_runtime_labels(text)
    lines = runtime_lines(text, "L.output_runtime_start:", "L.output_runtime_done:")
    calls = engine_task_calls(lines, "output")
    segments = pre_call_segments(lines, calls)
    style = dispatch_style(segments, "output")
    referenced: list[str] = []

    if style == "pointer" and "copyi $g6,1" not in segments[0]:
        raise ValueError("output runtime must seed $g6 before the first task")

    for task_index, (call_index, segment) in enumerate(zip(calls, segments)):
        next_call = calls[task_index + 1] if task_index + 1 < len(calls) else len(lines)
        after_call = lines[call_index + 1 : next_call]

        if style == "stable":
            label = direct_table_reference(segment, "output")
            if label is None:
                raise ValueError(f"output task {task_index} missing stable table label")
            referenced.append(label)
        else:
            if not any(re.fullmatch(r"wait\s+eq,\$g6", line) for line in segment):
                raise ValueError(f"output task {task_index} missing wait eq,$g6")
            if task_index > 0 and not any(
                re.fullmatch(r"addi \$r2,\$r2,0x10", line) for line in segment
            ):
                raise ValueError(f"output task {task_index} missing table pointer increment")

        if style == "stable" or task_index + 1 < len(calls):
            if "copyi $g6,1" not in after_call:
                raise ValueError(f"output task {task_index} missing $g6 completion")

    runtime_text = "\n".join(lines)
    if style == "stable":
        if re.search(r"^addi\s+\$r2,\$r2,0x10$", runtime_text, re.M):
            raise ValueError("output stable dispatch mixes table pointer increments")
        if re.search(r"^wait\s+eq,\$g6$", runtime_text, re.M):
            raise ValueError("output stable dispatch unexpectedly waits on $g6")
        if "L.output_runtime_halt:" in text or "L.f_end_end:" in text:
            raise ValueError("output stable dispatch unexpectedly emits teacher halt")
        verify_task_table_inventory(text, "output", referenced, len(calls))
    else:
        if not re.search(
            r"^ja\s+always,\$r0,L\.(?:output_runtime_halt|f_end_end)$",
            runtime_text,
            re.M,
        ):
            raise ValueError("output pointer dispatch missing teacher halt branch")
        if re.search(
            r"^ja\s+always,\$r0,L\.output_runtime_done$", runtime_text, re.M
        ):
            raise ValueError("output pointer dispatch self-loops instead of halting")
        halt = re.search(
            r"^L\.(?:output_runtime_halt|f_end_end):\n"
            r"\s*copyui\s+\$g15,0x4000\n"
            r"L\.(?:output_loop_to_death|l_loop_to_death_):\n"
            r"\s*ja\s+always,\$r1,L\.(?:output_loop_to_death|l_loop_to_death_)\s*$",
            text,
            re.M,
        )
        if halt is None:
            raise ValueError(
                "output pointer dispatch missing $g15 halt and final self-loop"
            )
        defined = defined_task_table_prefixes(text, "output")
        if len(defined) != len(calls):
            raise ValueError(
                f"output task table count={len(defined)} != runtime task count={len(calls)}"
            )
    return len(calls)


def verify_trimmed_data_sections(text: str) -> None:
    matches = re.findall(
        r"^\.engine\s+(\w+)\n\.data\n(.*?)\n\.text$",
        text,
        re.M | re.S,
    )
    if not matches:
        raise ValueError("no engine data sections found")
    for engine, body in matches:
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"{engine} data section is empty")
        last = lines[-1]
        if last == ".balign 64" or re.fullmatch(r"\.word\s+0(?:x0+)?", last):
            raise ValueError(f"{engine} data section has trailing padding: {last}")


def verify_no_legacy_g1_gate(text: str) -> None:
    text = normalize_teacher_runtime_labels(text)
    runtime_text = "\n".join(
        line
        for start, end in (
            ("L.input_runtime_start:", "L.input_runtime_done:"),
            ("L.filter_runtime_start:", "L.filter_runtime_done:"),
            ("L.output_runtime_start:", "L.output_runtime_done:"),
        )
        for line in runtime_lines(text, start, end)
    )
    if re.search(r"^wait\s+(?:eq|ne),\$g1$", runtime_text, re.M):
        raise ValueError("runtime still waits on legacy $g1 completion gate")
    if re.search(r"^copyi\s+\$g1,1$", runtime_text, re.M):
        raise ValueError("runtime still raises legacy $g1 completion gate")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    args = parser.parse_args()
    text = args.assembly.read_text(encoding="utf-8")
    verify_assembly_syntax(text)
    prefixes = defined_task_table_prefixes(text, "input")
    if not prefixes:
        raise SystemExit("no emitted engine tasks found")
    for prefix in prefixes:
        verify_task(text, prefix)
    required_ddr_initializers = {
        ".def ddr_base,0x000000",
        ".def ddr_weight_offset,0x000000",
        ".def ddr_input_offset,0x04000000",
        ".def ddr_temp_offset,0x06800000",
        ".def ddr_output_offset,0x0A000000",
    }
    missing_initializers = sorted(item for item in required_ddr_initializers if item not in text)
    if missing_initializers:
        raise ValueError(f"teacher DDR initializer contract missing: {missing_initializers}")
    input_tasks = verify_input_handshake(text)
    post_tasks = verify_post_dispatch(text)
    output_tasks = verify_output_handshake(text)
    verify_trimmed_data_sections(text)
    verify_no_legacy_g1_gate(text)
    print(f"engine_contract_tasks={len(prefixes)} PASS")
    print("data_trailing_padding=absent PASS")
    print("teacher_ddr_initializers=PASS")
    print(f"input_handshake_tasks={input_tasks} PASS")
    print(f"post_dispatch_tasks={post_tasks} PASS")
    print(f"output_handshake_tasks={output_tasks} PASS")
    print("legacy_g1_gate=absent PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
