from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "mlir" / "scripts" / "verify_emitted_engine_contract.py"
SPEC = importlib.util.spec_from_file_location("verify_emitted_engine_contract", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def test_runtime_handshakes_accept_pointer_step_emitter() -> None:
    text = """L.input_runtime_start:
  copyi  $r2,0
  wait   ne,$g6
  copyi  $g6,0
  calla  $r1,L.f_input_first
  copyi  $g0,1
  wait   ne,$g6
  copyi  $g6,0
  addi   $r2,$r2,0x10
  calla  $r1,L.f_input_second
  copyi  $g0,1
L.input_runtime_done:
L.output_runtime_start:
  copyi  $g6,1
  wait   eq,$g6
  calla  $r1,L.f_output_first
  copyi  $g6,1
  addi   $r2,$r2,0x10
  wait   eq,$g6
  calla  $r1,L.f_output_second
  copyi  $g6,1
  ja     always,$r0,L.output_runtime_halt
L.output_runtime_done:
L.output_runtime_halt:
  copyui $g15,0x4000
L.output_loop_to_death:
  ja     always,$r1,L.output_loop_to_death
# task-table L.first_input_table
# task-table L.second_input_table
# task-table L.first_output_table
# task-table L.second_output_table
"""
    assert VERIFY.verify_input_handshake(text) == 2
    assert VERIFY.verify_output_handshake(text) == 2


def test_runtime_dispatch_accepts_stable_explicit_table_labels() -> None:
    text = """L.input_runtime_start:
  copyi  $r2,L.layer1_input_table
  calla  $r1,L.f_input_first
  copyi  $g0,1
  wait   ne,$g6
  copyi  $g6,0
  copyi  $r2,L.layer2_input_table
  calla  $r1,L.f_input_second
  copyi  $g0,1
L.input_runtime_done:
L.post_runtime_start:
  copyi  $r2,L.layer1_post_table
  calla  $r1,L.f_post_first
  copyi  $r2,L.layer2_post_table
  calla  $r1,L.f_post_second
L.post_runtime_done:
L.output_runtime_start:
  copyi  $r2,L.layer1_output_table
  calla  $r1,L.f_output_first
  copyi  $g6,1
  copyi  $r2,L.layer2_output_table
  calla  $r1,L.f_output_second
  copyi  $g6,1
L.output_runtime_done:
L.layer1_input_table:
L.layer2_input_table:
L.layer1_post_table:
L.layer2_post_table:
L.layer1_output_table:
L.layer2_output_table:
"""
    assert VERIFY.verify_input_handshake(text) == 2
    assert VERIFY.verify_post_dispatch(text) == 2
    assert VERIFY.verify_output_handshake(text) == 2


def test_stable_input_requires_each_explicit_table_label() -> None:
    text = """L.input_runtime_start:
  copyi  $r2,L.layer1_input_table
  calla  $r1,L.f_input_first
  copyi  $g0,1
  wait   ne,$g6
  copyi  $g6,0
  calla  $r1,L.f_input_second
  copyi  $g0,1
L.input_runtime_done:
L.layer1_input_table:
L.layer2_input_table:
"""
    with pytest.raises(ValueError, match="input task 1 missing stable table label"):
        VERIFY.verify_input_handshake(text)


def test_pointer_input_requires_table_pointer_increment() -> None:
    text = """L.input_runtime_start:
  copyi  $r2,0
  wait   ne,$g6
  copyi  $g6,0
  calla  $r1,L.f_input_first
  copyi  $g0,1
  wait   ne,$g6
  copyi  $g6,0
  calla  $r1,L.f_input_second
  copyi  $g0,1
L.input_runtime_done:
L.layer1_input_table:
L.layer2_input_table:
"""
    with pytest.raises(ValueError, match="input task 1 missing table pointer increment"):
        VERIFY.verify_input_handshake(text)


def test_pointer_output_does_not_require_completion_after_last_task() -> None:
    text = """L.output_runtime_start:
  copyi  $g6,1
  wait   eq,$g6
  calla  $r1,L.f_output_first
  copyi  $g6,1
  addi   $r2,$r2,0x10
  wait   eq,$g6
  calla  $r1,L.f_output_second
  ja     always,$r0,L.output_runtime_halt
L.output_runtime_done:
L.output_runtime_halt:
  copyui $g15,0x4000
L.output_loop_to_death:
  ja     always,$r1,L.output_loop_to_death
# task-table L.first_output_table
# task-table L.second_output_table
"""
    assert VERIFY.verify_output_handshake(text) == 2


def test_pointer_output_requires_teacher_halt_contract() -> None:
    text = """L.output_runtime_start:
  copyi  $g6,1
  wait   eq,$g6
  calla  $r1,L.f_output_first
L.output_runtime_done:
"""
    with pytest.raises(ValueError, match="missing teacher halt branch"):
        VERIFY.verify_output_handshake(text)


def test_stable_output_rejects_teacher_halt_contract() -> None:
    text = """L.output_runtime_start:
  copyi  $r2,L.layer1_output_table
  calla  $r1,L.f_output_first
  copyi  $g6,1
L.output_runtime_done:
L.layer1_output_table:
L.output_runtime_halt:
  copyui $g15,0x4000
"""
    with pytest.raises(ValueError, match="unexpectedly emits teacher halt"):
        VERIFY.verify_output_handshake(text)


def test_assembly_rejects_colon_in_branch_label_target() -> None:
    text = """L.input_runtime_start:
  ja     always,$r1,L.input_runtime_done:
L.input_runtime_done:
"""
    with pytest.raises(ValueError, match="branch target contains label terminator"):
        VERIFY.verify_assembly_syntax(text)

