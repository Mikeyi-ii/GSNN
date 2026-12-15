#!/usr/bin/env python3
"""Deterministic local claim checks for the F007 GSNN CVPR 2026 paper.

This is a local pre-audit helper, not a substitute for ARIS's fresh cross-model
paper-claim-audit. It checks that the paper's displayed numbers and truncated
hashes reconcile to the frozen paper_metrics.json and evidence_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"
METRICS = json.loads((RESULTS / "paper_metrics.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((RESULTS / "evidence_manifest.json").read_text(encoding="utf-8"))

checks: list[dict[str, str]] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add(name: str, ok: bool, detail: str) -> None:
    checks.append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def tex_text() -> str:
    parts = [p.read_text(encoding="utf-8") for p in [PAPER / "main.tex", *sorted(PAPER.glob("sec/*.tex"))]]
    return "\n".join(parts)


def norm(text: str) -> str:
    """Normalize commas in numbers and simple LaTeX whitespace for substring checks."""
    text = text.replace("{,}", ",")
    return re.sub(r"(?<=\d),(?=\d)", "", text)


text = tex_text()
ntext = norm(text)
m = METRICS

# Model/manifest invariants.
model = m["model"]
add("model_blocks", f"{model['blocks']} fused blocks" in text, f"expected {model['blocks']}")
add("model_conv", "13 conv" in text, "expected 13 conv")
add("model_pool", "6 pool" in text, "expected 6 pool")
add("model_upsample", "1 upsample" in text, "expected 1 upsample")
add("model_concat", "1 concat" in text, "expected 1 concat")
add("mlir_ops", f"{model['mlir_total_ops']} GSNN tensor operations" in text, f"expected {model['mlir_total_ops']}")
add("mlir_conv_ops", f"{model['mlir_op_counts']['conv2d']} \\texttt{{gsnn.conv2d}}" in text, "expected 13 conv2d")
add("mlir_pool_ops", f"{model['mlir_op_counts']['maxpool2d']} \\texttt{{gsnn.maxpool2d}}" in text, "expected 7 maxpool2d")
add("mlir_resize_ops", f"{model['mlir_op_counts']['resize_nearest_2x']} \\texttt{{gsnn.resize\\_nearest\\_2x}}" in text, "expected 1 resize")
add("mlir_concat_ops", f"{model['mlir_op_counts']['concat']} \\texttt{{gsnn.concat}}" in text, "expected 1 concat")
add("onnx_zero", f"{model['onnx_op_count']} ONNX" in text, "expected 0 ONNX")
add("mlir_size", f"{model['mlir_size_bytes']:,}" in text or norm(text).find(str(model['mlir_size_bytes'])) >= 0, "MLIR size")
add("output_l15", "1\\times18\\times8\\times8" in text, "layer15 shape")
add("output_l22", "1\\times18\\times16\\times16" in text, "layer22 shape")

# Compile pipeline.
cp = m["compile_pipeline"]
stable = cp["stable_artifact"]
fixed = cp["fixed_abi_artifact"]
add("stable_size", str(stable["gnx_size_bytes"]) in ntext, "stable GNX size")
add("stable_sections", f"{stable['sections']}-section" in text, "stable sections")
add("fixed_size", str(fixed["gnx_size_bytes"]) in ntext, "fixed ABI size")
add("fixed_sections", f"{fixed['sections']}-section" in text, "fixed sections")
add("fixed_diff", str(fixed["diff_bytes"]) in ntext, "fixed ABI diff bytes")
add("fixed_first_diff", str(fixed["first_diff_offset"]) in ntext, "fixed ABI first diff offset")
add("fixed_sections_same", f"{fixed['payload_sections_same']}/{fixed['sections']} sections" in text, "same sections ratio")
add("fixed_symbols", f"{fixed['symbol_tables_exact']}/{fixed['symbol_tables_exact']} symbols" in text, "symbol tables")
stage_sizes = [s["size_bytes"] for s in cp["stages"]]
add("stage_range", f"{min(stage_sizes):,}--{max(stage_sizes):,}" in text, "stage size range")

# Tile capacity.
tc = m["tile_capacity"]
add("capacity_limit", str(tc["limit_words"]) in ntext, "4096-word limit")
expected_tiles = {
    16: (3060, 6823, 1479, 1837),
    32: (1165, 2654, 721, 700),
    64: (765, 1774, 561, 460),
    128: (645, 1510, 513, 388),
    256: (605, 1422, 497, 364),
}
for tile, vals in expected_tiles.items():
    key = f"tile{tile}"
    got = tuple(tc["tiles"][key][k] for k in ("input", "filter", "post", "output"))
    add(f"tile_{tile}_metrics", got == vals, f"metrics {got}")
    row = rf"{tile}\s*&\s*{vals[0]:,}\s*&\s*(?:\\textbf\{{{vals[1]:,}\}}|{vals[1]:,})\s*&\s*{vals[2]:,}\s*&\s*{vals[3]:,}"
    add(f"tile_{tile}_paper", re.search(row, text) is not None, f"paper row for tile{tile}")

# Simulator exactness and separate layer1 trace.
sim = m["simulator"]
add("sim_cycles", sim["cycles"] == 100000000 and "100M" in text, "100M cycles")
add("sim_rc", "SIM\\_RC=0" in text, "simulator RC=0")
add("sim_status", "OVERALL\\_STATUS=PASS" in text, "simulator PASS")
for chk in sim["checks"]:
    label = chk["layer"].replace("layer", "Layer")
    exact_c = f"{chk['exact_halfwords']:,}/{chk['total_halfwords']:,}"
    add(f"sim_{chk['layer']}", exact_c in text and chk["mismatches"] == 0 and chk["bit_exact"], exact_c)
add("sim_total", sum(c["exact_halfwords"] for c in sim["checks"]) == 71296 and "71,296" in text, "71,296 total stable halfwords")
l1 = m["simulator_layer1_trace"]
add("l1_trace_exact", f"{l1['exact_halfwords']:,}/{l1['total_halfwords']:,}" in text, "layer1 trace exact")
add("l1_trace_bytes", str(l1["expected_bytes"]) in ntext, "layer1 trace binary bytes")
add("l1_trace_mismatch", l1["mismatches"] == 0 and l1["bit_exact"], "layer1 trace bit exact")
add("l1_trace_separate", "do not merge" in text.lower() or "not merge" in text.lower(), "layer1 trace kept separate")
add("layer3_boundary", "39,933/131,072" in text, "later divergence at layer3")

# Contract evidence.
ct = m["contracts"]
add("alias_address", ct["full_slice_alias"]["producer_address"] in text, "full-slice address")
add("partial_reject_msg", ct["partial_patch_rejection"]["message"] in text, "partial reject message")
add("partial_rcs", "OPT\\_RC=1" in text and "OPT\\_RC=0" in text, "alias/reject RCs")
for item in ct["partial_copy_exact"]:
    add(f"partial_{item['name']}", f"{item['exact_halfwords']:,}/{item['total_halfwords']:,}" in text and item["mismatches"] == 0, item["name"])
lv = ct["activation_liveness"]
add("liveness_symbols", str(lv["activation_symbols"]) in ntext, "14 symbols")
add("liveness_reads", str(lv["reads"]) in ntext, "15 reads")
add("liveness_bytes", f"{lv['covered_read_bytes']:,}" in text, "1,998,848 bytes")
add("liveness_zero", lv["uninitialized_read_bytes"] == 0 and "0 uninitialized" in text, "0 uninitialized")
ec = ct["engine_contracts"]
add("engine_contracts", all(ec[k] == 38 for k in ("engine_contract_tasks", "input_handshake_tasks", "output_handshake_tasks")) and "38 engine" in text, "38 engine/input/output checks")

# Fresh pytest.
pt = m["verification"]["pytest"]
add("pytest", pt["rc"] == 0 and pt["passed"] == 163 and pt["skipped"] == 1 and "163 passed" in text and "1 opt-in slow test skipped" in text, "163 passed/1 skipped")
add("pytest_duration", "64.67" in text, "64.67 seconds")
add("pytest_slow_size", "455 MB" in text, "455 MB opt-in slow test")

# RTL boundary.
rtl = m["rtl_boundary"]
add("l15_rtl", f"{rtl['single_op_l15']['expected']}/{rtl['single_op_l15']['expected']}" in text and "layer15 144/144" in text, "layer15 144/144")
add("l22_rtl", f"{rtl['single_op_l22']['expected']}/{rtl['single_op_l22']['expected']}" in text and "layer22 576/576" in text, "layer22 576/576")
add("a60000_rtl", f"{rtl['single_op_l22_a60000']['head0_matched']}/{rtl['single_op_l22_a60000']['head0_expected']}" in text and "A60000 head0 576/576" in text, "A60000 head0 576/576")
fc = rtl["full_capstone"]
add("capstone_boundary", f"head0 {fc['head0_matched']}/{fc['head0_expected']}" in text and f"head1 {fc['head1_matched']}/{fc['head1_expected']}" in text, "capstone head0/head1 boundary")
ch = rtl["chain_layer21_layer22_3ms"]
add("chain_boundary", f"{ch['head0_matched']}/{ch['head0_expected']}" in text and f"{ch['head0_mismatched']} mismatches" in text and f"36" in text, "chain 540/576, 36 mismatches")
pa = rtl["partial_layer21_a60000"]
pr = rtl["partial_layer21_row1"]
add("partial_a60000", f"{pa['observed']}/{pa['expected_total']}" in text, "partial A60000 768/8192")
add("partial_row1", f"{pr['observed']}/{pr['expected_total']}" in text, "partial row1 48/512")
add("board_not_verified", rtl["board"]["status"] == "NOT_VERIFIED" and "not started" in text.lower() and "NOT\\_VERIFIED" in text, "board unverified")

# Full hashes available for truncated-hash validation.
full_hashes: set[str] = set()
def gather(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            gather(v)
    elif isinstance(obj, list):
        for v in obj:
            gather(v)
    elif isinstance(obj, str) and re.fullmatch(r"[0-9A-Fa-f]{64}", obj):
        full_hashes.add(obj.upper())

gather(METRICS)
gather(MANIFEST)
for role in ("stable-candidate", "fixed-abi-candidate", "gsnn-mlir", "official-simulator-log"):
    pass
truncated = re.findall(r"\\texttt\{([0-9A-Fa-f]{4,})\.\.\.([0-9A-Fa-f]{4,})\}", text)
add("truncated_hashes_present", len(truncated) >= 10, f"found {len(truncated)} truncated hashes")
for prefix, suffix in truncated:
    p = prefix.upper()
    q = suffix.upper()
    ok = any(h.startswith(p) and h.endswith(q) for h in full_hashes)
    add(f"hash_{p}_{q}", ok, f"{prefix}...{suffix}")

# Forbidden overclaim phrases: the paper must not promote open hardware/board results.
lower = text.lower()
for forbidden in (
    "full-network rtl/tb passes",
    "full-network rtl/tb passed",
    "physical fpga board passes",
    "physical fpga board passed",
    "board validation passed",
    "board validation passes",
):
    add(f"forbidden_{forbidden.replace(' ', '_')}", forbidden not in lower, forbidden)

# Paper citations must be closed: every cited key in bib and every bib key cited.
bib = (PAPER / "references.bib").read_text(encoding="utf-8")
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
citekeys: set[str] = set()
for group in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", text):
    citekeys.update(k.strip() for k in group.split(",") if k.strip())
add("citations_closed", citekeys == bibkeys, f"cited={len(citekeys)} bib={len(bibkeys)}")

report = {
    "schema_version": "f007.gsnn.local_claim_check.v1",
    "paper_dir": str(PAPER),
    "metrics_sha256": sha256(RESULTS / "paper_metrics.json"),
    "manifest_sha256": sha256(RESULTS / "evidence_manifest.json"),
    "checks_total": len(checks),
    "checks_failed": sum(1 for c in checks if c["status"] != "PASS"),
    "verdict": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
    "checks": checks,
}
out = RESULTS / "PAPER_CLAIM_LOCAL_CHECK.json"
out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"LOCAL_CLAIM_CHECK={report['verdict']}")
print(f"CHECKS={report['checks_total']} FAILED={report['checks_failed']}")
print(f"OUT={out}")
if report["verdict"] != "PASS":
    raise SystemExit(1)
