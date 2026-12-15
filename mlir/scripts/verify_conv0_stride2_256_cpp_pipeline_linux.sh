#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/cpp_conv0_stride2_256_20261116}
REPO=${REPO:-/root/gsnn_mlir_emitter_v1}
OPT=${GSNN_OPT:-${REPO}/build/tools/gsnn-opt/gsnn-opt}
RESOURCE_DIR=${GSNN_RESOURCE_DIR:-/root/gsnn_emit_resources}
AS_PY=${GSNN_AS_PY:-/root/gsnn_validation/work/gsnn_loader/gsnn_loader/tools/as.py}
EMBED_PY=${GSNN_EMBED_PY:-/root/embed_fire2_input_linux.py}
SIM=${GSNN_SIM:-/root/gsnn_validation/tools/bin/gsn-sim}
PCRE=${GSNN_PCRE_DIR:-/root/gsnn_validation/work/final_rtl/pcre_x/lib/x86_64-linux-gnu}

case "$ROOT" in
  /root/cpp_conv0_stride2_256_*) ;;
  *)
    echo "refusing unsafe ROOT=$ROOT" >&2
    exit 2
    ;;
esac
rm -rf "$ROOT"
mkdir -p "$ROOT"
CASE_ARGS=(--out "$ROOT")
if [[ -n ${INPUT_MODE:-} ]]; then
  CASE_ARGS+=(--input-mode "$INPUT_MODE")
fi
if [[ -n ${INPUT_SEED:-} ]]; then
  CASE_ARGS+=(--seed "$INPUT_SEED")
fi
python3 "$REPO/mlir/scripts/make_conv0_stride2_256_case.py" "${CASE_ARGS[@]}"

cd "$REPO"
"$OPT" \
  --gsnn-plan-legacy-target \
  --gsnn-tile-spatial="halo=1 tile-size=16" \
  --gsnn-assign-layout \
  --gsnn-lower-isa \
  --gsnn-emit-assembly="output=${ROOT}/runtime.s resource-dir=${RESOURCE_DIR}" \
  "$ROOT/case.mlir" > "$ROOT/pipeline.mlir"

python3 - "$ROOT/pipeline.mlir" > "$ROOT/addresses.env" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
if "legacy.conv0_s2_bn_relu" not in text:
    raise SystemExit("conv0 stride2 descriptor was not selected")
input_line = next(line for line in text.splitlines() if "tensor.extract_slice" in line)
conv_line = next(line for line in text.splitlines() if "gsnnisa.conv" in line)
input_match = re.search(r"gsnn\.address = (\d+)", input_line)
output_match = re.search(r"gsnn\.address = (\d+)", conv_line)
if not input_match or not output_match:
    raise SystemExit("cannot determine input/output addresses from pipeline.mlir")
print(f"INPUT_ADDR=0x{int(input_match.group(1)):x}")
print(f"OUTPUT_ADDR=0x{int(output_match.group(1)):x}")
PY
# shellcheck disable=SC1091
source "$ROOT/addresses.env"

cat "$ROOT/weights_bundle.s" "$ROOT/runtime.s" > "$ROOT/full.s"
python3 "$AS_PY" -o "$ROOT/runtime.gnx" "$ROOT/full.s"
python3 "$EMBED_PY" \
  "$ROOT/runtime.gnx" "$ROOT/input.bin" "$ROOT/embedded.gnx" \
  --input-address "$INPUT_ADDR"

OUTPUT_BYTES=$(stat -c %s "$ROOT/expected.bin")
export LD_LIBRARY_PATH="${PCRE}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
"$SIM" -w 0 -c 100000000 \
  --scramble-memory=0xdeadbeeffeedb00f \
  -m 0,0xC00000 \
  --dump-half "$ROOT/sim.out,${OUTPUT_ADDR},${OUTPUT_BYTES}" \
  "$ROOT/embedded.gnx" > "$ROOT/sim.log" 2>&1

python3 - "$ROOT" <<'PY'
import hashlib
import re
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = (root / "expected.bin").read_bytes()
actual_text = (root / "sim.out").read_bytes()
codes = re.findall(rb"0x([0-9a-fA-F]{4})", actual_text)
actual = b"".join(struct.pack("<H", int(code, 16)) for code in codes)
matched = sum(
    actual[offset:offset + 2] == expected[offset:offset + 2]
    for offset in range(0, min(len(actual), len(expected)), 2)
)
mismatches = (
    sum(
        actual[offset:offset + 2] != expected[offset:offset + 2]
        for offset in range(0, len(expected), 2)
    )
    if len(actual) == len(expected)
    else "length"
)
print(f"exact_halfwords={matched}/{len(expected) // 2}")
print(f"mismatches={mismatches}")
print(f"actual_halfwords={len(actual) // 2}")
print(f"expected_sha256={hashlib.sha256(expected).hexdigest()}")
print(f"actual_text_sha256={hashlib.sha256(actual_text).hexdigest()}")
raise SystemExit(0 if actual == expected else 1)
PY

sha256sum "$ROOT/runtime.s" "$ROOT/runtime.gnx" "$ROOT/embedded.gnx" "$ROOT/sim.out"
