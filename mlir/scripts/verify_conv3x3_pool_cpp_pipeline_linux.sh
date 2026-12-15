#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:?ROOT is required}
SOURCE=${SOURCE:?SOURCE is required}
REPO=${REPO:-/root/gsnn_mlir_emitter_v1}
OPT=${GSNN_OPT:-${REPO}/build/tools/gsnn-opt/gsnn-opt}
RESOURCE_DIR=${GSNN_RESOURCE_DIR:-/root/gsnn_emit_resources}
AS_PY=${GSNN_AS_PY:-/root/gsnn_validation/work/gsnn_loader/gsnn_loader/tools/as.py}
EMBED_PY=${GSNN_EMBED_PY:-/root/embed_fire2_input_linux.py}
SIM=${GSNN_SIM:-/root/gsnn_validation/tools/bin/gsn-sim}
if [[ -z "${TILE_SIZE:-}" ]]; then
  TILE_SIZE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tile_size"])' "$SOURCE/meta.json")
fi
if [[ -z "${HALO:-}" ]]; then
  KERNEL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("kernel", 3))' "$SOURCE/meta.json")
  HALO=$((KERNEL / 2))
fi
PCRE=${GSNN_PCRE_DIR:-/root/gsnn_validation/work/final_rtl/pcre_x/lib/x86_64-linux-gnu}

case "$ROOT" in
  /root/cpp_conv3x3_pool_*) ;;
  *)
    echo "refusing unsafe ROOT=$ROOT" >&2
    exit 2
    ;;
esac

rm -rf "$ROOT"
mkdir -p "$ROOT"
cp "$SOURCE"/{case.mlir,weights_bundle.s,input.bin,expected.bin,meta.json} "$ROOT"/

cd "$REPO"
"$OPT"   --gsnn-fold-identity-maxpool   --gsnn-plan-legacy-target   --gsnn-tile-spatial="halo=${HALO} tile-size=${TILE_SIZE}"   --gsnn-assign-layout   --gsnn-lower-isa   --gsnn-emit-assembly="output=${ROOT}/runtime.s resource-dir=${RESOURCE_DIR}"   "$ROOT/case.mlir" > "$ROOT/pipeline.mlir"

python3 - "$ROOT" > "$ROOT/addresses.env" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
text = (root / "pipeline.mlir").read_text(encoding="utf-8")
meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
input_match = re.search(
    r"tensor\.extract_slice[^\n]*gsnn\.address = (\d+)", text
)
conv_lines = [line for line in text.splitlines() if "gsnnisa.conv" in line]
if not conv_lines:
    raise SystemExit("cannot find a lowered gsnnisa.conv")
conv_line = conv_lines[-1]
output_match = re.search(r"gsnn\.address = (\d+)", conv_line)
if not input_match or not output_match:
    raise SystemExit("cannot determine input/output addresses from pipeline.mlir")
input_addr = int(input_match.group(1))
output_addr = int(output_match.group(1))
expected_bytes = int(meta["output_elements"]) * 2
input_bytes = int(meta["input_elements"]) * 2
required_bytes = max(
    0xC00000,
    input_addr + input_bytes,
    output_addr + expected_bytes,
    int(meta.get("bias_offset", 0)) + int(meta.get("bias_bytes", 0)),
)
print(f"INPUT_ADDR=0x{input_addr:x}")
print(f"OUTPUT_ADDR=0x{output_addr:x}")
print(f"EXPECTED_BYTES={expected_bytes}")
print(f"SIM_MEMORY_BYTES=0x{required_bytes:x}")
PY
# shellcheck disable=SC1091
source "$ROOT/addresses.env"

cat "$ROOT/weights_bundle.s" "$ROOT/runtime.s" > "$ROOT/full.s"
python3 "$AS_PY" -o "$ROOT/runtime.gnx" "$ROOT/full.s"
python3 "$EMBED_PY"   "$ROOT/runtime.gnx" "$ROOT/input.bin" "$ROOT/embedded.gnx"   --input-address "$INPUT_ADDR"

export LD_LIBRARY_PATH="${PCRE}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
set +e
"$SIM" -w 0 -c 100000000   --scramble-memory=0xdeadbeeffeedb00f   -m 0,"${SIM_MEMORY_BYTES}"   --dump-half "$ROOT/sim.out,${OUTPUT_ADDR},${EXPECTED_BYTES}"   "$ROOT/embedded.gnx" > "$ROOT/sim.log" 2>&1
SIM_RC=$?
set -e
printf 'sim_rc=%s\n' "$SIM_RC" | tee "$ROOT/sim.rc"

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
    actual[offset : offset + 2] == expected[offset : offset + 2]
    for offset in range(0, min(len(actual), len(expected)), 2)
)
mismatches = (
    sum(
        actual[offset : offset + 2] != expected[offset : offset + 2]
        for offset in range(0, len(expected), 2)
    )
    if len(actual) == len(expected)
    else "length"
)
print(f"exact_halfwords={matched}/{len(expected) // 2}")
print(f"mismatches={mismatches}")
print(f"actual_halfwords={len(actual) // 2}")
print(f"sim_rc={(root / 'sim.rc').read_text().strip().split('=', 1)[1]}")
print(f"expected_sha256={hashlib.sha256(expected).hexdigest()}")
print(f"actual_text_sha256={hashlib.sha256(actual_text).hexdigest()}")
raise SystemExit(0 if actual == expected else 1)
PY

sha256sum "$ROOT/runtime.s" "$ROOT/runtime.gnx" "$ROOT/embedded.gnx" "$ROOT/sim.out"

