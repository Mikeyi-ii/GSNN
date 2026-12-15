#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/root/patch_copy_destination_20261119}
REPO=${REPO:-/root/gsnn_mlir_emitter_v1}
OPT=${GSNN_OPT:-${REPO}/build/tools/gsnn-opt/gsnn-opt}
AS_PY=${GSNN_AS_PY:-/root/gsnn_validation/work/gsnn_loader/gsnn_loader/tools/as.py}
EMBED_PY=${GSNN_EMBED_PY:-/root/embed_fire2_input_linux.py}
SIM=${GSNN_SIM:-/root/gsnn_validation/tools/bin/gsn-sim}
PCRE=${GSNN_PCRE_DIR:-/root/gsnn_validation/work/final_rtl/pcre_x/lib/x86_64-linux-gnu}
MLIR=${PATCH_COPY_MLIR:-${REPO}/mlir/test/patch-copy-destination.mlir}
CYCLES=${CYCLES:-2000000}
INPUT_ADDR=${INPUT_ADDR:-0x100000}
OUTPUT_ADDR=${OUTPUT_ADDR:-0x200000}
OUTPUT_BYTES=${OUTPUT_BYTES:-2048}
EXPECTED_TASKS=${EXPECTED_TASKS:-16}

case "$ROOT" in
  /root/patch_copy_destination_*|/root/patch_copy_*) ;;
  *)
    echo "refusing unsafe ROOT=$ROOT" >&2
    exit 2
    ;;
esac

resolved_root=$(realpath -m "$ROOT")
case "$resolved_root" in
  /root/patch_copy_destination_*|/root/patch_copy_*) ;;
  *)
    echo "refusing resolved ROOT=$resolved_root" >&2
    exit 2
    ;;
esac

rm -rf "$resolved_root"
ROOT="$resolved_root"
mkdir -p "$ROOT"
cd "$REPO"

"$OPT" \
  --gsnn-emit-assembly="output=${ROOT}/runtime.s" \
  "$MLIR" > "$ROOT/pipeline.mlir"

ACTUAL_TASKS=$(awk '/^L\.patch_copy_.*_input_table:/ { count += 1 } END { print count + 0 }' "$ROOT/runtime.s")
echo "PATCH_COPY_TASKS=$ACTUAL_TASKS"
if [ "$ACTUAL_TASKS" -ne "$EXPECTED_TASKS" ]; then
  echo "expected $EXPECTED_TASKS patch-copy tasks, got $ACTUAL_TASKS" >&2
  exit 1
fi

python3 - "$ROOT" <<'PY'
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
channels = 8
height = 8
width = 16
source = []
for channel in range(channels):
    for y in range(height):
        for x in range(width):
            source.append((0x2000 + channel * 0x100 + y * 0x10 + x) & 0xFFFF)
(root / "input.bin").write_bytes(b"".join(struct.pack("<H", value) for value in source))
(root / "expected.bin").write_bytes(b"".join(struct.pack("<H", value) for value in source))
print(f"SOURCE_SHAPE=1x{channels}x{height}x{width}")
print(f"OUTPUT_SHAPE=1x{channels}x{height}x{width}")
print(f"INPUT_HALFWORDS={len(source)}")
print(f"EXPECTED_HALFWORDS={len(source)}")
PY

{
  printf '.memory\n.= 0x00000000\n.word 0x00000000\n'
  cat "$ROOT/runtime.s"
} > "$ROOT/full.s"

python3 "$AS_PY" -o "$ROOT/runtime.gnx" "$ROOT/full.s"
python3 "$EMBED_PY" \
  "$ROOT/runtime.gnx" "$ROOT/input.bin" "$ROOT/embedded.gnx" \
  --input-address "$INPUT_ADDR"

export LD_LIBRARY_PATH="${PCRE}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
set +e
"$SIM" -w 0 -c "$CYCLES" \
  --scramble-memory=0xdeadbeeffeedb00f \
  -m 0,0xC00000 \
  --dump-half "$ROOT/sim.out,$OUTPUT_ADDR,$OUTPUT_BYTES" \
  "$ROOT/embedded.gnx" > "$ROOT/sim.log" 2>&1
sim_rc=$?
set -e
echo "SIM_RC=$sim_rc"

python3 - "$ROOT" <<'PY'
import hashlib
import re
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = (root / "expected.bin").read_bytes()
actual_text = (root / "sim.out").read_bytes() if (root / "sim.out").exists() else b""
codes = re.findall(rb"0x([0-9a-fA-F]{4})", actual_text)
actual = b"".join(struct.pack("<H", int(code, 16)) for code in codes)
matched = sum(
    actual[offset:offset + 2] == expected[offset:offset + 2]
    for offset in range(0, min(len(actual), len(expected)), 2)
)
mismatches = (
    sum(actual[offset:offset + 2] != expected[offset:offset + 2]
        for offset in range(0, len(expected), 2))
    if len(actual) == len(expected)
    else "length"
)
print(f"exact_halfwords={matched}/{len(expected) // 2}")
print(f"mismatches={mismatches}")
print(f"actual_halfwords={len(actual) // 2}")
print(f"input_sha256={hashlib.sha256((root / 'input.bin').read_bytes()).hexdigest()}")
print(f"expected_sha256={hashlib.sha256(expected).hexdigest()}")
print(f"actual_text_sha256={hashlib.sha256(actual_text).hexdigest()}")
print(f"runtime_s_sha256={hashlib.sha256((root / 'runtime.s').read_bytes()).hexdigest()}")
print(f"runtime_gnx_sha256={hashlib.sha256((root / 'runtime.gnx').read_bytes()).hexdigest()}")
print(f"embedded_gnx_sha256={hashlib.sha256((root / 'embedded.gnx').read_bytes()).hexdigest()}")
raise SystemExit(0 if actual == expected else 1)
PY

tail -40 "$ROOT/sim.log"