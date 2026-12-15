#!/usr/bin/env bash
set -euo pipefail

GSNN_OPT=${GSNN_OPT:-/root/gsnn_mlir_emitter_v1/build/tools/gsnn-opt/gsnn-opt}
GSNN_AS=${GSNN_AS:-/root/gsnn_mlir_emitter_v1/build/tools/gsnn-as/gsnn-as}
ROOT=${EXPECT_EMITTER_ROOT:-/root/f002_metadata_layout_20261118}
ISA_MLIR=${EXPECT_EMITTER_ISA_MLIR:-${ROOT}/06-isa.mlir}
RESOURCE_DIR=${GSNN_RESOURCE_DIR:-/root/gsnn_emit_resources}
EXPECT_GOLDEN_DIR=${EXPECT_EMITTER_GOLDEN_DIR:-${ROOT}/yolo256_golden_20261120}
RUNTIME_ASM=${ROOT}/runtime_with_expect.s
EMIT_OUT=${ROOT}/emit_with_expect.mlir
EMIT_ERR=${ROOT}/emit_with_expect.err
EXPECT_ONLY_ASM=${ROOT}/expect_only.s
EXPECT_ONLY_GNX=${ROOT}/expect_only.gnx

rm -f "${RUNTIME_ASM}" "${EMIT_OUT}" "${EMIT_ERR}" "${EXPECT_ONLY_ASM}" "${EXPECT_ONLY_GNX}"
set +e
"${GSNN_OPT}" "${ISA_MLIR}" \
  --gsnn-emit-assembly="output=${RUNTIME_ASM} resource-dir=${RESOURCE_DIR} expect-golden-dir=${EXPECT_GOLDEN_DIR}" \
  >"${EMIT_OUT}" 2>"${EMIT_ERR}"
EMIT_RC=$?
set -e
echo "EMIT_RC=${EMIT_RC}"
cat "${EMIT_ERR}"
if [[ "${EMIT_RC}" -ne 0 ]]; then
  exit "${EMIT_RC}"
fi
if [[ ! -s "${RUNTIME_ASM}" ]]; then
  echo "emit output is empty: ${RUNTIME_ASM}" >&2
  exit 3
fi

EXPECT_COUNT=$(grep -c '^\.expect 0x' "${RUNTIME_ASM}")
echo "EXPECT_COUNT=${EXPECT_COUNT}"
if [[ "${EXPECT_COUNT}" -ne 2 ]]; then
  echo "expected two .expect sections, got ${EXPECT_COUNT}" >&2
  exit 4
fi
grep -n '^\.expect 0x' "${RUNTIME_ASM}"
echo "RUNTIME_ASM_SIZE=$(stat -c '%s' "${RUNTIME_ASM}")"
echo "RUNTIME_ASM_SHA256=$(sha256sum "${RUNTIME_ASM}" | awk '{print $1}')"

awk '/^\.expect 0x/{emit=1} emit{print}' "${RUNTIME_ASM}" > "${EXPECT_ONLY_ASM}"
"${GSNN_AS}" -o "${EXPECT_ONLY_GNX}" "${EXPECT_ONLY_ASM}"
echo "EXPECT_ONLY_GNX_SIZE=$(stat -c '%s' "${EXPECT_ONLY_GNX}")"
echo "EXPECT_ONLY_GNX_SHA256=$(sha256sum "${EXPECT_ONLY_GNX}" | awk '{print $1}')"

FAIL_CLOSED_DIR=${ROOT}/expect_fail_closed
FAIL_CLOSED_ASM=${ROOT}/expect_fail_closed.s
FAIL_CLOSED_ERR=${ROOT}/expect_fail_closed.err
rm -rf "${FAIL_CLOSED_DIR}"
mkdir -p "${FAIL_CLOSED_DIR}"
printf 'layer15-conv.expected.bin\n' > "${FAIL_CLOSED_DIR}/expect-order.txt"
set +e
"${GSNN_OPT}" "${ISA_MLIR}" \
  --gsnn-emit-assembly="output=${FAIL_CLOSED_ASM} resource-dir=${RESOURCE_DIR} expect-golden-dir=${FAIL_CLOSED_DIR}" \
  >/dev/null 2>"${FAIL_CLOSED_ERR}"
FAIL_CLOSED_RC=$?
set -e
echo "FAIL_CLOSED_RC=${FAIL_CLOSED_RC}"
cat "${FAIL_CLOSED_ERR}"
if [[ "${FAIL_CLOSED_RC}" -eq 0 ]]; then
  echo "expected golden order mismatch must fail" >&2
  exit 5
fi
grep -F 'independent expected golden order count mismatch' "${FAIL_CLOSED_ERR}"

PYTHONPATH=/root/gsnn_mlir_emitter_v1/gsnn_loader/tools \
python3 - "${EXPECT_ONLY_GNX}" "${EXPECT_GOLDEN_DIR}" <<'PY'
import hashlib
import struct
import sys
from pathlib import Path

import bfd

gnx_path = Path(sys.argv[1])
golden_dir = Path(sys.argv[2])
with gnx_path.open("rb") as stream:
    sections = bfd.parse_gxn(stream, raw_contents=True)
expects = [section for section in sections if section["engine"] == "expect"]
if len(expects) != 2:
    raise SystemExit(f"EXPECT_SECTION_COUNT={len(expects)}")
expected_names = ["layer15-conv.expected.bin", "layer22-conv.expected.bin"]
for index, (section, name) in enumerate(zip(expects, expected_names)):
    payload = section["contents"]
    expected = (golden_dir / name).read_bytes()
    payload_sha = hashlib.sha256(payload).hexdigest()
    expected_sha = hashlib.sha256(expected).hexdigest()
    print(f"EXPECT[{index}].START=0x{section['start']:08x}")
    print(f"EXPECT[{index}].SIZE={len(payload)}")
    print(f"EXPECT[{index}].SHA256={payload_sha}")
    print(f"EXPECT[{index}].EXPECTED_SHA256={expected_sha}")
    print(f"EXPECT[{index}].EXACT={payload == expected}")
    if payload != expected:
        raise SystemExit(f"expect payload mismatch: {name}")
PY