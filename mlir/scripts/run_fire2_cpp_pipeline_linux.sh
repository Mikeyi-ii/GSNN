#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"

GSNN_OPT=${GSNN_OPT:-/root/gsnn_mlir_emitter_v1/build/tools/gsnn-opt/gsnn-opt}
RESOURCE_DIR=${GSNN_RESOURCE_DIR:-/root/gsnn_emit_resources}
FIRE2_MLIR=${FIRE2_MLIR:-/root/fire2.gsnn.mlir}
WEIGHTS_BUNDLE=${FIRE2_WEIGHTS_BUNDLE:-/root/fire2.weights_bundle.s}
TILED_INPUT=${FIRE2_TILED_INPUT:-/root/fire2.tiled_input.bin}
BUILD_DIR=${FIRE2_BUILD_DIR:-/root}
PREFIX=${FIRE2_OUT_PREFIX:-/root/fire2.cpp}
AS=${GSNN_AS:-${GSNN_OPT%/tools/gsnn-opt/gsnn-opt}/tools/gsnn-as/gsnn-as}
EMBED_PY=${GSNN_EMBED_PY:-/root/embed_fire2_input_linux.py}
COMPARE_PY=${GSNN_COMPARE_PY:-/root/compare_fire2_tiled_sim.py}
SIM=${GSNN_SIM:-/root/gsnn_validation/tools/bin/gsn-sim}
EXPECTED_SIM_SHA256=${FIRE2_EXPECTED_SIM_SHA256:-ec2417c7a0953bdd9e2e7b5acefe66094fcd3c9f7c22801f660e3674e9efc2ac}
PCRE=${GSNN_PCRE_DIR:-/root/gsnn_validation/work/final_rtl/pcre_x/lib/x86_64-linux-gnu}
OUTPUT_ADDR=${FIRE2_OUTPUT_ADDR:-0x8D8000}
OUTPUT_BYTES=${FIRE2_OUTPUT_BYTES:-786432}
CYCLES=${FIRE2_CYCLES:-8000000}

python3 "${root_dir}/scripts/verify_fire2_weight_bundle.py" "${WEIGHTS_BUNDLE}"

"${GSNN_OPT}" "${FIRE2_MLIR}" \
  --gsnn-plan-legacy-target \
  --gsnn-tile-spatial="halo=-1" \
  --gsnn-assign-layout \
  --gsnn-lower-isa \
  --gsnn-emit-assembly="output=${PREFIX}.runtime.s resource-dir=${RESOURCE_DIR}" \
  > "${PREFIX}.pipeline.mlir"

python3 "${root_dir}/scripts/verify_assembly_emitter.py" "${PREFIX}.runtime.s" \
  --lowered-mlir "${PREFIX}.pipeline.mlir"
cat "${WEIGHTS_BUNDLE}" "${PREFIX}.runtime.s" > "${PREFIX}.full.s"
if [[ ! -x "${AS}" ]]; then
  echo "C++ assembler not found or not executable: ${AS}" >&2
  exit 2
fi
"${AS}" -o "${PREFIX}.runtime.gnx" "${PREFIX}.full.s"
python3 "${EMBED_PY}" \
  "${PREFIX}.runtime.gnx" "${TILED_INPUT}" "${PREFIX}.embedded.gnx" \
  --input-address 0xA00000

export LD_LIBRARY_PATH="${PCRE}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
rm -f "${PREFIX}.sim.out" "${PREFIX}.sim.log"
set +e
"${SIM}" -w 0 -c "${CYCLES}" \
  --scramble-memory=0xdeadbeeffeedb00f \
  -m 0,0xC00000 \
  --dump-half "${PREFIX}.sim.out,${OUTPUT_ADDR},${OUTPUT_BYTES}" \
  "${PREFIX}.embedded.gnx" > "${PREFIX}.sim.log" 2>&1
SIM_RC=$?
set -e

ACTUAL_SHA256=$(sha256sum "${PREFIX}.sim.out" | awk '{print $1}')
echo "sim_rc=${SIM_RC}"
echo "sim_sha256=${ACTUAL_SHA256}"
if [[ "${SIM_RC}" -ne 0 ]]; then
  echo "simulator failed with rc=${SIM_RC}" >&2
  tail -30 "${PREFIX}.sim.log" >&2
  exit 1
fi
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SIM_SHA256}" ]]; then
  echo "sim output mismatch: actual=${ACTUAL_SHA256} expected=${EXPECTED_SIM_SHA256}" >&2
  exit 1
fi

set +e
python3 "${COMPARE_PY}" \
  --build-dir "${BUILD_DIR}" \
  --actual "${PREFIX}.sim.out" \
  --expected "${BUILD_DIR}/fire2.expected.bin"
GOLDEN_COMPARE_RC=$?
set -e
echo "golden_allclose_rc=${GOLDEN_COMPARE_RC} (expected 1 for the known FP16 hardware-vs-golden delta)"
echo "artifacts=${PREFIX}.runtime.s,${PREFIX}.runtime.gnx,${PREFIX}.embedded.gnx,${PREFIX}.sim.out"
