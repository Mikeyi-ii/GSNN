#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"
build_dir="${BUILD_DIR:-${root_dir}/build}"
opt="${build_dir}/tools/gsnn-opt/gsnn-opt"
filecheck="${FILECHECK:-FileCheck-22}"

cmake -G Ninja -S "${root_dir}" -B "${build_dir}" \
  -DMLIR_DIR="${MLIR_DIR:-/usr/lib/llvm-22/lib/cmake/mlir}" \
  -DLLVM_DIR="${LLVM_DIR:-/usr/lib/llvm-22/lib/cmake/llvm}" \
  -DCMAKE_C_COMPILER="${CC:-clang-22}" \
  -DCMAKE_CXX_COMPILER="${CXX:-clang++-22}"

ninja -C "${build_dir}" gsnn-opt

run_plain() {
  local test_file="$1"
  "${opt}" "${test_file}" | "${filecheck}" "${test_file}"
}

run_pass() {
  local pass="$1"
  local test_file="$2"
  "${opt}" "${pass}" "${test_file}" | "${filecheck}" "${test_file}"
}

run_plain "${root_dir}/test/fire2-conv.mlir"
run_plain "${root_dir}/test/fire2-concat.mlir"
run_pass --gsnn-plan-legacy-target "${root_dir}/test/template-descriptor-plan.mlir"
"${opt}" --gsnn-plan-legacy-target "${root_dir}/test/fire2-tile-graph.mlir" > "${build_dir}/fire2-tile-graph.target.mlir"
"${filecheck}" --check-prefix=TARGET "${root_dir}/test/fire2-tile-graph.mlir" < "${build_dir}/fire2-tile-graph.target.mlir"
"${opt}" --gsnn-fold-identity-maxpool --gsnn-plan-legacy-target "${root_dir}/test/identity-maxpool-rewrite.mlir" | "${filecheck}" "${root_dir}/test/identity-maxpool-rewrite.mlir"
run_pass --gsnn-plan-spatial-tiles "${root_dir}/test/fire2-tile-plan.mlir"
run_pass --gsnn-tile-spatial "${root_dir}/test/fire2-tile-spatial.mlir"
if "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="tile-size=16 halo=1" --gsnn-assign-layout --gsnn-lower-isa \
  "${root_dir}/test/mixed-scale-chain.mlir" \
  > "${build_dir}/mixed-scale-chain.tile16.mlir" \
  2> "${build_dir}/mixed-scale-chain.tile16.err"; then
  echo "expected tile16 mixed-scale assembly copy to be rejected" >&2
  exit 1
fi
grep -F "tensor assembly copy requires 16-byte-aligned source and destination windows" \
  "${build_dir}/mixed-scale-chain.tile16.err"
"${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="tile-size=64 halo=1" --gsnn-assign-layout --gsnn-lower-isa \
  "${root_dir}/test/mixed-scale-chain.mlir" > "${build_dir}/mixed-scale-chain.tile64.mlir"
"${filecheck}" --check-prefix=LARGE "${root_dir}/test/mixed-scale-chain.mlir" < "${build_dir}/mixed-scale-chain.tile64.mlir"
"${opt}" --gsnn-tile-spatial="halo=-1" "${root_dir}/test/fire2-tile-spatial.mlir" > "${build_dir}/fire2-tile-spatial-auto-halo.mlir"
grep -q "gsnn.core_h = 16 : i64" "${build_dir}/fire2-tile-spatial-auto-halo.mlir"
grep -q "gsnn.core_w = 16 : i64" "${build_dir}/fire2-tile-spatial-auto-halo.mlir"

"${opt}" --gsnn-tile-spatial="halo=2" "${root_dir}/test/two-3x3-chain-halo.mlir" > "${build_dir}/two-3x3-chain-halo2.mlir"
grep -q "gsnn.core_h = 12 : i64" "${build_dir}/two-3x3-chain-halo2.mlir"

"${opt}" --gsnn-tile-spatial="halo=-1" "${root_dir}/test/two-3x3-chain-halo.mlir" > "${build_dir}/two-3x3-chain-auto-halo.mlir"
grep -q "gsnn.core_h = 12 : i64" "${build_dir}/two-3x3-chain-auto-halo.mlir"
grep -q "gsnn.tile_index = 13 : i64" "${build_dir}/two-3x3-chain-auto-halo.mlir"

"${opt}" --gsnn-tile-spatial="halo=-1" --gsnn-assign-layout "${root_dir}/test/shared-input-branch.mlir" > "${build_dir}/shared-input-branch.layout.mlir"
"${filecheck}" "${root_dir}/test/shared-input-branch.mlir" < "${build_dir}/shared-input-branch.layout.mlir"

if "${opt}" --gsnn-tile-spatial "${root_dir}/test/two-3x3-chain-halo.mlir" > "${build_dir}/two-3x3-chain-halo1.mlir" 2> "${build_dir}/two-3x3-chain-halo1.err"; then
  echo "expected halo=1 two-3x3 chain to be rejected" >&2
  exit 1
fi
grep -F "required halo=2" "${build_dir}/two-3x3-chain-halo1.err"
run_pass --gsnn-tile-spatial "${root_dir}/test/fire2-tile-graph.mlir"
"${opt}" --gsnn-tile-spatial --gsnn-assign-layout "${root_dir}/test/fire2-tile-graph.mlir" > "${build_dir}/fire2-tile-graph.layout.mlir"
"${filecheck}" --check-prefix=LAYOUT "${root_dir}/test/fire2-tile-graph.mlir" < "${build_dir}/fire2-tile-graph.layout.mlir"
"${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout \
  "${root_dir}/test/full-slice-alias.mlir" > "${build_dir}/full-slice-alias.layout.mlir"
"${filecheck}" --check-prefix=ALIAS "${root_dir}/test/full-slice-alias.mlir" < "${build_dir}/full-slice-alias.layout.mlir"
"${opt}" --gsnn-plan-legacy-target --gsnn-assign-layout --gsnn-lower-isa \
  "${root_dir}/test/partial-patch-copy.mlir" > "${build_dir}/partial-patch-copy.mlir"
"${filecheck}" "${root_dir}/test/partial-patch-copy.mlir" < "${build_dir}/partial-patch-copy.mlir"

if "${opt}" --gsnn-plan-legacy-target --gsnn-assign-layout --gsnn-lower-isa \
  --gsnn-emit-assembly="output=${build_dir}/partial-patch-requires-copy.s resource-dir=${GSNN_RESOURCE_DIR}" \
  "${root_dir}/test/partial-patch-requires-copy.mlir" \
  > "${build_dir}/partial-patch-requires-copy.mlir" \
  2> "${build_dir}/partial-patch-requires-copy.err"; then
  echo "expected unaligned partial producer patch to be rejected" >&2
  exit 1
fi
grep -F "patch copy source must be 16-byte aligned after x offset" \
  "${build_dir}/partial-patch-requires-copy.err"

if "${opt}" --gsnn-plan-legacy-target --gsnn-assign-layout --gsnn-lower-isa \
  --gsnn-emit-assembly="output=${build_dir}/partial-patch-copy-invalid-row.s resource-dir=${GSNN_RESOURCE_DIR}" \
  "${root_dir}/test/partial-patch-copy-invalid-row.mlir" \
  > "${build_dir}/partial-patch-copy-invalid-row.mlir" \
  2> "${build_dir}/partial-patch-copy-invalid-row.err"; then
  echo "expected non-16-byte patch row to be rejected" >&2
  exit 1
fi
grep -F "patch copy requires positive NCHW dimensions and 16-byte-aligned source/destination geometry" \
  "${build_dir}/partial-patch-copy-invalid-row.err"
"${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout \
  "${root_dir}/test/constant-region-layout.mlir" > "${build_dir}/constant-region-layout.mlir"
"${filecheck}" --check-prefix=LAYOUT "${root_dir}/test/constant-region-layout.mlir" < "${build_dir}/constant-region-layout.mlir"
python3 "${root_dir}/scripts/verify_tiled_layout.py" "${build_dir}/fire2-tile-graph.layout.mlir"
"${opt}" --gsnn-tile-spatial --gsnn-assign-layout --gsnn-lower-isa "${root_dir}/test/fire2-tile-graph.mlir" > "${build_dir}/fire2-tile-graph.isa.mlir"
"${filecheck}" --check-prefix=ISA "${root_dir}/test/fire2-tile-graph.mlir" < "${build_dir}/fire2-tile-graph.isa.mlir"
python3 "${root_dir}/scripts/verify_isa_lowering.py" "${build_dir}/fire2-tile-graph.isa.mlir"

"${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
  "${root_dir}/test/layer22-conv1x1-bias.mlir" > "${build_dir}/layer22-conv1x1-bias.isa.mlir"
"${filecheck}" "${root_dir}/test/layer22-conv1x1-bias.mlir" < "${build_dir}/layer22-conv1x1-bias.isa.mlir"

if [[ -n "${GSNN_RESOURCE_DIR:-}" ]]; then
  for conv1x1_case in layer13-conv1x1-relu layer15-conv1x1-bias; do
    "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
      --gsnn-emit-assembly="output=${build_dir}/${conv1x1_case}.s resource-dir=${GSNN_RESOURCE_DIR}" \
      "${root_dir}/test/${conv1x1_case}.mlir" > "${build_dir}/${conv1x1_case}.pipeline.mlir"
  done
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer22-conv1x1-bias.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer22-conv1x1-bias.mlir" > "${build_dir}/layer22-conv1x1-bias.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_conv1x1_table_abi.py" \
    "${build_dir}/layer13-conv1x1-relu.s" layer13_conv_spatial_tile_00 bank_8 31
  python3 "${root_dir}/scripts/verify_conv1x1_table_abi.py" \
    "${build_dir}/layer15-conv1x1-bias.s" layer15_conv_spatial_tile_00 bank_8 30
  python3 "${root_dir}/scripts/verify_conv1x1_table_abi.py" \
    "${build_dir}/layer22-conv1x1-bias.s" layer22_conv_spatial_tile_00 bank_1 30

  # Real tensor assembly chains must emit explicit patch copies. Reusing the
  # same source tensor at two destination offsets also verifies that task
  # symbols include both ends of the copy contract.
  for assembly_copy_case in assembly-copy assembly-copy-same-source; do
    copy_pipeline="${build_dir}/${assembly_copy_case}.pipeline.mlir"
    copy_assembly="${build_dir}/${assembly_copy_case}.s"
    "${opt}" --gsnn-plan-legacy-target --gsnn-assign-layout --gsnn-lower-isa \
      --gsnn-emit-assembly="output=${copy_assembly} resource-dir=${GSNN_RESOURCE_DIR}" \
      "${root_dir}/test/${assembly_copy_case}.mlir" > "${copy_pipeline}"
    test "$(grep -c 'gsnnisa.patch_copy' "${copy_pipeline}")" -eq 2
    grep -q 'L.f_patch_copy_dest_output_be' "${copy_assembly}"
    grep -oE '^L\.[^:]*patch_copy[^:]*_input_table:' "${copy_assembly}" > "${copy_assembly}.input_labels"
    test "$(wc -l < "${copy_assembly}.input_labels")" -eq 16
    test "$(sort -u "${copy_assembly}.input_labels" | wc -l)" -eq 16
  done
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv3x3-bias.mlir" > "${build_dir}/conv3x3-bias.isa.mlir"
  "${filecheck}" "${root_dir}/test/conv3x3-bias.mlir" < "${build_dir}/conv3x3-bias.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-bias.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/conv3x3-bias.mlir" > "${build_dir}/conv3x3-bias.pipeline.mlir"
  grep -F "# resource: post_main_none.s" "${build_dir}/conv3x3-bias.s"
  if grep -F "# resource: post_main_relu.s" "${build_dir}/conv3x3-bias.s"; then
    echo "3x3 bias-only conv unexpectedly used the ReLU post resource" >&2
    exit 1
  fi

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/layer10-maxpool.mlir" > "${build_dir}/layer10-maxpool.isa.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/layer10-maxpool.mlir" < "${build_dir}/layer10-maxpool.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv3x3-pool-fused.mlir" > "${build_dir}/conv3x3-pool-fused.isa.mlir"
  "${filecheck}" --implicit-check-not="gsnnisa.pool" "${root_dir}/test/conv3x3-pool-fused.mlir" < "${build_dir}/conv3x3-pool-fused.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-pool-fused.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/conv3x3-pool-fused.mlir" > "${build_dir}/conv3x3-pool-fused.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_conv3x3_pool_fused_assembly.py" \
    "${build_dir}/conv3x3-pool-fused.pipeline.mlir" "${build_dir}/conv3x3-pool-fused.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-pool-fused-small-spatial.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/conv3x3-pool-fused-small-spatial.mlir" > "${build_dir}/conv3x3-pool-fused-small-spatial.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_conv3x3_pool_fused_small_spatial_assembly.py" \
    "${build_dir}/conv3x3-pool-fused-small-spatial.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv3x3-pool-fused-multitile.mlir" > "${build_dir}/conv3x3-pool-fused-multitile.isa.mlir"
  "${filecheck}" --implicit-check-not="gsnnisa.pool" "${root_dir}/test/conv3x3-pool-fused-multitile.mlir" < "${build_dir}/conv3x3-pool-fused-multitile.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv3x3-pool-fused-first.mlir" > "${build_dir}/conv3x3-pool-fused-first.isa.mlir"
  "${filecheck}" --implicit-check-not="gsnnisa.pool" "${root_dir}/test/conv3x3-pool-fused-first.mlir" < "${build_dir}/conv3x3-pool-fused-first.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-pool-fused-first.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/conv3x3-pool-fused-first.mlir" > "${build_dir}/conv3x3-pool-fused-first.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_conv3x3_pool_fused_first_assembly.py" \
    "${build_dir}/conv3x3-pool-fused-first.pipeline.mlir" "${build_dir}/conv3x3-pool-fused-first.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-pool-fused-first.teacher-style.s resource-dir=${GSNN_RESOURCE_DIR} teacher-runtime-style=true" \
    "${root_dir}/test/conv3x3-pool-fused-first.mlir" > "${build_dir}/conv3x3-pool-fused-first.teacher-style.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_runtime_startup_contract.py" "${build_dir}/conv3x3-pool-fused-first.teacher-style.s"
  python3 "${root_dir}/scripts/verify_emitted_engine_contract.py" "${build_dir}/conv3x3-pool-fused-first.teacher-style.s"
  grep -F "# resource: output_main_conv0_s1_teacher_style.s" "${build_dir}/conv3x3-pool-fused-first.teacher-style.s"
  grep -F "L.f_end_end:" "${build_dir}/conv3x3-pool-fused-first.teacher-style.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=128" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv3x3-pool-fused-layer3.mlir" > "${build_dir}/conv3x3-pool-fused-layer3.isa.mlir"
  "${filecheck}" --implicit-check-not="gsnnisa.pool" "${root_dir}/test/conv3x3-pool-fused-layer3.mlir" < "${build_dir}/conv3x3-pool-fused-layer3.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=128" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/conv3x3-pool-fused-layer3.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/conv3x3-pool-fused-layer3.mlir" > "${build_dir}/conv3x3-pool-fused-layer3.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_conv3x3_pool_fused_layer3_assembly.py" \
    "${build_dir}/conv3x3-pool-fused-layer3.pipeline.mlir" "${build_dir}/conv3x3-pool-fused-layer3.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/conv1x1-pool-fallback.mlir" > "${build_dir}/conv1x1-pool-fallback.isa.mlir"
  "${filecheck}" "${root_dir}/test/conv1x1-pool-fallback.mlir" < "${build_dir}/conv1x1-pool-fallback.isa.mlir"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer10-maxpool.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer10-maxpool.mlir" > "${build_dir}/layer10-maxpool.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_layer10_maxpool_assembly.py" \
    "${build_dir}/layer10-maxpool.pipeline.mlir" "${build_dir}/layer10-maxpool.s"
  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/fire2-tile-graph.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/fire2-tile-graph.mlir" > "${build_dir}/fire2-tile-graph.emit.mlir"
  python3 "${root_dir}/scripts/verify_assembly_emitter.py" "${build_dir}/fire2-tile-graph.s" \
    --lowered-mlir "${build_dir}/fire2-tile-graph.emit.mlir"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/nonterminal-concat-alias.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/nonterminal-concat-alias.mlir" > "${build_dir}/nonterminal-concat-alias.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_nonterminal_concat_alias.py" \
    "${build_dir}/nonterminal-concat-alias.pipeline.mlir" "${build_dir}/nonterminal-concat-alias.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/nonterminal-concat-copy-path.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/nonterminal-concat-copy-path.mlir" > "${build_dir}/nonterminal-concat-copy-path.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_nonterminal_concat_copy_path.py" \
    "${build_dir}/nonterminal-concat-copy-path.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/nonterminal-concat-duplicate-input.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/nonterminal-concat-duplicate-input.mlir" > "${build_dir}/nonterminal-concat-duplicate-input.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_duplicate_concat_copy_path.py" \
    "${build_dir}/nonterminal-concat-duplicate-input.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/three-input-concat-chain.mlir" > "${build_dir}/three-input-concat-chain.isa.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/three-input-concat-chain.mlir" < "${build_dir}/three-input-concat-chain.isa.mlir"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/three-input-concat-alias.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/three-input-concat-chain.mlir" > "${build_dir}/three-input-concat-alias.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/three-input-concat-chain.mlir" < "${build_dir}/three-input-concat-alias.pipeline.mlir"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/three-input-concat-copy-path.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/three-input-concat-copy-path.mlir" > "${build_dir}/three-input-concat-copy-path.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/three-input-concat-copy-path.mlir" < "${build_dir}/three-input-concat-copy-path.pipeline.mlir"

  python3 "${root_dir}/scripts/verify_three_input_concat_paths.py" \
    "${build_dir}/three-input-concat-alias.pipeline.mlir" "${build_dir}/three-input-concat-alias.s" \
    "${build_dir}/three-input-concat-copy-path.pipeline.mlir" "${build_dir}/three-input-concat-copy-path.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/concat-alias-multiconsumer.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/concat-alias-multiconsumer.mlir" > "${build_dir}/concat-alias-multiconsumer.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/concat-alias-multiconsumer.mlir" < "${build_dir}/concat-alias-multiconsumer.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_concat_alias_multiconsumer.py" \
    "${build_dir}/concat-alias-multiconsumer.pipeline.mlir" "${build_dir}/concat-alias-multiconsumer.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer19-concat-shape-alias.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer19-concat-shape-alias.mlir" > "${build_dir}/layer19-concat-shape-alias.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/layer19-concat-shape-alias.mlir" < "${build_dir}/layer19-concat-shape-alias.pipeline.mlir"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer19-concat-shape-copy-path.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer19-concat-shape-copy-path.mlir" > "${build_dir}/layer19-concat-shape-copy-path.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/layer19-concat-shape-copy-path.mlir" < "${build_dir}/layer19-concat-shape-copy-path.pipeline.mlir"

  python3 "${root_dir}/scripts/verify_layer19_concat_shape.py" \
    "${build_dir}/layer19-concat-shape-alias.pipeline.mlir" "${build_dir}/layer19-concat-shape-alias.s" \
    "${build_dir}/layer19-concat-shape-copy-path.pipeline.mlir" "${build_dir}/layer19-concat-shape-copy-path.s"

  "${opt}" --gsnn-fuse-nearest-upsample \
    "${root_dir}/test/layer19-fused-upsample-concat.mlir" > "${build_dir}/layer19-fused-upsample-concat.fuse.mlir"
  "${filecheck}" --check-prefix=FUSE "${root_dir}/test/layer19-fused-upsample-concat.mlir" < "${build_dir}/layer19-fused-upsample-concat.fuse.mlir"

  if "${opt}" --gsnn-plan-legacy-target "${root_dir}/test/layer19-fused-upsample-concat.mlir" > "${build_dir}/layer19-fused-upsample-without-fuse.mlir" 2> "${build_dir}/layer19-fused-upsample-without-fuse.err"; then
    echo "expected resize_nearest_2x without fusion to be rejected" >&2
    exit 1
  fi
  grep -F "requires --gsnn-fuse-nearest-upsample" "${build_dir}/layer19-fused-upsample-without-fuse.err"

  "${opt}" --gsnn-fuse-nearest-upsample --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer19-fused-upsample-concat.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer19-fused-upsample-concat.mlir" > "${build_dir}/layer19-fused-upsample-concat.pipeline.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/layer19-fused-upsample-concat.mlir" < "${build_dir}/layer19-fused-upsample-concat.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_layer19_fused_upsample.py" \
    "${build_dir}/layer19-fused-upsample-concat.pipeline.mlir" "${build_dir}/layer19-fused-upsample-concat.s"

  python3 "${root_dir}/scripts/verify_runtime_startup_contract.py" \
    "${build_dir}/layer19-fused-upsample-concat.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    "${root_dir}/test/layer21-conv-contract.mlir" > "${build_dir}/layer21-conv-contract.isa.mlir"
  "${filecheck}" --check-prefix=ISA "${root_dir}/test/layer21-conv-contract.mlir" < "${build_dir}/layer21-conv-contract.isa.mlir"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer21-conv-contract.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/layer21-conv-contract.mlir" > "${build_dir}/layer21-conv-contract.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_layer21_conv_contract.py" "${build_dir}/layer21-conv-contract.s"

  "${opt}" --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa \
    --gsnn-emit-assembly="output=${build_dir}/layer21-conv-contract.teacher-style.s resource-dir=${GSNN_RESOURCE_DIR} teacher-runtime-style=true" \
    "${root_dir}/test/layer21-conv-contract.mlir" > "${build_dir}/layer21-conv-contract.teacher-style.pipeline.mlir"
  python3 "${root_dir}/scripts/verify_runtime_startup_contract.py" "${build_dir}/layer21-conv-contract.teacher-style.s"
  python3 "${root_dir}/scripts/verify_emitted_engine_contract.py" "${build_dir}/layer21-conv-contract.teacher-style.s"

  # The explicit descriptor, not tensor shape heuristics, must select the
  # template ABI and its four engine tables.
  "${opt}" --gsnn-emit-assembly="output=${build_dir}/template-descriptor-emission.s resource-dir=${GSNN_RESOURCE_DIR}" \
    "${root_dir}/test/template-descriptor-emission.mlir" > /dev/null
  grep -F "# resource: i_wv_glb_1bank_d_w_K3x3_b.s" "${build_dir}/template-descriptor-emission.s"
  grep -F "# resource: f_glb_ps_K3x3_wv_s1_b.s" "${build_dir}/template-descriptor-emission.s"
  grep -F 'calla  $r1,L.f_input_wv_glb_1bank_d_w_K3x3_b_be' "${build_dir}/template-descriptor-emission.s"
  if grep -F "# resource: i_pp_d_w_b.s" "${build_dir}/template-descriptor-emission.s"; then
    echo "descriptor-driven wide conv unexpectedly used the generic input resource" >&2
    exit 1
  fi

  for assembly in \
    "${build_dir}/conv3x3-pool-fused-first.s" \
    "${build_dir}/conv3x3-pool-fused-layer3.s" \
    "${build_dir}/conv3x3-pool-fused.s" \
    "${build_dir}/layer10-maxpool.s" \
    "${build_dir}/nonterminal-concat-copy-path.s" \
    "${build_dir}/layer19-fused-upsample-concat.s"; do
    python3 "${root_dir}/scripts/verify_emitted_engine_contract.py" "$assembly"
  done

  python3 - "${build_dir}/conv3x3-pool-fused-first.s" "${build_dir}/bad-engine-contract.s" <<'PY'
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text(encoding="utf-8")
marker = "_filter_table:\n"
start = source.index(marker) + len(marker)
end = source.index(".balign", start)
block = source[start:end]
lines = block.splitlines(keepends=True)
seen = 0
for index, line in enumerate(lines):
    if line.lstrip().startswith(".word "):
        seen += 1
        if seen == 2:
            indent = line[: len(line) - len(line.lstrip())]
            lines[index] = f"{indent}.word 999\n"
            break
if seen < 2:
    raise SystemExit("cannot mutate filter out_channels")
Path(sys.argv[2]).write_text(
    source[:start] + "".join(lines) + source[end:], encoding="utf-8"
)
PY
  if python3 "${root_dir}/scripts/verify_emitted_engine_contract.py" \
    "${build_dir}/bad-engine-contract.s" > "${build_dir}/bad-engine-contract.log" 2>&1; then
    echo "engine contract verifier accepted a mutated filter table" >&2
    exit 1
  fi
  grep -F "filter.out_channels=" "${build_dir}/bad-engine-contract.log"
fi
