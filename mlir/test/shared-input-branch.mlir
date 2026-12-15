// RUN: gsnn-opt --gsnn-tile-spatial="halo=1" --gsnn-assign-layout %s | FileCheck %s

// The same external input feeds two branches in one tile. The tiling pass must
// materialize one input patch per (source, tile), not one patch per branch use.
//
// CHECK-LABEL: func.func @shared_input_branch
// CHECK: %[[PATCH:.*]] = tensor.extract_slice %arg0
// CHECK-SAME: gsnn.patch_extract
// CHECK: gsnn.conv2d %[[PATCH]],
// CHECK: gsnn.conv2d %[[PATCH]],
// CHECK: gsnn.concat
func.func @shared_input_branch(
    %x: tensor<1x16x16x16xf32>,
    %w_a: tensor<16x16x1x1xf32>, %b_a: tensor<16xf32>,
    %w_b: tensor<16x16x3x3xf32>, %b_b: tensor<16xf32>)
    -> tensor<1x32x16x16xf32> {
  %a = gsnn.conv2d %x, %w_a, %b_a {gsnn.block_name = "branch_a", gsnn.weight_symbol = "G.branch_a_weight", gsnn.bias_symbol = "G.branch_a_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x16x16xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
  %b = gsnn.conv2d %x, %w_b, %b_b {gsnn.block_name = "branch_b", gsnn.weight_symbol = "G.branch_b_weight", gsnn.bias_symbol = "G.branch_b_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
  %c = gsnn.concat %a, %b {axis = 1 : i64, gsnn.block_name = "branch/concat"} : tensor<1x16x16x16xf32>, tensor<1x16x16x16xf32> -> tensor<1x32x16x16xf32>
  return %c : tensor<1x32x16x16xf32>
}
