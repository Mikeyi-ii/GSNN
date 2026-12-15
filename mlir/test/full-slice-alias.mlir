// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout %s | FileCheck %s --check-prefix=ALIAS

// A whole-tile patch extracted from a fused conv+pool producer must alias the
// producer's output storage. A separate input allocation is only valid when a
// merge/copy task is emitted.
//
// ALIAS-LABEL: func.func @full_slice_alias
// ALIAS: %[[FIRST:.*]] = gsnn.conv2d
// ALIAS-SAME: gsnn.address = [[ADDR:[0-9]+]] : i64
// ALIAS: tensor.extract_slice {{.*}}gsnn.address = [[ADDR]] : i64
// ALIAS-SAME: gsnn.layout_role = "input"
// ALIAS-SAME: gsnn.patch_extract
// ALIAS: gsnn.conv2d
// ALIAS: return
func.func @full_slice_alias(
    %x: tensor<1x16x128x128xf32>,
    %w0: tensor<32x16x3x3xf32>, %b0: tensor<32xf32>,
    %w1: tensor<16x32x3x3xf32>, %b1: tensor<16xf32>)
    -> tensor<1x16x32x32xf32> {
  %0 = gsnn.conv2d %x, %w0, %b0 {gsnn.block_name = "alias/conv0", gsnn.weight_symbol = "G.alias_conv0_weight", gsnn.bias_symbol = "G.alias_conv0_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x128x128xf32>, tensor<32x16x3x3xf32>, tensor<32xf32> -> tensor<1x32x128x128xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "alias/pool0", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x32x128x128xf32> -> tensor<1x32x64x64xf32>
  %2 = gsnn.conv2d %1, %w1, %b1 {gsnn.block_name = "alias/conv1", gsnn.weight_symbol = "G.alias_conv1_weight", gsnn.bias_symbol = "G.alias_conv1_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x32x64x64xf32>, tensor<16x32x3x3xf32>, tensor<16xf32> -> tensor<1x16x64x64xf32>
  %3 = gsnn.maxpool2d %2 {gsnn.block_name = "alias/pool1", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x16x64x64xf32> -> tensor<1x16x32x32xf32>
  return %3 : tensor<1x16x32x32xf32>
}