// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --implicit-check-not="gsnnisa.pool"

// A fused 8x8 patch has a 4x4 pooled core. The output table must still use
// the teacher's fixed eight-lane group width in slot [3].
//
// CHECK-LABEL: func.func @conv3x3_pool_fused_small_spatial
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.core_h = 4 : i64
// CHECK-SAME: gsnn.core_w = 4 : i64
// CHECK-SAME: gsnn.template_name = "conv3x3_bn_relu_pool2x2"
func.func @conv3x3_pool_fused_small_spatial(
    %arg0: tensor<1x64x8x8xf32>,
    %arg1: tensor<16x64x3x3xf32>,
    %arg2: tensor<16xf32>) -> tensor<1x16x4x4xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "fused_conv", gsnn.bias_symbol = "G.fused_conv_bias", gsnn.weight_symbol = "G.fused_conv_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x64x8x8xf32>, tensor<16x64x3x3xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "fused_pool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x16x8x8xf32> -> tensor<1x16x4x4xf32>
  return %1 : tensor<1x16x4x4xf32>
}