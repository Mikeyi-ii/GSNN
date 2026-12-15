// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=256" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --implicit-check-not="gsnnisa.pool"

// The 3-channel entry convolution uses the dedicated conv0_s1 resource family.
// Input patch stays 256x256; the fused Post stage emits the 128x128 pooled core.
//
// CHECK-LABEL: func.func @conv3x3_pool_fused_first
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.core_h = 128 : i64
// CHECK-SAME: gsnn.core_w = 128 : i64
// CHECK-SAME: gsnn.patch_h = 256 : i64
// CHECK-SAME: gsnn.patch_w = 256 : i64
// CHECK-SAME: gsnn.template_name = "conv3x3_bn_relu_pool2x2"
func.func @conv3x3_pool_fused_first(
    %arg0: tensor<1x3x256x256xf32>,
    %arg1: tensor<16x3x3x3xf32>,
    %arg2: tensor<16xf32>) -> tensor<1x16x128x128xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "first/conv", gsnn.bias_symbol = "G.first_conv_bias", gsnn.weight_symbol = "G.first_conv_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x3x256x256xf32>, tensor<16x3x3x3xf32>, tensor<16xf32> -> tensor<1x16x256x256xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "first/pool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x16x256x256xf32> -> tensor<1x16x128x128xf32>
  return %1 : tensor<1x16x128x128xf32>
}