// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// The three-channel 256x256 stride-2 convolution uses conv0 for the full
// stride-1 convolution, then the dedicated Post template picks the 2x2 grid.
//
// CHECK-LABEL: func.func @conv0_stride2_256
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.core_h = 128 : i64
// CHECK-SAME: gsnn.core_w = 128 : i64
// CHECK-SAME: gsnn.patch_h = 256 : i64
// CHECK-SAME: gsnn.patch_w = 256 : i64
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv0_s2_bn_relu"
// CHECK-SAME: gsnn.template_name = "conv3x3_bn_relu_s2"
func.func @conv0_stride2_256(
    %arg0: tensor<1x3x256x256xf32>,
    %arg1: tensor<16x3x3x3xf32>,
    %arg2: tensor<16xf32>) -> tensor<1x16x128x128xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "conv0_s2_direct", gsnn.bias_symbol = "G.conv0_s2_bias", gsnn.weight_symbol = "G.conv0_s2_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 2 : i64, stride_w = 2 : i64, groups = 1 : i64, relu} : tensor<1x3x256x256xf32>, tensor<16x3x3x3xf32>, tensor<16xf32> -> tensor<1x16x128x128xf32>
  return %0 : tensor<1x16x128x128xf32>
}
