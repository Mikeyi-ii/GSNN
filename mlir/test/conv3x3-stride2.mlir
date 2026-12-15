// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// First SqueezeDet convolution shape class: 3 input channels, 16 outputs,
// 3x3 stride 2, pad 1, ReLU. This validates the descriptor before spatial
// tiling support is added for strided operators.
// CHECK-LABEL: func.func @conv3x3_relu_s2
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bn_relu_s2"
// CHECK-SAME: gsnn.template_name = "conv3x3_bn_relu_s2"
func.func @conv3x3_relu_s2(
    %x: tensor<1x3x16x16xf32>,
    %w: tensor<16x3x3x3xf32>,
    %b: tensor<16xf32>) -> tensor<1x16x8x8xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "conv3x3_relu_s2",
    gsnn.original_block_name = "conv3x3_relu_s2",
    gsnn.bias_symbol = "G.conv3x3_relu_s2_bias",
    gsnn.weight_symbol = "G.conv3x3_relu_s2_weight",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 2 : i64, stride_w = 2 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x3x16x16xf32>, tensor<16x3x3x3xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
  return %0 : tensor<1x16x8x8xf32>
}
