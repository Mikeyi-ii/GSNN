// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// SqueezeDet conv12 has no activation after the 3x3 convolution.
// CHECK-LABEL: func.func @conv3x3_bias
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bias"
// CHECK-SAME: gsnn.template_name = "conv3x3_bias"
func.func @conv3x3_bias(
    %x: tensor<1x32x16x16xf32>,
    %w: tensor<16x32x3x3xf32>,
    %b: tensor<16xf32>) -> tensor<1x16x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "conv3x3_bias",
    gsnn.original_block_name = "conv3x3_bias",
    gsnn.bias_symbol = "G.conv3x3_bias_bias",
    gsnn.weight_symbol = "G.conv3x3_bias_weight",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64
  } : tensor<1x32x16x16xf32>, tensor<16x32x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
  return %0 : tensor<1x16x16x16xf32>
}
