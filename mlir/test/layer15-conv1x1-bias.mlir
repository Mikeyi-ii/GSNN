// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// Teacher layer15 is a 512->18 1x1 convolution with bias and no activation.
// The legacy ABI uses bank_8 for the 8x8 tile and encodes the narrow output
// channel counter as 0x1e.
// CHECK-LABEL: func.func @layer15_conv1x1_bias
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.template_name = "conv1x1_bias"
// CHECK-SAME: tensor<1x512x16x16xf32>, tensor<18x512x1x1xf32>, tensor<18xf32> -> tensor<1x18x16x16xf32>
func.func @layer15_conv1x1_bias(
    %arg0: tensor<1x512x16x16xf32>,
    %arg1: tensor<18x512x1x1xf32>,
    %arg2: tensor<18xf32>) -> tensor<1x18x16x16xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer15_conv", gsnn.bias_symbol = "G.layer15_conv_bias", gsnn.weight_symbol = "G.layer15_conv_weight", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64} : tensor<1x512x16x16xf32>, tensor<18x512x1x1xf32>, tensor<18xf32> -> tensor<1x18x16x16xf32>
  return %0 : tensor<1x18x16x16xf32>
}
