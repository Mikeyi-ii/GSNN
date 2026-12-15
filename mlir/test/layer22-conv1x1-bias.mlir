// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// Layer22 is a 1x1 convolution with bias and no activation. It must select
// the legacy conv1x1_bias template, not the ReLU template.
//
// CHECK-LABEL: func.func @layer22_conv1x1_bias
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.core_h = 16 : i64
// CHECK-SAME: gsnn.core_w = 16 : i64
// CHECK-SAME: gsnn.layout_role = "output"
// CHECK-SAME: gsnn.size_bytes = 9216 : i64
// CHECK-SAME: gsnn.slot_bytes = 16384 : i64
// CHECK-SAME: gsnn.template_name = "conv1x1_bias"
// CHECK-NOT: gsnn.template_name = "conv1x1_bn_relu"
func.func @layer22_conv1x1_bias(
    %arg0: tensor<1x256x16x16xf32>,
    %arg1: tensor<18x256x1x1xf32>,
    %arg2: tensor<18xf32>) -> tensor<1x18x16x16xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer22_conv", gsnn.bias_symbol = "G.layer22_conv_bias", gsnn.weight_symbol = "G.layer22_conv_weight", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64} : tensor<1x256x16x16xf32>, tensor<18x256x1x1xf32>, tensor<18xf32> -> tensor<1x18x16x16xf32>
  return %0 : tensor<1x18x16x16xf32>
}

