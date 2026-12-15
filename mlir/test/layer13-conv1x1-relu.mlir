// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// Teacher layer13 is a 1024->256 1x1 convolution with ReLU. Its enterprise
// table ABI uses bank_8 as the input carving bank even though the generic
// channel-band heuristic would choose bank_4.
// CHECK-LABEL: func.func @layer13_conv1x1_relu
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.template_name = "conv1x1_bn_relu"
// CHECK-SAME: tensor<1x1024x16x16xf32>, tensor<256x1024x1x1xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
func.func @layer13_conv1x1_relu(
    %arg0: tensor<1x1024x16x16xf32>,
    %arg1: tensor<256x1024x1x1xf32>,
    %arg2: tensor<256xf32>) -> tensor<1x256x16x16xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer13_conv", gsnn.bias_symbol = "G.layer13_conv_bias", gsnn.weight_symbol = "G.layer13_conv_weight", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x1024x16x16xf32>, tensor<256x1024x1x1xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
  return %0 : tensor<1x256x16x16xf32>
}
