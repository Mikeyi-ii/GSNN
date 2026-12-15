// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=128" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --implicit-check-not="gsnnisa.pool"

// The second repeated YOLO block uses the 91..128 stride-1 bank ABI:
// input bias/bank_5, filter fe/fo/ps/b = bank_8/a/6/5, post reads bank_8/a.
//
// CHECK-LABEL: func.func @conv3x3_pool_fused_layer3
// CHECK: gsnnisa.conv
// CHECK-SAME: gsnn.core_h = 64 : i64
// CHECK-SAME: gsnn.core_w = 64 : i64
// CHECK-SAME: gsnn.patch_h = 128 : i64
// CHECK-SAME: gsnn.patch_w = 128 : i64
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bn_relu_pool2x2_narrow"
// CHECK-SAME: gsnn.template_name = "conv3x3_bn_relu_pool2x2"
func.func @conv3x3_pool_fused_layer3(
    %arg0: tensor<1x16x128x128xf32>,
    %arg1: tensor<32x16x3x3xf32>,
    %arg2: tensor<32xf32>) -> tensor<1x32x64x64xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer3/conv", gsnn.bias_symbol = "G.layer3_conv_bias", gsnn.weight_symbol = "G.layer3_conv_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x128x128xf32>, tensor<32x16x3x3xf32>, tensor<32xf32> -> tensor<1x32x128x128xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "layer3/pool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x32x128x128xf32> -> tensor<1x32x64x64xf32>
  return %1 : tensor<1x32x64x64xf32>
}
