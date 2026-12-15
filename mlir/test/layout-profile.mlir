// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout="input-address=4096 weight-limit=4096 arena-base=131072 alignment=32 input-slot-bytes=4096 layout-profile=%S/layout-profile.txt" %s | FileCheck %s
// CHECK-LABEL: func.func @layout_profile
// CHECK: tensor.extract_slice
// CHECK-SAME: gsnn.address = 4096 : i64
// CHECK-SAME: gsnn.layout_role = "input"
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.address = 131072 : i64
// CHECK-SAME: gsnn.layout_role = "intermediate"
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.address = 196608 : i64
// CHECK-SAME: gsnn.layout_role = "output"
func.func @layout_profile(
    %x: tensor<1x16x8x8xf32>,
    %wa: tensor<16x16x1x1xf32>, %ba: tensor<16xf32>,
    %wb: tensor<16x16x1x1xf32>, %bb: tensor<16xf32>)
    -> tensor<1x16x8x8xf32> {
  %a = gsnn.conv2d %x, %wa, %ba {
    gsnn.block_name = "conv_a",
    gsnn.original_block_name = "conv_a",
    gsnn.weight_symbol = "G.conv_a_weight",
    gsnn.bias_symbol = "G.conv_a_bias",
    kernel_h = 1 : i64, kernel_w = 1 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32>
      -> tensor<1x16x8x8xf32>
  %b = gsnn.conv2d %a, %wb, %bb {
    gsnn.block_name = "conv_b",
    gsnn.original_block_name = "conv_b",
    gsnn.weight_symbol = "G.conv_b_weight",
    gsnn.bias_symbol = "G.conv_b_bias",
    kernel_h = 1 : i64, kernel_w = 1 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32>
      -> tensor<1x16x8x8xf32>
  return %b : tensor<1x16x8x8xf32>
}
