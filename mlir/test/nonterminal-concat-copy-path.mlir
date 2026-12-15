// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA
// One concat input is also returned, so address aliasing is unsafe and the
// runtime must use the copy-task handshake path.
// ISA-LABEL: func.func @main_graph
// ISA: gsnnisa.concat
module {
  func.func @main_graph(%arg0: tensor<1x16x16x16xf32>, %arg1: tensor<16x16x1x1xf32>, %arg2: tensor<16xf32>, %arg3: tensor<16x16x3x3xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16x32x1x1xf32>, %arg6: tensor<16xf32>) -> (tensor<1x16x16x16xf32>, tensor<1x16x16x16xf32>) {
    %a_relu = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "branch_a_conv", gsnn.original_block_name = "branch_a_conv", gsnn.weight_symbol = "G.branch_a_conv_weight", gsnn.bias_symbol = "G.branch_a_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x16x16xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    %b_relu = gsnn.conv2d %arg0, %arg3, %arg4 {gsnn.block_name = "branch_b_conv", gsnn.original_block_name = "branch_b_conv", gsnn.weight_symbol = "G.branch_b_conv_weight", gsnn.bias_symbol = "G.branch_b_conv_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    %cat = gsnn.concat %a_relu, %b_relu {axis = 1 : i64, gsnn.block_name = "branch_concat", gsnn.original_block_name = "branch_concat"} : tensor<1x16x16x16xf32>, tensor<1x16x16x16xf32> -> tensor<1x32x16x16xf32>
    %out = gsnn.conv2d %cat, %arg5, %arg6 {gsnn.block_name = "tail_conv", gsnn.original_block_name = "tail_conv", gsnn.weight_symbol = "G.tail_conv_weight", gsnn.bias_symbol = "G.tail_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x32x16x16xf32>, tensor<16x32x1x1xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    return %out, %a_relu : tensor<1x16x16x16xf32>, tensor<1x16x16x16xf32>
  }
}
