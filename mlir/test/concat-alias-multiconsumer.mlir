// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=8" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA
// A concat producer may have other read-only consumers. The producer output
// can still be relocated into the concat destination because every use reads
// the same SSA value through its defining op address.
// ISA-LABEL: func.func @main_graph
// ISA: gsnnisa.concat
module {
  func.func @main_graph(%arg0: tensor<1x16x8x8xf32>, %arg1: tensor<16x16x1x1xf32>, %arg2: tensor<16xf32>, %arg3: tensor<16x16x1x1xf32>, %arg4: tensor<16xf32>, %arg5: tensor<16x32x1x1xf32>, %arg6: tensor<16xf32>, %arg7: tensor<16x16x1x1xf32>, %arg8: tensor<16xf32>) -> (tensor<1x16x8x8xf32>, tensor<1x16x8x8xf32>) {
    %a = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "branch_a_conv", gsnn.original_block_name = "branch_a_conv", gsnn.weight_symbol = "G.branch_a_conv_weight", gsnn.bias_symbol = "G.branch_a_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
    %b = gsnn.conv2d %arg0, %arg3, %arg4 {gsnn.block_name = "branch_b_conv", gsnn.original_block_name = "branch_b_conv", gsnn.weight_symbol = "G.branch_b_conv_weight", gsnn.bias_symbol = "G.branch_b_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
    %cat = gsnn.concat %a, %b {axis = 1 : i64, gsnn.block_name = "branch_concat", gsnn.original_block_name = "branch_concat"} : tensor<1x16x8x8xf32>, tensor<1x16x8x8xf32> -> tensor<1x32x8x8xf32>
    %tail = gsnn.conv2d %cat, %arg5, %arg6 {gsnn.block_name = "tail_conv", gsnn.original_block_name = "tail_conv", gsnn.weight_symbol = "G.tail_conv_weight", gsnn.bias_symbol = "G.tail_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x32x8x8xf32>, tensor<16x32x1x1xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
    %side = gsnn.conv2d %a, %arg7, %arg8 {gsnn.block_name = "side_conv", gsnn.original_block_name = "side_conv", gsnn.weight_symbol = "G.side_conv_weight", gsnn.bias_symbol = "G.side_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
    return %tail, %side : tensor<1x16x8x8xf32>, tensor<1x16x8x8xf32>
  }
}
