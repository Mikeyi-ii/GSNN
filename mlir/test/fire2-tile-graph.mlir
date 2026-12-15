// RUN: gsnn-opt --gsnn-plan-legacy-target %s | FileCheck %s --check-prefix=TARGET
// RUN: gsnn-opt --gsnn-tile-spatial %s | FileCheck %s
// RUN: gsnn-opt --gsnn-tile-spatial --gsnn-assign-layout %s | FileCheck %s --check-prefix=LAYOUT
// RUN: gsnn-opt --gsnn-tile-spatial --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA
// Fire2-like graph. Tiles must be emitted tile-major: complete all four
// operators for tile 0 before starting tile 1.
//
// TARGET-LABEL: func.func @fire2_tile_graph
// TARGET: gsnn.conv2d
// TARGET-SAME: gsnn.engine_plan = ["input", "filter", "post", "output"]
// TARGET-SAME: gsnn.template_name = "conv1x1_bn_relu"
// TARGET-SAME: gsnn.weight_symbol = "G.fire2_squeeze1x1_weight"
// TARGET: gsnn.concat
// TARGET-SAME: gsnn.template_name = "concat_channels"

// LAYOUT-LABEL: func.func @fire2_tile_graph
// LAYOUT: tensor.extract_slice %arg0[0, 0, 0, 0] [1, 64, 16, 16] [1, 1, 1, 1]
// LAYOUT-SAME: gsnn.address = 10485760 : i64
// LAYOUT-SAME: gsnn.slot_bytes = 32768 : i64
// LAYOUT-SAME: gsnn.tile_index = 0 : i64
// LAYOUT: gsnn.conv2d
// LAYOUT-SAME: gsnn.logical_id = 0 : i64
// LAYOUT-SAME: gsnn.slot_bytes = 8192 : i64
// LAYOUT-SAME: gsnn.tile_index = 0 : i64
// LAYOUT: gsnn.conv2d
// LAYOUT-SAME: gsnn.logical_id = 1 : i64
// LAYOUT-SAME: gsnn.slot_bytes = 8192 : i64
// LAYOUT-SAME: gsnn.tile_index = 0 : i64
// LAYOUT: gsnn.conv2d
// LAYOUT-SAME: gsnn.logical_id = 2 : i64
// LAYOUT-SAME: gsnn.slot_bytes = 8192 : i64
// LAYOUT-SAME: gsnn.tile_index = 0 : i64
// LAYOUT: gsnn.concat
// LAYOUT-SAME: gsnn.logical_id = 3 : i64
// LAYOUT-SAME: gsnn.slot_bytes = 16384 : i64
// LAYOUT-SAME: gsnn.tile_index = 0 : i64
// LAYOUT: tensor.extract_slice %arg0[0, 0, 8, 62] [1, 64, 16, 16] [1, 1, 1, 1] {{.*}}gsnn.address = 10846208 : i64{{.*}}gsnn.tile_index = 11 : i64
// LAYOUT: gsnn.concat {{.*}}gsnn.tile_index = 11 : i64
// ISA-LABEL: func.func @fire2_tile_graph
// ISA: gsnnisa.conv
// ISA-SAME: gsnn.logical_id = 0 : i64
// ISA-SAME: gsnn.tile_index = 0 : i64
// ISA: gsnnisa.conv
// ISA-SAME: gsnn.logical_id = 1 : i64
// ISA-SAME: gsnn.tile_index = 0 : i64
// ISA: gsnnisa.conv
// ISA-SAME: gsnn.logical_id = 2 : i64
// ISA-SAME: gsnn.tile_index = 0 : i64
// ISA: gsnnisa.concat
// ISA-SAME: gsnn.logical_id = 3 : i64
// ISA-SAME: gsnn.tile_index = 0 : i64
// ISA: gsnnisa.concat {{.*}}gsnn.tile_index = 11 : i64
// ISA: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 14, 70] [1, 32, 10, 8] [1, 1, 1, 1]
// ISA: return %{{.*}} : tensor<1x32x24x78xf32>
// CHECK-LABEL: func.func @fire2_tile_graph
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK-SAME: tensor<1x64x16x16xf32>, tensor<16x64x1x1xf32>
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK-SAME: tensor<1x16x16x16xf32>, tensor<16x16x1x1xf32>
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK-SAME: tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>
// CHECK: gsnn.concat
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.tile_index = 1 : i64
// CHECK-SAME: tensor<1x64x16x16xf32>, tensor<16x64x1x1xf32>
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 14, 70] [1, 32, 10, 8] [1, 1, 1, 1]
// CHECK: return %{{.*}} : tensor<1x32x24x78xf32>
func.func @fire2_tile_graph(
    %x: tensor<1x64x24x78xf32>,
    %w_squeeze: tensor<16x64x1x1xf32>, %b_squeeze: tensor<16xf32>,
    %w_expand1: tensor<16x16x1x1xf32>, %b_expand1: tensor<16xf32>,
    %w_expand3: tensor<16x16x3x3xf32>, %b_expand3: tensor<16xf32>)
    -> tensor<1x32x24x78xf32> {
  %s = gsnn.conv2d %x, %w_squeeze, %b_squeeze {gsnn.block_name = "fire2/squeeze1x1", gsnn.original_block_name = "fire2/squeeze1x1", gsnn.weight_symbol = "G.fire2_squeeze1x1_weight", gsnn.bias_symbol = "G.fire2_squeeze1x1_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, groups = 1 : i64, relu} : tensor<1x64x24x78xf32>, tensor<16x64x1x1xf32>, tensor<16xf32> -> tensor<1x16x24x78xf32>
  %e1 = gsnn.conv2d %s, %w_expand1, %b_expand1 {gsnn.block_name = "fire2/expand1x1", gsnn.original_block_name = "fire2/expand1x1", gsnn.weight_symbol = "G.fire2_expand1x1_weight", gsnn.bias_symbol = "G.fire2_expand1x1_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, groups = 1 : i64, relu} : tensor<1x16x24x78xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x24x78xf32>
  %e3 = gsnn.conv2d %s, %w_expand3, %b_expand3 {gsnn.block_name = "fire2/expand3x3", gsnn.original_block_name = "fire2/expand3x3", gsnn.weight_symbol = "G.fire2_expand3x3_weight", gsnn.bias_symbol = "G.fire2_expand3x3_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 1 : i64, pad_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x24x78xf32>, tensor<16x16x3x3xf32>, tensor<16xf32> -> tensor<1x16x24x78xf32>
  %c = gsnn.concat %e1, %e3 {axis = 1 : i64, gsnn.block_name = "fire2/concat", gsnn.original_block_name = "fire2/concat"} : tensor<1x16x24x78xf32>, tensor<1x16x24x78xf32> -> tensor<1x32x24x78xf32>
  return %c : tensor<1x32x24x78xf32>
}