// EXPECTED-FAIL: tile-size=16 produces 7x7 fp16 assembly rows (14 bytes),
// which the current 16-byte GSNN copy ABI cannot represent safely.
// The compiler must reject it with:
// REJECT: tensor assembly copy requires 16-byte-aligned source and destination windows
// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="tile-size=64 halo=1" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=LARGE

// Regression for a graph that crosses 32 -> 16 -> 8 -> 16 spatial scales.
// The standalone stride-2 maxpool must not force one global tile grid.

// CHECK-LABEL: func.func @mixed_scale_chain
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/conv1/spatial_tile_
// CHECK-DAG: gsnnisa.pool {{.*}}gsnn.block_name = "mix/pool2/spatial_tile_00"
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/conv2/spatial_tile_00"
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.fused_upsample
// CHECK-DAG: gsnnisa.concat
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/tail/spatial_tile_00"
// CHECK-DAG: return

// LARGE-LABEL: func.func @mixed_scale_chain
// LARGE-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/conv1/spatial_tile_00"
// LARGE-DAG: gsnnisa.pool {{.*}}gsnn.block_name = "mix/pool2/spatial_tile_00"
// LARGE-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/conv2/spatial_tile_00"
// LARGE-DAG: gsnnisa.conv {{.*}}gsnn.fused_upsample
// LARGE-DAG: gsnnisa.concat
// LARGE-DAG: gsnnisa.conv {{.*}}gsnn.block_name = "mix/tail/spatial_tile_00"
// LARGE-DAG: return
module {
  func.func @mixed_scale_chain(
      %x: tensor<1x1x32x32xf32>,
      %w1: tensor<16x1x3x3xf32>, %b1: tensor<16xf32>,
      %w2: tensor<16x16x1x1xf32>, %b2: tensor<16xf32>,
      %wu: tensor<16x16x1x1xf32>, %bu: tensor<16xf32>,
      %side: tensor<1x16x16x16xf32>,
      %wt: tensor<16x32x1x1xf32>, %bt: tensor<16xf32>)
      -> tensor<1x16x16x16xf32> {
    %c1 = gsnn.conv2d %x, %w1, %b1 {gsnn.block_name = "mix/conv1", gsnn.original_block_name = "mix/conv1", gsnn.weight_symbol = "G.mix_conv1_weight", gsnn.bias_symbol = "G.mix_conv1_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x1x32x32xf32>, tensor<16x1x3x3xf32>, tensor<16xf32> -> tensor<1x16x32x32xf32>
    %p1 = gsnn.maxpool2d %c1 {gsnn.block_name = "mix/pool1", gsnn.original_block_name = "mix/pool1", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x16x32x32xf32> -> tensor<1x16x16x16xf32>
    %p2 = gsnn.maxpool2d %p1 {gsnn.block_name = "mix/pool2", gsnn.original_block_name = "mix/pool2", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x16x16x16xf32> -> tensor<1x16x8x8xf32>
    %c2 = gsnn.conv2d %p2, %w2, %b2 {gsnn.block_name = "mix/conv2", gsnn.original_block_name = "mix/conv2", gsnn.weight_symbol = "G.mix_conv2_weight", gsnn.bias_symbol = "G.mix_conv2_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x8x8xf32>
    %up = gsnn.conv2d %c2, %wu, %bu {gsnn.block_name = "mix/upconv", gsnn.original_block_name = "mix/upconv", gsnn.weight_symbol = "G.mix_upconv_weight", gsnn.bias_symbol = "G.mix_upconv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu, gsnn.fused_upsample} : tensor<1x16x8x8xf32>, tensor<16x16x1x1xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    %cat = gsnn.concat %up, %side {axis = 1 : i64, gsnn.block_name = "mix/concat", gsnn.original_block_name = "mix/concat"} : tensor<1x16x16x16xf32>, tensor<1x16x16x16xf32> -> tensor<1x32x16x16xf32>
    %out = gsnn.conv2d %cat, %wt, %bt {gsnn.block_name = "mix/tail", gsnn.original_block_name = "mix/tail", gsnn.weight_symbol = "G.mix_tail_weight", gsnn.bias_symbol = "G.mix_tail_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64} : tensor<1x32x16x16xf32>, tensor<16x32x1x1xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    return %out : tensor<1x16x16x16xf32>
  }
}
