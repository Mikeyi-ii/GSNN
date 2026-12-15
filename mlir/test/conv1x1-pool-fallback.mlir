// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s

// A 1x1 Conv+ReLU feeding MaxPool has no fused teacher template in the
// current ABI, so it must remain two tasks while still tiling and assembling
// the 12x12 pooled output.
//
// CHECK-LABEL: func.func @conv1x1_pool_fallback
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.template_name = "conv1x1_bn_relu"{{.*}}gsnn.tile_index = 0 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.template_name = "conv1x1_bn_relu"{{.*}}gsnn.tile_index = 1 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.template_name = "conv1x1_bn_relu"{{.*}}gsnn.tile_index = 2 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.template_name = "conv1x1_bn_relu"{{.*}}gsnn.tile_index = 3 : i64
// CHECK-DAG: gsnnisa.pool {{.*}}gsnn.core_h = 8 : i64{{.*}}gsnn.core_w = 8 : i64{{.*}}gsnn.tile_index = 0 : i64
// CHECK-DAG: gsnnisa.pool {{.*}}gsnn.core_h = 8 : i64{{.*}}gsnn.core_w = 4 : i64{{.*}}gsnn.tile_index = 1 : i64
// CHECK-DAG: gsnnisa.pool {{.*}}gsnn.core_h = 4 : i64{{.*}}gsnn.core_w = 8 : i64{{.*}}gsnn.tile_index = 2 : i64
// CHECK-DAG: gsnnisa.pool {{.*}}gsnn.core_h = 4 : i64{{.*}}gsnn.core_w = 4 : i64{{.*}}gsnn.tile_index = 3 : i64
// CHECK-DAG: tensor.insert_slice
func.func @conv1x1_pool_fallback(
    %arg0: tensor<1x64x24x24xf32>,
    %arg1: tensor<64x64x1x1xf32>,
    %arg2: tensor<64xf32>) -> tensor<1x64x12x12xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "fallback/conv", gsnn.bias_symbol = "G.fallback_conv_bias", gsnn.weight_symbol = "G.fallback_conv_weight", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x64x24x24xf32>, tensor<64x64x1x1xf32>, tensor<64xf32> -> tensor<1x64x24x24xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "fallback/pool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x64x24x24xf32> -> tensor<1x64x12x12xf32>
  return %1 : tensor<1x64x12x12xf32>
}
