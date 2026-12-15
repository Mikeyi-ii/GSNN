// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --implicit-check-not="gsnnisa.pool"

// A 24x24 fused Conv+ReLU+MaxPool graph needs four 16x16 hardware tasks.
// The 12x12 pooled result is assembled from 7x7, 7x5, 5x7 and 5x5 cores.
//
// CHECK-LABEL: func.func @conv3x3_pool_fused_multitile
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.core_h = 7 : i64{{.*}}gsnn.core_w = 7 : i64{{.*}}gsnn.patch_h = 16 : i64{{.*}}gsnn.patch_w = 16 : i64{{.*}}gsnn.patch_x = 0 : i64{{.*}}gsnn.patch_y = 0 : i64{{.*}}gsnn.template_name = "conv3x3_bn_relu_pool2x2"{{.*}}gsnn.tile_index = 0 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.core_h = 7 : i64{{.*}}gsnn.core_w = 5 : i64{{.*}}gsnn.template_name = "conv3x3_bn_relu_pool2x2"{{.*}}gsnn.tile_index = 1 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.core_h = 5 : i64{{.*}}gsnn.core_w = 7 : i64{{.*}}gsnn.template_name = "conv3x3_bn_relu_pool2x2"{{.*}}gsnn.tile_index = 2 : i64
// CHECK-DAG: gsnnisa.conv {{.*}}gsnn.core_h = 5 : i64{{.*}}gsnn.core_w = 5 : i64{{.*}}gsnn.patch_h = 16 : i64{{.*}}gsnn.patch_w = 16 : i64{{.*}}gsnn.patch_x = 8 : i64{{.*}}gsnn.patch_y = 8 : i64{{.*}}gsnn.template_name = "conv3x3_bn_relu_pool2x2"{{.*}}gsnn.tile_index = 3 : i64
// CHECK-DAG: tensor.insert_slice
func.func @conv3x3_pool_fused_multitile(
    %arg0: tensor<1x64x24x24xf32>,
    %arg1: tensor<64x64x3x3xf32>,
    %arg2: tensor<64xf32>) -> tensor<1x64x12x12xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "fused_multi/conv", gsnn.bias_symbol = "G.fused_multi_conv_bias", gsnn.weight_symbol = "G.fused_multi_conv_weight", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x64x24x24xf32>, tensor<64x64x3x3xf32>, tensor<64xf32> -> tensor<1x64x24x24xf32>
  %1 = gsnn.maxpool2d %0 {gsnn.block_name = "fused_multi/pool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x64x24x24xf32> -> tensor<1x64x12x12xf32>
  return %1 : tensor<1x64x12x12xf32>
}
