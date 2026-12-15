// RUN: gsnn-opt --gsnn-fold-identity-maxpool --gsnn-plan-legacy-target %s | FileCheck %s

// A 1x1 maxpool with stride 1 and no padding is a pure aliasing operation.
// The teacher graph contains this at layer9-1 and layer13-1. It must be erased
// before legacy target planning, not lowered as a hardware pool task.
//
// CHECK-LABEL: func.func @identity_maxpool_rewrite
// CHECK-NOT: gsnn.maxpool2d
// CHECK: %[[RESULT:.*]] = gsnn.conv2d %arg0, %arg1, %arg2
// CHECK: return %[[RESULT]]
func.func @identity_maxpool_rewrite(
    %arg0: tensor<1x256x8x8xf32>,
    %arg1: tensor<128x256x1x1xf32>,
    %arg2: tensor<128xf32>) -> tensor<1x128x8x8xf32> {
  %0 = gsnn.maxpool2d %arg0 {gsnn.block_name = "layer13-1-maxpool", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64} : tensor<1x256x8x8xf32> -> tensor<1x256x8x8xf32>
  %1 = gsnn.conv2d %0, %arg1, %arg2 {gsnn.block_name = "layer18-conv", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, relu} : tensor<1x256x8x8xf32>, tensor<128x256x1x1xf32>, tensor<128xf32> -> tensor<1x128x8x8xf32>
  return %1 : tensor<1x128x8x8xf32>
}

// Non-identity pooling must remain untouched.
// CHECK-LABEL: func.func @non_identity_maxpool_kept
// CHECK: gsnn.maxpool2d{{.*}}gsnn.template_name = "maxpool2x2"
func.func @non_identity_maxpool_kept(
    %arg0: tensor<1x256x16x16xf32>) -> tensor<1x256x8x8xf32> {
  %0 = gsnn.maxpool2d %arg0 {gsnn.block_name = "layer10-maxpool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x256x16x16xf32> -> tensor<1x256x8x8xf32>
  return %0 : tensor<1x256x8x8xf32>
}