// RUN: gsnn-opt %s | FileCheck %s
// CHECK-LABEL: func.func @fire2_squeeze
func.func @fire2_squeeze(%x: tensor<1x64x24x78xf32>, %w: tensor<16x64x1x1xf32>, %b: tensor<16xf32>) -> tensor<1x16x24x78xf32> {
  %0 = gsnn.conv2d %x, %w, %b {kernel_h = 1 : i64, kernel_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, relu} : tensor<1x64x24x78xf32>, tensor<16x64x1x1xf32>, tensor<16xf32> -> tensor<1x16x24x78xf32>
  return %0 : tensor<1x16x24x78xf32>
}
