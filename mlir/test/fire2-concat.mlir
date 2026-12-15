// RUN: gsnn-opt %s | FileCheck %s
// CHECK-LABEL: func.func @fire2_concat
func.func @fire2_concat(%a: tensor<1x64x24x78xf32>, %b: tensor<1x64x24x78xf32>) -> tensor<1x128x24x78xf32> {
  %0 = gsnn.concat %a, %b {axis = 1 : i64} : tensor<1x64x24x78xf32>, tensor<1x64x24x78xf32> -> tensor<1x128x24x78xf32>
  return %0 : tensor<1x128x24x78xf32>
}
