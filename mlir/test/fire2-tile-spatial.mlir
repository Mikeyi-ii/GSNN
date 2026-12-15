// RUN: gsnn-opt --gsnn-tile-spatial %s | FileCheck %s

// The logical tensor is 24x78. With 16x16 hardware patches and a one-pixel
// halo, only the central 14x14 core of each interior patch is independent.
// The pass must materialize every tile, not merely annotate a plan.
//
// CHECK-LABEL: func.func @fire2_tile_plan
// CHECK: tensor.extract_slice %arg0[0, 0, 0, 0] [1, 64, 16, 16] [1, 1, 1, 1]
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK: tensor.extract_slice %arg0[0, 0, 8, 62] [1, 64, 16, 16] [1, 1, 1, 1]
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.core_h = 10 : i64
// CHECK-SAME: gsnn.core_offset_x = 8 : i64
// CHECK-SAME: gsnn.core_offset_y = 6 : i64
// CHECK-SAME: gsnn.core_w = 8 : i64
// CHECK-SAME: gsnn.core_x = 70 : i64
// CHECK-SAME: gsnn.core_y = 14 : i64
// CHECK-SAME: gsnn.patch_h = 16 : i64
// CHECK-SAME: gsnn.patch_w = 16 : i64
// CHECK-SAME: gsnn.patch_x = 62 : i64
// CHECK-SAME: gsnn.patch_y = 8 : i64
// CHECK-SAME: gsnn.tile_index = 11 : i64
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 6, 8] [1, 16, 10, 8] [1, 1, 1, 1]
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 14, 70] [1, 16, 10, 8] [1, 1, 1, 1]
// CHECK: return %{{.*}} : tensor<1x16x24x78xf32>
func.func @fire2_tile_plan(%arg0: tensor<1x64x24x78xf32>, %arg1: tensor<16x64x1x1xf32>, %arg2: tensor<16xf32>) -> tensor<1x16x24x78xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {kernel_h = 1 : i64, kernel_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, relu} : tensor<1x64x24x78xf32>, tensor<16x64x1x1xf32>, tensor<16xf32> -> tensor<1x16x24x78xf32>
  return %0 : tensor<1x16x24x78xf32>
}