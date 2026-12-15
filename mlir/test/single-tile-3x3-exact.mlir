// RUN: gsnn-opt --gsnn-tile-spatial="halo=1 tile-size=16" %s | FileCheck %s

// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA
// ISA-LABEL: func.func @single_tile_3x3
// ISA: gsnnisa.conv
// ISA-SAME: gsnn.core_h = 16 : i64
// ISA-SAME: gsnn.core_w = 16 : i64
// ISA-SAME: gsnn.layout_role = "output"

// A 16x16 image exactly fits one 16x16 hardware patch. A padded 3x3
// convolution can produce the full 16x16 result from that one patch, so the
// planner must not split it into 2x2 cores and require an output merge.
//
// CHECK-LABEL: func.func @single_tile_3x3
// CHECK: tensor.extract_slice %arg0[0, 0, 0, 0] [1, 16, 16, 16] [1, 1, 1, 1]
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.core_h = 16 : i64
// CHECK-SAME: gsnn.core_w = 16 : i64
// CHECK-SAME: gsnn.patch_h = 16 : i64
// CHECK-SAME: gsnn.patch_w = 16 : i64
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK-NOT: tensor.insert_slice
// CHECK: return %{{.*}} : tensor<1x16x16x16xf32>
func.func @single_tile_3x3(
    %arg0: tensor<1x16x16x16xf32>,
    %arg1: tensor<16x16x3x3xf32>,
    %arg2: tensor<16xf32>) -> tensor<1x16x16x16xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "single_tile_3x3", kernel_h = 3 : i64, kernel_w = 3 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 1 : i64, pad_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
  return %0 : tensor<1x16x16x16xf32>
}
