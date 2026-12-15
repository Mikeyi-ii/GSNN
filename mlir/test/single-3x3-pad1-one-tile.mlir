// RUN: gsnn-opt --gsnn-tile-spatial="halo=-1 tile-size=16" %s | FileCheck %s

// A single 3x3 stride-1 pad-1 convolution needs no inter-tile halo. The
// convolution template consumes its own zero padding, so a 16x16 output fits
// one 16x16 hardware tile instead of four 14x14/2x2 cores.
//
// CHECK-LABEL: func.func @single_3x3_pad1_one_tile
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.core_h = 16 : i64
// CHECK-SAME: gsnn.core_w = 16 : i64
// CHECK-SAME: gsnn.patch_h = 16 : i64
// CHECK-SAME: gsnn.patch_w = 16 : i64
// CHECK-SAME: gsnn.tile_index = 0 : i64
// CHECK-NOT: gsnn.block_name = "single_conv/spatial_tile_01"
// CHECK-NOT: tensor.insert_slice
func.func @single_3x3_pad1_one_tile(%arg0: tensor<1x256x16x16xf32>, %arg1: tensor<256x384x3x3xf32>, %arg2: tensor<256xf32>) -> tensor<1x256x16x16xf32> {
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "single_conv", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x256x16x16xf32>, tensor<256x384x3x3xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
  return %0 : tensor<1x256x16x16xf32>
}
