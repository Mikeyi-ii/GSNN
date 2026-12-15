// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA

// Teacher layer10: 256x16x16 -> 256x8x8, 2x2 max pool with stride 2.
// The tiling pass must materialize the one 16x16 input patch; generic
// spatial tiling for mixed-resolution pool graphs is a later pass milestone.
// ISA-LABEL: func.func @layer10_maxpool
// ISA: gsnnisa.pool
// ISA-SAME: gsnn.block_name = "layer10-maxpool/spatial_tile_00"
// ISA-SAME: gsnn.engine_plan = ["input", "filter", "post", "output"]
// ISA-SAME: gsnn.original_block_name = "layer10-maxpool"
// ISA-SAME: gsnn.size_bytes = 32768 : i64
// ISA-SAME: gsnn.slot_bytes = 32768 : i64
// ISA-SAME: gsnn.template_name = "maxpool2x2"
module {
  func.func @layer10_maxpool(%arg0: tensor<1x256x16x16xf32>) -> tensor<1x256x8x8xf32> {
    %pool = gsnn.maxpool2d %arg0 {gsnn.block_name = "layer10-maxpool", gsnn.original_block_name = "layer10-maxpool", kernel_h = 2 : i64, kernel_w = 2 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 2 : i64, stride_w = 2 : i64} : tensor<1x256x16x16xf32> -> tensor<1x256x8x8xf32>
    return %pool : tensor<1x256x8x8xf32>
  }
}