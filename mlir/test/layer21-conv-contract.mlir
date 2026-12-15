// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=-1 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA

// Layer21 is the authoritative teacher contract for a 384->256, 3x3, pad=1
// convolution on a 16x16 feature map. The single tile must keep the teacher's
// engine-table bank roles and load counters.
func.func @layer21_contract(%arg0: tensor<1x384x16x16xf32>, %arg1: tensor<256x384x3x3xf32>, %arg2: tensor<256xf32>) -> tensor<1x256x16x16xf32> {
  // ISA-LABEL: func.func @layer21_contract
  %0 = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer21_contract", gsnn.weight_symbol = "G.layer21_contract_weight", gsnn.bias_symbol = "G.layer21_contract_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, pad_h = 1 : i64, pad_w = 1 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x384x16x16xf32>, tensor<256x384x3x3xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
  // ISA: gsnnisa.conv
  // ISA-SAME: gsnn.core_h = 16 : i64
  // ISA-SAME: gsnn.core_w = 16 : i64
  // ISA-SAME: gsnn.template_name = "conv3x3_bn_relu"
  // ISA-SAME: gsnn.tile_index = 0 : i64
  return %0 : tensor<1x256x16x16xf32>
}
