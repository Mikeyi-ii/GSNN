// RUN: gsnn-opt --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout %s | FileCheck %s --check-prefix=LAYOUT

// A real external weight bundle ends at 0x04000000. The default input and
// arena addresses are below that boundary, so layout must lift both of them
// instead of allocating tensors on top of packed constants.
//
// LAYOUT-LABEL: func.func @constant_region_layout
// LAYOUT: tensor.extract_slice
// LAYOUT-SAME: gsnn.address = 67108864 : i64
// LAYOUT-SAME: gsnn.layout_role = "input"
// LAYOUT: gsnn.conv2d
// LAYOUT-SAME: gsnn.address = 67117056 : i64
// LAYOUT-SAME: gsnn.layout_role = "output"
// LAYOUT: return
func.func @constant_region_layout(
    %x: tensor<1x16x16x16xf32>,
    %w: tensor<16x16x1x1xf32>, %b: tensor<16xf32>)
    -> tensor<1x16x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "layer1-conv",
    gsnn.weight_symbol = "G.layer1_conv_weight",
    gsnn.bias_symbol = "G.layer1_conv_bias",
    gsnn.const_data_end = 67108864 : i64,
    kernel_h = 1 : i64, kernel_w = 1 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x16x16x16xf32>, tensor<16x16x1x1xf32>, tensor<16xf32>
      -> tensor<1x16x16x16xf32>
  return %0 : tensor<1x16x16x16xf32>
}
