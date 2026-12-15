// RUN: gsnn-opt --gsnn-fuse-nearest-upsample %s | FileCheck %s --check-prefix=FUSE
// RUN: gsnn-opt --gsnn-fuse-nearest-upsample --gsnn-plan-legacy-target --gsnn-tile-spatial="halo=0 tile-size=16" --gsnn-assign-layout --gsnn-lower-isa %s | FileCheck %s --check-prefix=ISA
// Teacher layer19 producer pattern: 1x1 Conv+ReLU 256->128, 2x nearest Resize,
// then channel concat with a 256-channel 16x16 Conv output.
//
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: gsnn.resize_nearest_2x
// FUSE: gsnn.conv2d {{.*}}gsnn.fused_upsample
// FUSE-SAME: tensor<1x256x8x8xf32>, tensor<128x256x1x1xf32>, tensor<128xf32> -> tensor<1x128x16x16xf32>
//
// ISA-LABEL: func.func @main_graph
// ISA: gsnnisa.conv {{.*}}gsnn.template_name = "conv1x1_bn_relu_upsample"
// ISA-SAME: tensor<1x256x8x8xf32>, tensor<128x256x1x1xf32>, tensor<128xf32> -> tensor<1x128x16x16xf32>
// ISA: gsnnisa.concat
module {
  func.func @main_graph(%arg0: tensor<1x256x8x8xf32>, %arg1: tensor<128x256x1x1xf32>, %arg2: tensor<128xf32>, %arg3: tensor<1x256x16x16xf32>, %arg4: tensor<256x256x1x1xf32>, %arg5: tensor<256xf32>, %arg6: tensor<256x384x1x1xf32>, %arg7: tensor<256xf32>) -> tensor<1x256x16x16xf32> {
    %a = gsnn.conv2d %arg0, %arg1, %arg2 {gsnn.block_name = "layer19_branch_a_conv", gsnn.original_block_name = "layer19_branch_a_conv", gsnn.weight_symbol = "G.layer19_branch_a_conv_weight", gsnn.bias_symbol = "G.layer19_branch_a_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x256x8x8xf32>, tensor<128x256x1x1xf32>, tensor<128xf32> -> tensor<1x128x8x8xf32>
    %up = gsnn.resize_nearest_2x %a {gsnn.block_name = "layer19_branch_a_upsample"} : tensor<1x128x8x8xf32> -> tensor<1x128x16x16xf32>
    %b = gsnn.conv2d %arg3, %arg4, %arg5 {gsnn.block_name = "layer19_branch_b_conv", gsnn.original_block_name = "layer19_branch_b_conv", gsnn.weight_symbol = "G.layer19_branch_b_conv_weight", gsnn.bias_symbol = "G.layer19_branch_b_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x256x16x16xf32>, tensor<256x256x1x1xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
    %cat = gsnn.concat %up, %b {axis = 1 : i64, gsnn.block_name = "layer19_branch_concat", gsnn.original_block_name = "layer19_branch_concat"} : tensor<1x128x16x16xf32>, tensor<1x256x16x16xf32> -> tensor<1x384x16x16xf32>
    %out = gsnn.conv2d %cat, %arg6, %arg7 {gsnn.block_name = "layer19_tail_conv", gsnn.original_block_name = "layer19_tail_conv", gsnn.weight_symbol = "G.layer19_tail_conv_weight", gsnn.bias_symbol = "G.layer19_tail_conv_bias", kernel_h = 1 : i64, kernel_w = 1 : i64, pad_h = 0 : i64, pad_w = 0 : i64, stride_h = 1 : i64, stride_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x384x16x16xf32>, tensor<256x384x1x1xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
    return %out : tensor<1x256x16x16xf32>
  }
}
