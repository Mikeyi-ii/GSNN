// RUN: not gsnn-opt --gsnn-plan-legacy-target --gsnn-assign-layout --gsnn-lower-isa --gsnn-emit-assembly="output=%t.s resource-dir=%S/../resources/legacy" %s 2>&1 | FileCheck %s --check-prefix=ERR

// The C++ layout creates an explicit patch-copy contract. The first hardware
// contract still requires a 16-byte-aligned source window; an odd x origin must
// fail closed rather than issuing an unaligned inputi transfer.
//
// ERR: error: patch copy source must be 16-byte aligned after x offset

module {
  func.func @partial_patch_requires_copy(
      %x: tensor<1x16x16x16xf32>,
      %w0: tensor<16x16x3x3xf32>, %b0: tensor<16xf32>,
      %w1: tensor<16x16x3x3xf32>, %b1: tensor<16xf32>)
      -> tensor<1x16x8x8xf32> {
    %input = tensor.extract_slice %x[0, 0, 0, 0] [1, 16, 16, 16] [1, 1, 1, 1]
      {gsnn.patch_extract, gsnn.tile_index = 0 : i64}
      : tensor<1x16x16x16xf32> to tensor<1x16x16x16xf32>

    %0 = gsnn.conv2d %input, %w0, %b0 {
      gsnn.block_name = "partial/conv0",
      gsnn.logical_id = 0 : i64,
      gsnn.tile_index = 0 : i64,
      gsnn.weight_symbol = "G.partial_conv0_weight",
      gsnn.bias_symbol = "G.partial_conv0_bias",
      kernel_h = 3 : i64, kernel_w = 3 : i64,
      pad_h = 1 : i64, pad_w = 1 : i64,
      stride_h = 1 : i64, stride_w = 1 : i64,
      groups = 1 : i64, relu
    } : tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>, tensor<16xf32>
      -> tensor<1x16x16x16xf32>

    %patch = tensor.extract_slice %0[0, 0, 4, 4] [1, 16, 8, 8] [1, 1, 1, 1]
      {gsnn.patch_extract, gsnn.tile_index = 0 : i64}
      : tensor<1x16x16x16xf32> to tensor<1x16x8x8xf32>

    %1 = gsnn.conv2d %patch, %w1, %b1 {
      gsnn.block_name = "partial/conv1",
      gsnn.logical_id = 1 : i64,
      gsnn.tile_index = 0 : i64,
      gsnn.weight_symbol = "G.partial_conv1_weight",
      gsnn.bias_symbol = "G.partial_conv1_bias",
      kernel_h = 3 : i64, kernel_w = 3 : i64,
      pad_h = 1 : i64, pad_w = 1 : i64,
      stride_h = 1 : i64, stride_w = 1 : i64,
      groups = 1 : i64, relu
    } : tensor<1x16x8x8xf32>, tensor<16x16x3x3xf32>, tensor<16xf32>
      -> tensor<1x16x8x8xf32>

    return %1 : tensor<1x16x8x8xf32>
  }
}
