module {
  func.func @assembly_copy(
      %x: tensor<1x8x8x16xf32>,
      %w0: tensor<8x8x1x1xf32>, %b0: tensor<8xf32>,
      %w1: tensor<8x8x1x1xf32>, %b1: tensor<8xf32>)
      -> tensor<1x8x8x16xf32> {
    %in0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 8, 8, 8] [1, 1, 1, 1]
      {gsnn.patch_extract, gsnn.tile_index = 0 : i64}
      : tensor<1x8x8x16xf32> to tensor<1x8x8x8xf32>
    %in1 = tensor.extract_slice %x[0, 0, 0, 8] [1, 8, 8, 8] [1, 1, 1, 1]
      {gsnn.patch_extract, gsnn.tile_index = 1 : i64}
      : tensor<1x8x8x16xf32> to tensor<1x8x8x8xf32>

    %p0 = gsnn.conv2d %in0, %w0, %b0 {
      gsnn.block_name = "assembly/p0",
      gsnn.logical_id = 0 : i64,
      gsnn.tile_index = 0 : i64,
      gsnn.weight_symbol = "G.assembly_p0_weight",
      gsnn.bias_symbol = "G.assembly_p0_bias",
      gsnn.template_name = "conv1x1_bias",
      gsnn.target_name = "gsnn-legacy-fp16",
      kernel_h = 1 : i64, kernel_w = 1 : i64,
      pad_h = 0 : i64, pad_w = 0 : i64,
      stride_h = 1 : i64, stride_w = 1 : i64,
      groups = 1 : i64
    } : tensor<1x8x8x8xf32>, tensor<8x8x1x1xf32>, tensor<8xf32>
      -> tensor<1x8x8x8xf32>

    %p1 = gsnn.conv2d %in1, %w1, %b1 {
      gsnn.block_name = "assembly/p1",
      gsnn.logical_id = 1 : i64,
      gsnn.tile_index = 0 : i64,
      gsnn.weight_symbol = "G.assembly_p1_weight",
      gsnn.bias_symbol = "G.assembly_p1_bias",
      gsnn.template_name = "conv1x1_bias",
      gsnn.target_name = "gsnn-legacy-fp16",
      kernel_h = 1 : i64, kernel_w = 1 : i64,
      pad_h = 0 : i64, pad_w = 0 : i64,
      stride_h = 1 : i64, stride_w = 1 : i64,
      groups = 1 : i64
    } : tensor<1x8x8x8xf32>, tensor<8x8x1x1xf32>, tensor<8xf32>
      -> tensor<1x8x8x8xf32>

    %empty = tensor.empty() : tensor<1x8x8x16xf32>
    %c0 = tensor.extract_slice %p0[0, 0, 0, 0] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x8xf32> to tensor<1x8x8x8xf32>
    %a0 = tensor.insert_slice %c0 into %empty[0, 0, 0, 0] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x8xf32> into tensor<1x8x8x16xf32>
    %c1 = tensor.extract_slice %p1[0, 0, 0, 0] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x8xf32> to tensor<1x8x8x8xf32>
    %a1 = tensor.insert_slice %c1 into %a0[0, 0, 0, 8] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x8x8xf32> into tensor<1x8x8x16xf32>
    %merge = tensor.extract_slice %a1[0, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1]
      {gsnn.patch_extract, gsnn.tile_index = 0 : i64}
      : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
    return %merge : tensor<1x8x8x16xf32>
  }
}