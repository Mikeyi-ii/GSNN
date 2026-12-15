module {
  func.func @two_3x3_chain(
      %x: tensor<1x16x24x78xf32>,
      %w0: tensor<1x16x3x3xf32>, %b0: tensor<1xf32>,
      %w1: tensor<1x16x3x3xf32>, %b1: tensor<1xf32>)
      -> tensor<1x16x24x78xf32> {
    %0 = gsnn.conv2d %x, %w0, %b0 {gsnn.block_name = "chain/conv0", gsnn.original_block_name = "chain/conv0", gsnn.weight_symbol = "G.chain_conv0_weight", gsnn.bias_symbol = "G.chain_conv0_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 1 : i64, pad_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x24x78xf32>, tensor<1x16x3x3xf32>, tensor<1xf32> -> tensor<1x16x24x78xf32>
    %1 = gsnn.conv2d %0, %w1, %b1 {gsnn.block_name = "chain/conv1", gsnn.original_block_name = "chain/conv1", gsnn.weight_symbol = "G.chain_conv1_weight", gsnn.bias_symbol = "G.chain_conv1_bias", kernel_h = 3 : i64, kernel_w = 3 : i64, stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 1 : i64, pad_w = 1 : i64, groups = 1 : i64, relu} : tensor<1x16x24x78xf32>, tensor<1x16x3x3xf32>, tensor<1xf32> -> tensor<1x16x24x78xf32>
    return %1 : tensor<1x16x24x78xf32>
  }
}
