// RUN: gsnn-opt --gsnn-plan-legacy-target %s | FileCheck %s

// CHECK-LABEL: func.func @descriptor_conv1x1_relu
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv1x1_bn_relu"
func.func @descriptor_conv1x1_relu(
    %x: tensor<1x64x16x16xf32>,
    %w: tensor<32x64x1x1xf32>,
    %b: tensor<32xf32>) -> tensor<1x32x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv1x1_relu",
    gsnn.bias_symbol = "G.descriptor_bias",
    gsnn.weight_symbol = "G.descriptor_weight",
    kernel_h = 1 : i64, kernel_w = 1 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64,
    groups = 1 : i64, relu
  } : tensor<1x64x16x16xf32>, tensor<32x64x1x1xf32>, tensor<32xf32> -> tensor<1x32x16x16xf32>
  return %0 : tensor<1x32x16x16xf32>
}

// CHECK-LABEL: func.func @descriptor_conv1x1_bias
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv1x1_bias"
func.func @descriptor_conv1x1_bias(
    %x: tensor<1x64x16x16xf32>,
    %w: tensor<18x64x1x1xf32>,
    %b: tensor<18xf32>) -> tensor<1x18x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv1x1_bias",
    gsnn.bias_symbol = "G.descriptor_bias18",
    gsnn.weight_symbol = "G.descriptor_weight18",
    kernel_h = 1 : i64, kernel_w = 1 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64,
    groups = 1 : i64
  } : tensor<1x64x16x16xf32>, tensor<18x64x1x1xf32>, tensor<18xf32> -> tensor<1x18x16x16xf32>
  return %0 : tensor<1x18x16x16xf32>
}

// CHECK-LABEL: func.func @descriptor_conv3x3_fused_pool
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.fused_pool
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bn_relu_pool2x2"
// CHECK: gsnn.maxpool2d
// CHECK-SAME: gsnn.fused_into_producer
func.func @descriptor_conv3x3_fused_pool(
    %x: tensor<1x64x16x16xf32>,
    %w: tensor<64x64x3x3xf32>,
    %b: tensor<64xf32>) -> tensor<1x64x8x8xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv3x3_fused",
    gsnn.bias_symbol = "G.descriptor_bias3",
    gsnn.weight_symbol = "G.descriptor_weight3",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x64x16x16xf32>, tensor<64x64x3x3xf32>, tensor<64xf32> -> tensor<1x64x16x16xf32>
  %1 = gsnn.maxpool2d %0 {
    gsnn.block_name = "descriptor/pool_fused",
    kernel_h = 2 : i64, kernel_w = 2 : i64,
    stride_h = 2 : i64, stride_w = 2 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64
  } : tensor<1x64x16x16xf32> -> tensor<1x64x8x8xf32>
  return %1 : tensor<1x64x8x8xf32>
}

// CHECK-LABEL: func.func @descriptor_conv3x3_bias
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bias"
func.func @descriptor_conv3x3_bias(
    %x: tensor<1x32x16x16xf32>,
    %w: tensor<16x32x3x3xf32>,
    %b: tensor<16xf32>) -> tensor<1x16x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv3x3_bias",
    gsnn.bias_symbol = "G.conv3x3_bias_bias",
    gsnn.weight_symbol = "G.conv3x3_bias_weight",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64
  } : tensor<1x32x16x16xf32>, tensor<16x32x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
  return %0 : tensor<1x16x16x16xf32>
}

// CHECK-LABEL: func.func @descriptor_conv0_s1_fused_pool
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv0_s1_bn_relu_pool2x2"
func.func @descriptor_conv0_s1_fused_pool(
    %x: tensor<1x3x256x256xf32>,
    %w: tensor<16x3x3x3xf32>,
    %b: tensor<16xf32>) -> tensor<1x16x128x128xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv0_s1",
    gsnn.bias_symbol = "G.conv0_bias",
    gsnn.weight_symbol = "G.conv0_weight",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x3x256x256xf32>, tensor<16x3x3x3xf32>, tensor<16xf32> -> tensor<1x16x256x256xf32>
  %1 = gsnn.maxpool2d %0 {
    gsnn.block_name = "descriptor/conv0_pool",
    kernel_h = 2 : i64, kernel_w = 2 : i64,
    stride_h = 2 : i64, stride_w = 2 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64
  } : tensor<1x16x256x256xf32> -> tensor<1x16x128x128xf32>
  return %1 : tensor<1x16x128x128xf32>
}

// CHECK-LABEL: func.func @descriptor_conv3x3_wide
// CHECK: gsnn.conv2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.conv3x3_bn_relu_wide"
func.func @descriptor_conv3x3_wide(
    %x: tensor<1x384x16x16xf32>,
    %w: tensor<256x384x3x3xf32>,
    %b: tensor<256xf32>) -> tensor<1x256x16x16xf32> {
  %0 = gsnn.conv2d %x, %w, %b {
    gsnn.block_name = "descriptor/conv3x3_wide",
    gsnn.bias_symbol = "G.wide_bias",
    gsnn.weight_symbol = "G.wide_weight",
    kernel_h = 3 : i64, kernel_w = 3 : i64,
    stride_h = 1 : i64, stride_w = 1 : i64,
    pad_h = 1 : i64, pad_w = 1 : i64,
    groups = 1 : i64, relu
  } : tensor<1x384x16x16xf32>, tensor<256x384x3x3xf32>, tensor<256xf32> -> tensor<1x256x16x16xf32>
  return %0 : tensor<1x256x16x16xf32>
}

// CHECK-LABEL: func.func @descriptor_pool
// CHECK: gsnn.maxpool2d
// CHECK-SAME: gsnn.template_descriptor = "legacy.maxpool2x2"
func.func @descriptor_pool(
    %x: tensor<1x64x16x16xf32>) -> tensor<1x64x8x8xf32> {
  %0 = gsnn.maxpool2d %x {
    gsnn.block_name = "descriptor/pool",
    kernel_h = 2 : i64, kernel_w = 2 : i64,
    stride_h = 2 : i64, stride_w = 2 : i64,
    pad_h = 0 : i64, pad_w = 0 : i64
  } : tensor<1x64x16x16xf32> -> tensor<1x64x8x8xf32>
  return %0 : tensor<1x64x8x8xf32>
}

// CHECK-LABEL: func.func @descriptor_concat
// CHECK: gsnn.concat
// CHECK-SAME: gsnn.template_descriptor = "legacy.concat_channels"
func.func @descriptor_concat(
    %a: tensor<1x16x8x8xf32>,
    %b: tensor<1x32x8x8xf32>) -> tensor<1x48x8x8xf32> {
  %0 = gsnn.concat %a, %b {
    gsnn.block_name = "descriptor/concat", axis = 1 : i64
  } : tensor<1x16x8x8xf32>, tensor<1x32x8x8xf32> -> tensor<1x48x8x8xf32>
  return %0 : tensor<1x48x8x8xf32>
}
