// Descriptor-driven emission contract:
// an explicit wide 3x3 descriptor must select the wide input/filter resources
// even when the tensor shape is too small for the automatic wide heuristic.
//
// RUN: not applicable in-tree; exercised by build_and_test_linux.sh with
// gsnn-emit-assembly and GSNN_RESOURCE_DIR.
module {
  func.func @descriptor_controls_emission() -> tensor<1x16x16x16xf32> {
    %input = tensor.empty() {gsnn.address = 4096 : i64} : tensor<1x16x16x16xf32>
    %weight = tensor.empty() : tensor<16x16x3x3xf32>
    %bias = tensor.empty() : tensor<16xf32>
    %out = gsnnisa.conv %input, %weight, %bias {
      gsnn.address = 8192 : i64,
      gsnn.bias_symbol = "G.test_bias",
      gsnn.block_name = "descriptor_controls_emission/conv",
      gsnn.template_descriptor = "legacy.conv3x3_bn_relu_wide",
      gsnn.template_name = "conv3x3_bn_relu",
      gsnn.weight_symbol = "G.test_weight"
    } : tensor<1x16x16x16xf32>, tensor<16x16x3x3xf32>, tensor<16xf32> -> tensor<1x16x16x16xf32>
    return %out : tensor<1x16x16x16xf32>
  }
}
