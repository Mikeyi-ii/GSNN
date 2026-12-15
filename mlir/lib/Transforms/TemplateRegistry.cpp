#include "GSNN/Transforms/TemplateRegistry.h"

namespace mlir::gsnn {
namespace {

static const TemplateDescriptor kConv1x1Relu = {
    "legacy.conv1x1_bn_relu",
    "conv1x1_bn_relu",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K1x1_pp_b_be",
    "L.f_post_main_relu_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K1x1_pp_b.s",
    "post_main_relu.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::ConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::DivideBy128,
    false,
    false,
    false,
    false,
    InputCarrierPolicy::Conv1x1Spatial,
    InputChannelCounterPolicy::GroupsOfEightMinusOne,
    false,
};

static const TemplateDescriptor kConv1x1Upsample = {
    "legacy.conv1x1_bn_relu_upsample",
    "conv1x1_bn_relu_upsample",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K1x1_pp_b_be",
    "L.f_post_main_relu_upsample_be",
    "L.f_output_main_upsample_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K1x1_pp_b.s",
    "post_main_relu_upsample.s",
    "output_main_upsample.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::ConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::DivideBy128,
    false,
    false,
    false,
    false,
    InputCarrierPolicy::FixedBank1,
    InputChannelCounterPolicy::GroupsOfEightMinusOne,
    true,
};

static const TemplateDescriptor kConv1x1Bias = {
    "legacy.conv1x1_bias",
    "conv1x1_bias",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K1x1_pp_b_be",
    "L.f_post_main_none_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K1x1_pp_b.s",
    "post_main_none.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::ConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::DivideBy128,
    false,
    false,
    false,
    false,
    InputCarrierPolicy::Conv1x1Spatial,
    InputChannelCounterPolicy::NarrowAlignedMinusTwo,
    false,
};

static const TemplateDescriptor kConv3x3Relu = {
    "legacy.conv3x3_bn_relu",
    "conv3x3_bn_relu",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K3x3_pp_s1_b_be",
    "L.f_post_main_relu_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K3x3_pp_s1_b.s",
    "post_main_relu.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::ConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::EightSliceRounded,
};

static const TemplateDescriptor kConv3x3ReluS2 = {
    "legacy.conv3x3_bn_relu_s2",
    "conv3x3_bn_relu_s2",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K3x3_pp_s1_b_be",
    "L.f_post_main_relu_subsample2x2_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K3x3_pp_s1_b.s",
    "post_main_relu_subsample2x2.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::SubsampleConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::EightSliceRounded,
};

static const TemplateDescriptor kConv3x3Bias = {
    "legacy.conv3x3_bias",
    "conv3x3_bias",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K3x3_pp_s1_b_be",
    "L.f_post_main_none_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K3x3_pp_s1_b.s",
    "post_main_none.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::ConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::EightSliceRounded,
};

static const TemplateDescriptor kWideConv3x3Relu = {
    "legacy.conv3x3_bn_relu_wide",
    "conv3x3_bn_relu",
    "L.f_input_wv_glb_1bank_d_w_K3x3_b_be",
    "L.f_glb_ps_K3x3_wv_s1_b_be",
    "L.f_post_main_relu_be",
    "L.f_output_main_be",
    "i_wv_glb_1bank_d_w_K3x3_b.s",
    "f_glb_ps_K3x3_wv_s1_b.s",
    "post_main_relu.s",
    "output_main.s",
    TableEmitterKind::WideConvInput,
    TableEmitterKind::WideConvFilter,
    TableEmitterKind::WideConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::WideDivideBy64Clamped,
    false,
    true,
};

static const TemplateDescriptor kConv3x3ReluPool = {
    "legacy.conv3x3_bn_relu_pool2x2",
    "conv3x3_bn_relu_pool2x2",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K3x3_pp_s1_b_be",
    "L.f_post_main_relu_pool_max_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K3x3_pp_s1_b.s",
    "post_main_relu_pool_max.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::FusedPoolConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::DivideBy8,
};

static const TemplateDescriptor kConv3x3ReluPoolNarrow = {
    "legacy.conv3x3_bn_relu_pool2x2_narrow",
    "conv3x3_bn_relu_pool2x2",
    "L.f_input_pp_d_w_b_be",
    "L.f_glb_ps_K3x3_pp_s1_b_be",
    "L.f_post_main_relu_pool_max_be",
    "L.f_output_main_be",
    "i_pp_d_w_b.s",
    "f_glb_ps_K3x3_pp_s1_b.s",
    "post_main_relu_pool_max.s",
    "output_main.s",
    TableEmitterKind::ConvInput,
    TableEmitterKind::ConvFilter,
    TableEmitterKind::FusedPoolConvPost,
    TableEmitterKind::ConvOutput,
    WeightCounterKind::DivideBy8,
    false,
    false,
    false,
    true,
};

static const TemplateDescriptor kConv0S1ReluPool = {
    "legacy.conv0_s1_bn_relu_pool2x2",
    "conv3x3_bn_relu_pool2x2",
    "L.f_input_conv0_s1_d_ss_w_b_be",
    "L.f_conv0_s1_w_K3x3_b_be",
    "L.f_post_main_relu_pool_max_ss_s1_be",
    "L.f_output_main_conv0_s1_be",
    "i_conv0_s1_d_ss_w_b.s",
    "f_conv0_s1_ss_w_K3x3_b.s",
    "post_main_relu_pool_max_ss_s1.s",
    "output_main_conv0_s1.s",
    TableEmitterKind::Conv0Input,
    TableEmitterKind::Conv0Filter,
    TableEmitterKind::Conv0Post,
    TableEmitterKind::Conv0Output,
    WeightCounterKind::None,
    true,
};

static const TemplateDescriptor kConv0S2Relu = {
    "legacy.conv0_s2_bn_relu",
    "conv3x3_bn_relu_s2",
    "L.f_input_conv0_s1_d_ss_w_b_be",
    "L.f_conv0_s2_native_probe_be",
    "L.f_post_main_relu_copy_ss_s1_be",
    "L.f_output_main_conv0_s1_be",
    "i_conv0_s1_d_ss_w_b.s",
    "f_conv0_s2_native_probe_v5.s",
    "post_main_relu_copy_ss_s1.s",
    "output_main_conv0_s1.s",
    TableEmitterKind::Conv0Input,
    TableEmitterKind::Conv0PickFilter,
    TableEmitterKind::Conv0PickPost,
    TableEmitterKind::Conv0PickOutput,
    WeightCounterKind::None,
    true,
    false,
    true,
};

static const TemplateDescriptor kMaxPool2x2 = {
    "legacy.maxpool2x2",
    "maxpool2x2",
    "L.f_input_pp_data_be",
    "L.f_pool_be",
    "L.f_post_main_pool_max_be",
    "L.f_output_pool_be",
    "i_pp_d.s",
    "f_pool.s",
    "post_main_pool_max.s",
    "output_pool.s",
    TableEmitterKind::PoolInput,
    TableEmitterKind::PoolFilter,
    TableEmitterKind::PoolPost,
    TableEmitterKind::PoolOutput,
};

static const TemplateDescriptor kConcatChannels = {
    "legacy.concat_channels",
    "concat_channels",
    "L.f_input_split_tensor_be",
    "",
    "L.f_post_main_none_be",
    "L.f_output_main_be",
    "",
    "",
    "post_main_none.s",
    "output_main.s",
    TableEmitterKind::SplitInput,
    TableEmitterKind::None,
    TableEmitterKind::CopyPost,
    TableEmitterKind::CopyOutput,
};

} // namespace

std::string templateFamilyId(llvm::StringRef templateName) {
  if (templateName.starts_with("legacy."))
    return templateName.str();
  return std::string("legacy.") + templateName.str();
}

const TemplateDescriptor *lookupTemplateDescriptorById(llvm::StringRef id) {
  if (id == kConv1x1Relu.id)
    return &kConv1x1Relu;
  if (id == kConv1x1Upsample.id)
    return &kConv1x1Upsample;
  if (id == kConv1x1Bias.id)
    return &kConv1x1Bias;
  if (id == kConv3x3Relu.id)
    return &kConv3x3Relu;
  if (id == kConv3x3ReluS2.id)
    return &kConv3x3ReluS2;
  if (id == kConv3x3Bias.id)
    return &kConv3x3Bias;
  if (id == kWideConv3x3Relu.id)
    return &kWideConv3x3Relu;
  if (id == kConv3x3ReluPool.id)
    return &kConv3x3ReluPool;
  if (id == kConv3x3ReluPoolNarrow.id)
    return &kConv3x3ReluPoolNarrow;
  if (id == kConv0S1ReluPool.id)
    return &kConv0S1ReluPool;
  if (id == kConv0S2Relu.id)
    return &kConv0S2Relu;
  if (id == kMaxPool2x2.id)
    return &kMaxPool2x2;
  if (id == kConcatChannels.id)
    return &kConcatChannels;
  return nullptr;
}
const TemplateDescriptor *lookupTemplateDescriptorForFamily(
    llvm::StringRef templateName) {
  const std::string familyId = templateFamilyId(templateName);
  if (familyId == kConv1x1Relu.id)
    return &kConv1x1Relu;
  if (familyId == kConv1x1Upsample.id)
    return &kConv1x1Upsample;
  if (familyId == kConv1x1Bias.id)
    return &kConv1x1Bias;
  if (familyId == kConv3x3Relu.id)
    return &kConv3x3Relu;
  if (familyId == kConv3x3ReluS2.id)
    return &kConv3x3ReluS2;
  if (familyId == kConv3x3Bias.id)
    return &kConv3x3Bias;
  if (familyId == kConv3x3ReluPool.id)
    return &kConv3x3ReluPool;
  if (familyId == kMaxPool2x2.id)
    return &kMaxPool2x2;
  if (familyId == kConcatChannels.id)
    return &kConcatChannels;
  return nullptr;
}

const TemplateDescriptor *selectConvTemplateDescriptor(
    llvm::StringRef templateName, int64_t inChannels, int64_t outChannels,
    int64_t height, int64_t width) {
  if (templateName == kConv1x1Relu.family)
    return &kConv1x1Relu;
  if (templateName == kConv1x1Upsample.family)
    return &kConv1x1Upsample;
  if (templateName == kConv1x1Bias.family)
    return &kConv1x1Bias;
  if (templateName == kConv3x3Relu.family) {
    const bool wide = inChannels >= 256 && outChannels >= 256 &&
                      inChannels * outChannels >= 96 * 1024;
    return wide ? &kWideConv3x3Relu : &kConv3x3Relu;
  }
  if (templateName == kConv3x3ReluS2.family) {
    if (inChannels == 3 && outChannels == 16 && height == 256 &&
        width == 256)
      return &kConv0S2Relu;
    // The generic native stride-2 filter ABI is not closed yet.  Rejecting it
    // is preferable to emitting a numerically wrong GNX.
    return nullptr;
  }
  if (templateName == kConv3x3Bias.family)
    return &kConv3x3Bias;
  if (templateName == kConv3x3ReluPool.family) {
    if (height == 256 && width == 256)
      return &kConv0S1ReluPool;
    if (height >= 91 && height <= 128 && width >= 91 && width <= 128)
      return &kConv3x3ReluPoolNarrow;
    return &kConv3x3ReluPool;
  }
  return nullptr;
}

const TemplateDescriptor *poolTemplateDescriptor() { return &kMaxPool2x2; }

const TemplateDescriptor *copyTemplateDescriptor() { return &kConcatChannels; }

} // namespace mlir::gsnn
