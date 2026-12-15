#ifndef GSNN_TRANSFORMS_TEMPLATEREGISTRY_H
#define GSNN_TRANSFORMS_TEMPLATEREGISTRY_H

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace mlir::gsnn {

enum class TableEmitterKind {
  None,
  ConvInput,
  Conv0Input,
  WideConvInput,
  ConvFilter,
  ConvFilterStride2,
  Conv0Filter,
  Conv0PickFilter,
  WideConvFilter,
  ConvPost,
  ConvPostStride2,
  SubsampleConvPost,
  WideConvPost,
  FusedPoolConvPost,
  Conv0Post,
  Conv0PickPost,
  ConvOutput,
  Conv0Output,
  Conv0PickOutput,
  SplitInput,
  PoolInput,
  PoolFilter,
  PoolPost,
  PoolOutput,
  CopyPost,
  CopyOutput,
  PatchCopyInput,
  PatchCopyPost,
  PatchCopyOutput,
};

enum class WeightCounterKind {
  None,
  DivideBy128,
  DivideBy8,
  EightSliceRounded,
  DivideBy64,
  WideDivideBy64Clamped,
};

enum class InputCarrierPolicy {
  ChannelBands,
  Conv1x1Spatial,
  FixedBank1,
};

enum class InputChannelCounterPolicy {
  GroupsOfEightMinusOne,
  NarrowAlignedMinusTwo,
};

struct TemplateDescriptor {
  llvm::StringRef id;
  llvm::StringRef family;

  llvm::StringRef inputEntry;
  llvm::StringRef filterEntry;
  llvm::StringRef postEntry;
  llvm::StringRef outputEntry;

  llvm::StringRef inputLib;
  llvm::StringRef filterLib;
  llvm::StringRef postLib;
  llvm::StringRef outputLib;

  TableEmitterKind inputTableEmitter = TableEmitterKind::None;
  TableEmitterKind filterTableEmitter = TableEmitterKind::None;
  TableEmitterKind postTableEmitter = TableEmitterKind::None;
  TableEmitterKind outputTableEmitter = TableEmitterKind::None;

  WeightCounterKind weightCounter = WeightCounterKind::None;
  bool conv0S1 = false;
  bool wideVector3x3 = false;
  bool fullPlaneSpatial = false;
  bool narrowStride1Banks = false;
  InputCarrierPolicy inputCarrierPolicy = InputCarrierPolicy::ChannelBands;
  InputChannelCounterPolicy inputChannelCounterPolicy =
      InputChannelCounterPolicy::GroupsOfEightMinusOne;
  bool fusedUpsample = false;
};

std::string templateFamilyId(llvm::StringRef templateName);
const TemplateDescriptor *lookupTemplateDescriptorById(llvm::StringRef id);
const TemplateDescriptor *lookupTemplateDescriptorForFamily(
    llvm::StringRef templateName);
const TemplateDescriptor *selectConvTemplateDescriptor(
    llvm::StringRef templateName, int64_t inChannels, int64_t outChannels,
    int64_t height, int64_t width);
const TemplateDescriptor *poolTemplateDescriptor();
const TemplateDescriptor *copyTemplateDescriptor();

} // namespace mlir::gsnn

#endif // GSNN_TRANSFORMS_TEMPLATEREGISTRY_H
