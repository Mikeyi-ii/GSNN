#include "GSNN/Transforms/Passes.h"
#include "GSNN/Transforms/TemplateRegistry.h"

#include "GSNN/Dialect/GSNNISA/IR/GSNNISAOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNEMITASSEMBLY
#include "GSNN/Transforms/Passes.h.inc"

namespace {

struct RuntimeTask {
  bool isCopy = false;
  bool isPatchCopy = false;
  bool isDestinationCopy = false;
  bool isPool = false;
  const TemplateDescriptor *descriptor = nullptr;
  std::string blockName;
  std::string symbol;
  std::string templateName;
  std::string weightSymbol;
  std::string biasSymbol;
  std::string inputTable;
  std::string filterTable;
  std::string postTable;
  std::string outputTable;
  std::string inputEntry;
  std::string filterEntry;
  std::string postEntry;
  std::string outputEntry;
  std::string inputLib;
  std::string filterLib;
  std::string postLib;
  std::string outputLib;
  TableEmitterKind inputTableEmitter = TableEmitterKind::None;
  TableEmitterKind filterTableEmitter = TableEmitterKind::None;
  TableEmitterKind postTableEmitter = TableEmitterKind::None;
  TableEmitterKind outputTableEmitter = TableEmitterKind::None;
  int64_t inputAddr = 0;
  int64_t outputAddr = 0;
  int64_t inputBytes = 0;
  int64_t inChannels = 0;
  int64_t outChannels = 0;
  int64_t height = 0;
  int64_t width = 0;
  int64_t outputHeight = 0;
  int64_t outputWidth = 0;
  int64_t planeBytes = 0;
  int64_t spatialNumel = 0;
  int64_t outputSpatialNumel = 0;
  int64_t inputRowBytes = 0;
  int64_t filterRowBytes = 0;
  int64_t weightLoadCtr = 0;
  int64_t sliceLoadCtr = 0;
  int64_t patchRowBytes = 0;
  int64_t patchBytesPerChannel = 0;
  int64_t patchRowChunksMinus1 = 0;
  int64_t patchDataBytes = 0;
  int64_t outputPlaneBytes = 0;
  int64_t outputRowBytes = 0;
};

static std::string sanitizeSymbol(StringRef name) {
  std::string result;
  result.reserve(name.size());
  for (char c : name)
    result.push_back(std::isalnum(static_cast<unsigned char>(c)) || c == '_'
                         ? c
                         : '_');
  return result;
}

static std::string getStringAttr(Operation *op, StringRef name,
                                 StringRef fallback = "") {
  if (auto attr = op->getAttrOfType<StringAttr>(name))
    return attr.getValue().str();
  return fallback.str();
}

static void collectTensorAddress(Value value, int64_t &baseAddress) {
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return;
  if (auto attr = definition->getAttrOfType<IntegerAttr>("gsnn.address")) {
    int64_t address = attr.getInt();
    if (baseAddress < 0 || address < baseAddress)
      baseAddress = address;
  }
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(definition)) {
    collectTensorAddress(insert.getSource(), baseAddress);
    collectTensorAddress(insert.getDest(), baseAddress);
  } else if (auto extract = dyn_cast<tensor::ExtractSliceOp>(definition)) {
    collectTensorAddress(extract.getSource(), baseAddress);
  }
}

static FailureOr<int64_t> getTensorAddress(Value value) {
  int64_t baseAddress = -1;
  collectTensorAddress(value, baseAddress);
  if (baseAddress < 0)
    return failure();
  return baseAddress;
}

static FailureOr<RankedTensorType> getTensorType(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape())
    return failure();
  return type;
}

static FailureOr<const TemplateDescriptor *>
resolveTemplateDescriptor(Operation *op, StringRef expectedFamily,
                          const TemplateDescriptor *fallback) {
  std::string descriptorId = getStringAttr(op, "gsnn.template_descriptor");
  if (descriptorId.empty())
    return fallback;
  const TemplateDescriptor *descriptor =
      lookupTemplateDescriptorById(descriptorId);
  if (!descriptor) {
    op->emitError("unknown gsnn.template_descriptor '")
        << descriptorId << "'";
    return failure();
  }
  if (descriptor->family != expectedFamily) {
    op->emitError("gsnn.template_descriptor '")
        << descriptorId << "' belongs to family '" << descriptor->family
        << "', expected '" << expectedFamily << "'";
    return failure();
  }
  return descriptor;
}

static void applyTemplateDescriptor(RuntimeTask &task,
                                    const TemplateDescriptor &descriptor) {
  task.descriptor = &descriptor;
  task.inputEntry = descriptor.inputEntry.str();
  task.filterEntry = descriptor.filterEntry.str();
  task.postEntry = descriptor.postEntry.str();
  task.outputEntry = descriptor.outputEntry.str();
  task.inputLib = descriptor.inputLib.str();
  task.filterLib = descriptor.filterLib.str();
  task.postLib = descriptor.postLib.str();
  task.outputLib = descriptor.outputLib.str();
  task.inputTableEmitter = descriptor.inputTableEmitter;
  task.filterTableEmitter = descriptor.filterTableEmitter;
  task.postTableEmitter = descriptor.postTableEmitter;
  task.outputTableEmitter = descriptor.outputTableEmitter;
  const int64_t weights = task.inChannels * task.outChannels;
  switch (descriptor.weightCounter) {
  case WeightCounterKind::DivideBy128:
    task.weightLoadCtr = std::max<int64_t>(weights / 128 - 1, 0);
    break;
  case WeightCounterKind::DivideBy8:
    task.weightLoadCtr = std::max<int64_t>(weights / 8 - 1, 0);
    break;
  case WeightCounterKind::EightSliceRounded: {
    const int64_t channelsPerSlice = (task.inChannels + 7) / 8;
    task.weightLoadCtr =
        std::max<int64_t>(task.outChannels * channelsPerSlice - 1, 0);
    break;
  }
  case WeightCounterKind::DivideBy64:
    task.weightLoadCtr = std::max<int64_t>(weights / 64 - 1, 0);
    break;
  case WeightCounterKind::WideDivideBy64Clamped:
    task.weightLoadCtr =
        std::max<int64_t>(std::min<int64_t>(weights / 64 - 1, 2047), 0);
    break;
  case WeightCounterKind::None:
    break;
  }
}

static bool useNarrowStride1Banks(const RuntimeTask &task) {
  return task.descriptor && task.descriptor->narrowStride1Banks;
}

static int64_t wideWeightGroupCount(int64_t inChannels) {
  return std::max<int64_t>(1024 / std::max<int64_t>(inChannels, 1), 1);
}

static const char *convInputCarrierBank(const RuntimeTask &task) {
  if (task.descriptor) {
    switch (task.descriptor->inputCarrierPolicy) {
    case InputCarrierPolicy::FixedBank1:
      return "bank_1";
    case InputCarrierPolicy::Conv1x1Spatial:
      return task.height <= 8 && task.width <= 8 ? "bank_8" : "bank_1";
    case InputCarrierPolicy::ChannelBands:
      break;
    }
  }
  if (task.inChannels > 128)
    return "bank_4";
  if (task.inChannels > 32)
    return "bank_8";
  return "bank_1";
}

static int64_t inputChannelCounter(const RuntimeTask &task) {
  if (task.descriptor &&
      task.descriptor->inputChannelCounterPolicy ==
          InputChannelCounterPolicy::NarrowAlignedMinusTwo &&
      task.outChannels % 8 != 0) {
    return ((task.outChannels + 15) / 16) * 16 - 2;
  }
  return std::max<int64_t>(task.outChannels / 8 - 1, 0);
}

static FailureOr<RuntimeTask> buildConvTask(Operation *op) {
  RuntimeTask task;
  task.isCopy = false;
  task.blockName = getStringAttr(op, "gsnn.block_name");
  task.symbol = sanitizeSymbol(task.blockName);
  task.templateName = getStringAttr(op, "gsnn.template_name");
  task.weightSymbol = getStringAttr(op, "gsnn.weight_symbol");
  task.biasSymbol = getStringAttr(op, "gsnn.bias_symbol");
  if (task.symbol.empty() || task.templateName.empty() ||
      task.weightSymbol.empty() || task.biasSymbol.empty())
    return failure();

  auto inputType = getTensorType(op->getOperand(0));
  auto outputType = getTensorType(op->getResult(0));
  if (failed(inputType) || failed(outputType))
    return failure();

  auto inputAddr = getTensorAddress(op->getOperand(0));
  auto outputAddr = getTensorAddress(op->getResult(0));
  if (failed(inputAddr) || failed(outputAddr))
    return failure();

  task.inputAddr = *inputAddr;
  task.outputAddr = *outputAddr;
  task.inChannels = inputType->getDimSize(1);
  task.outChannels = outputType->getDimSize(1);
  task.height = inputType->getDimSize(2);
  task.width = inputType->getDimSize(3);
  task.outputHeight = outputType->getDimSize(2);
  task.outputWidth = outputType->getDimSize(3);
  task.planeBytes = task.height * task.width * 2;
  task.spatialNumel = task.height * task.width;
  task.outputSpatialNumel = task.outputHeight * task.outputWidth;
  task.inputRowBytes = task.width * 2;
  task.filterRowBytes = std::min<int64_t>(std::max<int64_t>(task.width * 2, 16), 32);
  task.inputBytes = task.inChannels * task.planeBytes;
  task.sliceLoadCtr = std::max<int64_t>(task.planeBytes / 32 - 1, 0);

  const TemplateDescriptor *fallback = selectConvTemplateDescriptor(
      task.templateName, task.inChannels, task.outChannels, task.height,
      task.width);
  if (!fallback) {
    op->emitError("no template descriptor for gsnn.template_name '")
        << task.templateName << "'";
    return failure();
  }
  auto descriptor =
      resolveTemplateDescriptor(op, task.templateName, fallback);
  if (failed(descriptor))
    return failure();
  applyTemplateDescriptor(task, **descriptor);

  task.inputTable = "L." + task.symbol + "_input_table";
  task.filterTable = "L." + task.symbol + "_filter_table";
  task.postTable = "L." + task.symbol + "_post_table";
  task.outputTable = "L." + task.symbol + "_output_table";
  return task;
}

static FailureOr<RuntimeTask> buildPoolTask(Operation *op) {
  RuntimeTask task;
  task.isCopy = false;
  task.isPool = true;
  task.blockName = getStringAttr(op, "gsnn.block_name");
  task.symbol = sanitizeSymbol(task.blockName);
  task.templateName = getStringAttr(op, "gsnn.template_name");
  if (task.symbol.empty() || task.templateName != "maxpool2x2")
    return failure();

  auto inputType = getTensorType(op->getOperand(0));
  auto outputType = getTensorType(op->getResult(0));
  if (failed(inputType) || failed(outputType))
    return failure();

  auto inputAddr = getTensorAddress(op->getOperand(0));
  auto outputAddr = getTensorAddress(op->getResult(0));
  if (failed(inputAddr) || failed(outputAddr))
    return failure();

  task.inputAddr = *inputAddr;
  task.outputAddr = *outputAddr;
  task.inChannels = inputType->getDimSize(1);
  task.outChannels = outputType->getDimSize(1);
  task.height = inputType->getDimSize(2);
  task.width = inputType->getDimSize(3);
  task.outputHeight = outputType->getDimSize(2);
  task.outputWidth = outputType->getDimSize(3);
  if (task.inChannels != task.outChannels ||
      task.outputHeight != task.height / 2 ||
      task.outputWidth != task.width / 2)
    return failure();

  task.planeBytes = task.height * task.width * 2;
  task.spatialNumel = task.height * task.width;
  task.outputSpatialNumel = task.outputHeight * task.outputWidth;
  task.inputBytes = task.inChannels * task.planeBytes;
  task.inputRowBytes = task.width * 2;

  auto descriptor =
      resolveTemplateDescriptor(op, task.templateName, poolTemplateDescriptor());
  if (failed(descriptor))
    return failure();
  applyTemplateDescriptor(task, **descriptor);
  task.inputTable = "L." + task.symbol + "_input_table";
  task.filterTable = "L." + task.symbol + "_filter_table";
  task.postTable = "L." + task.symbol + "_post_table";
  task.outputTable = "L." + task.symbol + "_output_table";
  return task;
}
static const RuntimeTask *findTaskForValue(
    const std::vector<RuntimeTask> &tasks, Value value);

static bool canRemapConcatByAddress(Operation *op,
                                   const std::vector<RuntimeTask> &tasks) {
  auto axis = op->getAttrOfType<IntegerAttr>("axis");
  if (op->getNumResults() != 1 || op->getResult(0).use_empty() || !axis ||
      axis.getInt() != 1)
    return false;
  for (auto [index, input] : llvm::enumerate(op->getOperands())) {
    // A duplicated operand cannot be represented by one producer output
    // address: the same tensor would have to occupy two channel ranges.
    for (Value previous : op->getOperands().take_front(index))
      if (previous == input)
        return false;

    Operation *definition = input.getDefiningOp();
    if (!definition || !findTaskForValue(tasks, input))
      return false;
    // A producer may have other read-only consumers. Relocating its single
    // output is safe because every consumer resolves the same SSA value and
    // observes the updated defining-op address. A function return is different:
    // it is an externally visible output and must not silently move with an
    // internal concat alias.
    for (OpOperand &use : definition->getResult(0).getUses())
      if (isa<func::ReturnOp>(use.getOwner()))
        return false;
  }
  return true;
}

static const RuntimeTask *findTaskForValue(
    const std::vector<RuntimeTask> &tasks, Value value) {
  Operation *definition = value.getDefiningOp();
  if (!definition)
    return nullptr;
  std::string blockName = getStringAttr(definition, "gsnn.block_name");
  for (const RuntimeTask &task : tasks)
    if (task.blockName == blockName)
      return &task;
  return nullptr;
}

static RuntimeTask *findTaskForValue(std::vector<RuntimeTask> &tasks,
                                     Value value) {
  return const_cast<RuntimeTask *>(
      findTaskForValue(static_cast<const std::vector<RuntimeTask> &>(tasks),
                       value));
}

static LogicalResult remapConcatOutputsByAddress(Operation *op,
                                                std::vector<RuntimeTask> &tasks) {
  auto outputAddr = getTensorAddress(op->getResult(0));
  auto outputType = getTensorType(op->getResult(0));
  if (failed(outputAddr) || failed(outputType))
    return failure();

  int64_t offset = 0;
  int64_t outputBytes = outputType->getNumElements() * 2;
  for (Value input : op->getOperands()) {
    auto inputType = getTensorType(input);
    if (failed(inputType))
      return failure();
    RuntimeTask *task = findTaskForValue(tasks, input);
    if (!task) {
      op->emitError("concat input is not produced by an emitted conv task");
      return failure();
    }
    Operation *definition = input.getDefiningOp();
    const int64_t oldOutputAddr = task->outputAddr;
    const int64_t newOutputAddr = *outputAddr + offset;
    const int64_t producerBytes = inputType->getNumElements() * 2;
    const int64_t delta = newOutputAddr - oldOutputAddr;
    task->outputAddr = newOutputAddr;
    definition->setAttr("gsnn.address",
                        Builder(op->getContext()).getI64IntegerAttr(newOutputAddr));
    if (delta != 0) {
      // Tasks before the concat have already captured their input address.
      // Shift read windows that refer to this producer; layout guarantees
      // distinct tensor allocations do not overlap this address range.
      for (RuntimeTask &consumer : tasks) {
        if (&consumer == task)
          continue;
        if (consumer.inputAddr >= oldOutputAddr &&
            consumer.inputAddr < oldOutputAddr + producerBytes)
          consumer.inputAddr += delta;
      }
    }
    offset += inputType->getNumElements() * 2;
  }
  if (offset != outputBytes) {
    op->emitError("concat output size does not match input sizes");
    return failure();
  }
  return success();
}

static LogicalResult appendConcatTasks(Operation *op,
                                       std::vector<RuntimeTask> &tasks) {
  std::string blockName = getStringAttr(op, "gsnn.block_name");
  std::string symbol = sanitizeSymbol(blockName);
  auto outputAddr = getTensorAddress(op->getResult(0));
  if (symbol.empty() || failed(outputAddr))
    return failure();

  constexpr int64_t copyChannelGroup = 16;
  int64_t offset = 0;
  int64_t taskIndex = 0;
  for (int64_t index = 0; index < static_cast<int64_t>(op->getNumOperands());
       ++index) {
    auto inputType = getTensorType(op->getOperand(index));
    auto inputAddr = getTensorAddress(op->getOperand(index));
    if (failed(inputType) || failed(inputAddr))
      return failure();

    int64_t channels = inputType->getDimSize(1);
    int64_t height = inputType->getDimSize(2);
    int64_t width = inputType->getDimSize(3);
    int64_t channelBytes = height * width * 2;
    for (int64_t channelStart = 0; channelStart < channels;
         channelStart += copyChannelGroup) {
      int64_t chunkChannels =
          std::min(copyChannelGroup, channels - channelStart);
      RuntimeTask task;
      task.isCopy = true;
      task.blockName = blockName + "[" + std::to_string(index) + ":" +
                       std::to_string(channelStart) + "]";
      task.symbol = symbol + "_" + std::to_string(taskIndex++);
      task.templateName = "concat_channels";
      task.inputAddr = *inputAddr + channelStart * channelBytes;
      task.outputAddr = *outputAddr + offset;
      task.inChannels = chunkChannels;
      task.outChannels = chunkChannels;
      task.height = height;
      task.width = width;
      task.inputBytes = chunkChannels * channelBytes;
      task.planeBytes = task.inputBytes;
      task.spatialNumel = height * width;
      auto descriptor =
          resolveTemplateDescriptor(op, task.templateName,
                                    copyTemplateDescriptor());
      if (failed(descriptor))
        return failure();
      applyTemplateDescriptor(task, **descriptor);
      task.inputTable = "L." + task.symbol + "_input_table";
      task.filterTable = "L." + task.symbol + "_filter_table";
      task.postTable = "L." + task.symbol + "_post_table";
      task.outputTable = "L." + task.symbol + "_output_table";
      tasks.push_back(task);
      offset += task.inputBytes;
    }
  }
  return success();
}

static LogicalResult appendPatchCopyTasks(Operation *op,
                                           std::vector<RuntimeTask> &tasks) {
  auto sourceType = getTensorType(op->getOperand(0));
  auto outputType = getTensorType(op->getResult(0));
  auto outputAddr = getTensorAddress(op->getResult(0));
  auto sourceAddr = op->getAttrOfType<IntegerAttr>("gsnn.copy_source_address");
  auto sourceRowBytes =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_source_row_bytes");
  auto sourcePlaneBytes =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_source_plane_bytes");
  auto copyX = op->getAttrOfType<IntegerAttr>("gsnn.copy_x");
  auto copyY = op->getAttrOfType<IntegerAttr>("gsnn.copy_y");
  auto destOffsetY =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_dest_offset_y");
  auto destOffsetX =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_dest_offset_x");
  auto destRowBytes =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_dest_row_bytes");
  auto destPlaneBytes =
      op->getAttrOfType<IntegerAttr>("gsnn.copy_dest_plane_bytes");
  auto copyCoreH = op->getAttrOfType<IntegerAttr>("gsnn.copy_core_h");
  auto copyCoreW = op->getAttrOfType<IntegerAttr>("gsnn.copy_core_w");
  if (failed(sourceType) || failed(outputType) || failed(outputAddr) ||
      !sourceAddr || !sourceRowBytes || !sourcePlaneBytes || !copyX ||
      !copyY) {
    op->emitError("patch copy is missing source geometry or layout metadata");
    return failure();
  }

  const bool hasDestGeometry = destOffsetY || destOffsetX || destRowBytes ||
                               destPlaneBytes || copyCoreH || copyCoreW;
  if (hasDestGeometry &&
      (!destOffsetY || !destOffsetX || !destRowBytes || !destPlaneBytes ||
       !copyCoreH || !copyCoreW)) {
    op->emitError("patch copy destination geometry is incomplete");
    return failure();
  }

  int64_t channels = outputType->getDimSize(1);
  int64_t patchHeight =
      hasDestGeometry ? copyCoreH.getInt() : outputType->getDimSize(2);
  int64_t patchWidth =
      hasDestGeometry ? copyCoreW.getInt() : outputType->getDimSize(3);
  int64_t patchRowBytes = patchWidth * 2;
  int64_t patchBytes = patchHeight * patchRowBytes;
  int64_t sourceRowBytesValue = sourceRowBytes.getInt();
  int64_t sourcePlaneBytesValue = sourcePlaneBytes.getInt();
  int64_t destOffsetYValue = destOffsetY ? destOffsetY.getInt() : 0;
  int64_t destOffsetXValue = destOffsetX ? destOffsetX.getInt() : 0;
  int64_t destRowBytesValue =
      destRowBytes ? destRowBytes.getInt() : patchRowBytes;
  int64_t destPlaneBytesValue =
      destPlaneBytes ? destPlaneBytes.getInt() : patchBytes;
  if (sourceRowBytesValue <= 0 || sourcePlaneBytesValue <= 0 ||
      sourceRowBytesValue % 16 != 0 || sourcePlaneBytesValue % 16 != 0) {
    op->emitError("patch copy source row and plane bytes must be positive and "
                  "16-byte aligned");
    return failure();
  }
  if (channels <= 0 || patchHeight <= 0 || patchWidth <= 0 ||
      patchRowBytes % 16 != 0 || destRowBytesValue <= 0 ||
      destPlaneBytesValue <= 0 || destRowBytesValue % 16 != 0 ||
      destPlaneBytesValue % 16 != 0 || destOffsetYValue < 0 ||
      destOffsetXValue < 0) {
    op->emitError(
        "patch copy requires positive NCHW dimensions and 16-byte-aligned "
        "source/destination geometry");
    return failure();
  }

  const int64_t channelGroup = hasDestGeometry ? 1 : 8;
  constexpr int64_t localBankBytes = 0x4000;
  for (int64_t channelStart = 0; channelStart < channels;
       channelStart += channelGroup) {
    int64_t chunkChannels = std::min(channelGroup, channels - channelStart);
    int64_t patchDataBytes = chunkChannels * patchBytes;
    int64_t sourceBase = sourceAddr.getInt() +
                         copyY.getInt() * sourceRowBytesValue +
                         copyX.getInt() * 2 +
                         channelStart * sourcePlaneBytesValue;
    int64_t destinationBase = *outputAddr +
                              destOffsetYValue * destRowBytesValue +
                              destOffsetXValue * 2 +
                              channelStart * destPlaneBytesValue;
    if (sourceBase % 16 != 0) {
      op->emitError("patch copy source must be 16-byte aligned after x offset");
      return failure();
    }
    if (destinationBase % 16 != 0) {
      op->emitError(
          "patch copy destination must be 16-byte aligned after offsets");
      return failure();
    }
    if (patchDataBytes > localBankBytes) {
      op->emitError(
          "patch copy channel group exceeds the 16 KiB local bank contract");
      return failure();
    }

    RuntimeTask task;
    task.isCopy = true;
    task.isPatchCopy = true;
    task.isDestinationCopy = hasDestGeometry;
    task.templateName = "patch_copy";
    task.blockName = "patch_copy_" + std::to_string(*outputAddr) + "_" +
                     std::to_string(destinationBase) + "_" +
                     std::to_string(channelStart) + "_" +
                     std::to_string(sourceBase) + "_" +
                     std::to_string(patchHeight) + "x" +
                     std::to_string(patchWidth);
    task.symbol = sanitizeSymbol(task.blockName);
    task.inputAddr = sourceBase;
    task.outputAddr = destinationBase;
    task.inChannels = chunkChannels;
    task.outChannels = chunkChannels;
    task.height = patchHeight;
    task.width = patchWidth;
    task.outputHeight = patchHeight;
    task.outputWidth = patchWidth;
    task.inputRowBytes = sourceRowBytesValue;
    task.planeBytes = sourcePlaneBytesValue;
    task.spatialNumel = patchHeight * patchWidth;
    task.patchRowBytes = patchRowBytes;
    task.patchBytesPerChannel = patchBytes;
    task.patchRowChunksMinus1 = patchRowBytes / 16 - 1;
    task.patchDataBytes = patchDataBytes;
    task.outputPlaneBytes = destPlaneBytesValue;
    task.outputRowBytes = destRowBytesValue;
    task.inputEntry = "L.f_patch_copy_input_be";
    task.postEntry = "L.f_patch_copy_post_be";
    task.outputEntry = hasDestGeometry ? "L.f_patch_copy_dest_output_be"
                                        : "L.f_patch_copy_output_be";
    task.inputTableEmitter = TableEmitterKind::PatchCopyInput;
    task.postTableEmitter = TableEmitterKind::PatchCopyPost;
    task.outputTableEmitter = TableEmitterKind::PatchCopyOutput;
    task.inputTable = "L." + task.symbol + "_input_table";
    task.filterTable = "L." + task.symbol + "_filter_table";
    task.postTable = "L." + task.symbol + "_post_table";
    task.outputTable = "L." + task.symbol + "_output_table";
    tasks.push_back(task);
  }
  return success();
}

static void emitWordTable(std::string &out, StringRef label,
                          std::initializer_list<std::string> values) {
  out += label.str();
  out += ":\n";
  for (const std::string &value : values) {
    out += "  .word ";
    out += value;
    out += "\n";
  }
  out += ".balign 64\n";
}

static void emitConvInputTable(std::string &out, const RuntimeTask &task) {
  const char *biasBank = useNarrowStride1Banks(task) ? "bank_5" : "bank_a";
  emitWordTable(
      out, task.inputTable,
      {std::to_string(task.inChannels), task.weightSymbol, "bank_0",
       "0x" + llvm::utohexstr(task.inputAddr, true),
       convInputCarrierBank(task), "0x270f",
       std::to_string(task.weightLoadCtr), std::to_string(task.sliceLoadCtr),
       std::to_string(task.outChannels), task.biasSymbol, biasBank,
       std::to_string(task.inputRowBytes / 2),
       std::to_string(task.planeBytes),
       std::to_string(inputChannelCounter(task)), "0", "0"});
}

static void emitConv0InputTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.inputTable,
      {std::to_string(task.inChannels), task.weightSymbol, "bank_0",
       "0x" + llvm::utohexstr(task.inputAddr, true), "bank_1", "0x270f",
       std::to_string(std::max<int64_t>(task.outChannels - 1, 0)),
       "0x" + llvm::utohexstr((8 << 8) |
                                  std::max<int64_t>(task.outChannels - 1, 0),
                              true),
       std::to_string(task.outChannels), task.biasSymbol, "bank_f",
       std::to_string(task.width), std::to_string(task.planeBytes), "1", "0",
       "0"});
}

static void emitWideConvInputTable(std::string &out,
                                   const RuntimeTask &task) {
  emitWordTable(
      out, task.inputTable,
      {std::to_string(task.inChannels), task.weightSymbol, "bank_0",
       "0x" + llvm::utohexstr(task.inputAddr, true), "bank_4", "bank_6",
       std::to_string(task.weightLoadCtr), std::to_string(task.sliceLoadCtr),
       std::to_string(task.outChannels), task.biasSymbol, "bank_a",
       std::to_string(task.inputRowBytes / 2),
       std::to_string(task.planeBytes),
       std::to_string(std::max<int64_t>(task.outChannels / 8 - 1, 0)),
       std::to_string(wideWeightGroupCount(task.inChannels) * 32 - 1), "0"});
}

static void emitSplitInputTable(std::string &out, const RuntimeTask &task) {
  int64_t halfBytes = task.inputBytes / 2;
  int64_t chunkCtr = std::max<int64_t>(halfBytes / (8 * 32) - 1, 0);
  emitWordTable(out, task.inputTable,
                {"0x" + llvm::utohexstr(task.inputAddr, true), "bank_b",
                 "0x" + llvm::utohexstr(task.inputAddr + halfBytes, true),
                 "bank_c", std::to_string(chunkCtr), "0", "0", "0", "0", "0",
                 "0", "0", "0", "0", "0", "0"});
}

static void emitConvFilterTable(std::string &out, const RuntimeTask &task) {
  const bool narrow = useNarrowStride1Banks(task);
  const char *feBank = narrow ? "bank_8" : "bank_b";
  const char *foBank = narrow ? "bank_a" : "bank_c";
  const char *psBank = narrow ? "bank_6" : "bank_d";
  const char *biasBank = narrow ? "bank_5" : "bank_a";
  const char *inputCarrierBank =
      convInputCarrierBank(task);
  emitWordTable(out, task.filterTable,
                {std::to_string(task.inChannels),
                 std::to_string(task.outChannels), "bank_0",
                 inputCarrierBank, "0x270f",
                 std::to_string(task.inputRowBytes), feBank, foBank, psBank,
                 biasBank, std::to_string(task.inputRowBytes),
                 std::to_string(task.spatialNumel * 2), "0", "0", "0", "0"});
}

static void emitConvFilterStride2Table(std::string &out,
                                       const RuntimeTask &task) {
  emitWordTable(out, task.filterTable,
                {std::to_string(task.spatialNumel),
                 std::to_string(task.outChannels), "bank_0", "bank_1",
                 "0x270f", std::to_string(task.filterRowBytes), "bank_b",
                 "bank_c", "bank_d", "bank_a",
                 std::to_string(task.filterRowBytes),
                 std::to_string(task.spatialNumel * 2), "0", "0", "0", "0"});
}

static void emitConv0FilterTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.filterTable,
      {std::to_string(task.inChannels), std::to_string(task.outChannels),
       "bank_0", "bank_1", "0x270f", std::to_string(task.inputRowBytes),
       "bank_7", "0x270f", "0x270f", "bank_f",
       std::to_string(task.inputRowBytes), std::to_string(task.planeBytes), "0",
       "0", "0", "0"});
}

static void emitConv0PickFilterTable(std::string &out,
                                     const RuntimeTask &task) {
  // Reserve a non-overlapping source window [bank_5, bank_d) and result
  // window [bank_d, bank_f). bank_f stays reserved for conv0 bias.
  emitWordTable(
      out, task.filterTable,
      {std::to_string(task.inChannels), std::to_string(task.outChannels),
       "bank_0", "bank_1", "0x270f", std::to_string(task.inputRowBytes),
       "bank_5", "0x270f", "0x270f", "bank_f",
       std::to_string(task.inputRowBytes), std::to_string(task.planeBytes), "0",
       "0", "0", "0"});
}

static void emitWideConvFilterTable(std::string &out,
                                    const RuntimeTask &task) {
  emitWordTable(
      out, task.filterTable,
      {std::to_string(task.inChannels), std::to_string(task.outChannels),
       "bank_0", "bank_4", "bank_6", std::to_string(task.filterRowBytes),
       "bank_b", "bank_d", "bank_c", "bank_a",
       std::to_string(task.filterRowBytes),
       std::to_string(task.spatialNumel * 2),
       std::to_string(wideWeightGroupCount(task.inChannels)), "0", "0",
       "0"});
}

static void emitConvPostTable(std::string &out, const RuntimeTask &task) {
  const int64_t postSpatialNumel =
      task.descriptor && task.descriptor->fusedUpsample
          ? task.outputSpatialNumel
          : task.spatialNumel;
  const int64_t postChunkCtr =
      std::max<int64_t>(postSpatialNumel / 4 - 1, 0);
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_c", std::to_string(postChunkCtr), "8",
                 "bank_e", "bank_f", std::to_string(task.outChannels),
                 std::to_string(task.width), std::to_string(task.outputWidth),
                 "0", "0", "0", "0", "0", "0", "0"});
}

static void emitConvPostStride2Table(std::string &out,
                                     const RuntimeTask &task) {
  const int64_t postChunkCtr =
      std::max<int64_t>(task.outputSpatialNumel / 4 - 1, 0);
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_c", std::to_string(postChunkCtr), "8",
                 "bank_e", "bank_f", std::to_string(task.outChannels),
                 std::to_string(task.outputHeight),
                 std::to_string(task.outputWidth), "0", "0", "0", "0", "0",
                 "0", "0"});
}

static void emitSubsampleConvPostTable(std::string &out,
                                       const RuntimeTask &task) {
  const int64_t postChunkCtr =
      std::max<int64_t>(task.outputSpatialNumel / 4 - 1, 0);
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_c", std::to_string(postChunkCtr), "8",
                 "bank_e", "bank_f", std::to_string(task.outChannels),
                 std::to_string(task.height),
                 std::to_string(task.outputWidth), "0", "0", "0", "0", "0",
                 "0", "0"});
}

static void emitFusedPoolConvPostTable(std::string &out,
                                       const RuntimeTask &task) {
  const bool narrow = useNarrowStride1Banks(task);
  const char *inputEvenBank = narrow ? "bank_8" : "bank_b";
  const char *inputOddBank = narrow ? "bank_a" : "bank_c";
  emitWordTable(
      out, task.postTable,
      {inputEvenBank, inputOddBank,
       std::to_string(std::max<int64_t>(task.width - 1, 0)), "8", "bank_e",
       "bank_f", std::to_string(task.outChannels), std::to_string(task.width),
       std::to_string(task.outputWidth), "0", "0", "0", "0", "0", "0", "0"});
}

static void emitWideConvPostTable(std::string &out, const RuntimeTask &task) {
  const int64_t postChunkCtr =
      std::max<int64_t>(task.spatialNumel / 4 - 1, 0);
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_d", std::to_string(postChunkCtr), "8",
                 "bank_e", "bank_f", std::to_string(task.outChannels),
                 std::to_string(task.width), std::to_string(task.outputWidth),
                 "0", "0", "0", "0", "0", "0", "0"});
}

static void emitConv0PostTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.postTable,
      {"bank_7", "0x270f",
       std::to_string(std::max<int64_t>(task.outputWidth - 1, 0)), "8",
       "bank_b", "0x270f", std::to_string(task.outChannels),
       std::to_string(task.width), std::to_string(task.outputWidth), "0", "0",
       "0", "0", "0", "0", "0"});
}

static void emitConv0PickPostTable(std::string &out,
                                    const RuntimeTask &task) {
  // r1/pick is the native one-row decimation path. The posti loop count is
  // terminal-inclusive: ctr=126 executes exactly 128 output-row writes.
  emitWordTable(
      out, task.postTable,
      {"bank_5", "0x270f",
       std::to_string(std::max<int64_t>(task.outputHeight - 2, 0)), "8",
       "bank_d", "0x270f", std::to_string(task.outChannels),
       std::to_string(task.width), std::to_string(task.outputWidth), "0", "0",
       "0", "0", "0", "0", "0"});
}

static void emitConvOutputTable(std::string &out, const RuntimeTask &task) {
  // Slot [3] is the fixed eight-lane group width used by the teacher
  // output engine. Slot [4] below is the number of spatial groups minus one.
  // These are intentionally not the same value for small spatial tensors.
  constexpr int64_t outputLaneWidth = 8;
  emitWordTable(out, task.outputTable,
                {"bank_e", "bank_f",
                 "0x" + llvm::utohexstr(task.outputAddr, true),
                 std::to_string(outputLaneWidth),
                 std::to_string(std::max<int64_t>(
                     task.outputSpatialNumel / 8 - 1, 0)),
                 std::to_string(task.outChannels), "0", "0", "0", "0", "0",
                 "0", "0", "0", "0", "0"});
}

static void emitConv0OutputTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.outputTable,
      {"bank_b", "0x270f", "0x" + llvm::utohexstr(task.outputAddr, true), "8",
       std::to_string(
           std::max<int64_t>(task.outputSpatialNumel / 16 - 1, 0)),
       std::to_string(task.outChannels), "0", "0", "0", "0", "0", "0", "0",
       "0", "0", "0"});
}

static void emitConv0PickOutputTable(std::string &out,
                                     const RuntimeTask &task) {
  emitWordTable(
      out, task.outputTable,
      {"bank_d", "0x270f", "0x" + llvm::utohexstr(task.outputAddr, true), "8",
       std::to_string(
           std::max<int64_t>(task.outputSpatialNumel / 16 - 1, 0)),
       std::to_string(task.outChannels), "0", "0", "0", "0", "0", "0", "0",
       "0", "0", "0"});
}

static void emitCopyPostTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_c",
                 std::to_string(std::max<int64_t>(task.spatialNumel / 4 - 1, 0)),
                 "0", "bank_e", "bank_f", std::to_string(task.inChannels),
                 std::to_string(task.width), "0", "0", "0", "0", "0", "0",
                 "0", "0"});
}

static void emitCopyOutputTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(out, task.outputTable,
                {"bank_e", "bank_f",
                 "0x" + llvm::utohexstr(task.outputAddr, true), "8",
                 std::to_string(std::max<int64_t>(task.spatialNumel / 8 - 1, 0)),
                 std::to_string(task.inChannels), "0", "0", "0", "0", "0",
                 "0", "0", "0", "0", "0"});
}

static void emitPatchCopyInputTable(std::string &out,
                                    const RuntimeTask &task) {
  emitWordTable(
      out, task.inputTable,
      {"0x" + llvm::utohexstr(task.inputAddr, true), "bank_b",
       std::to_string(task.planeBytes),
       std::to_string(task.patchBytesPerChannel),
       std::to_string(task.inputRowBytes), std::to_string(task.patchRowBytes),
       std::to_string(task.patchRowChunksMinus1), std::to_string(task.height),
       std::to_string(task.inChannels),
       std::to_string(task.patchDataBytes / 16 - 1), "0", "0", "0", "0", "0",
       "0"});
}

static void emitPatchCopyPostTable(std::string &out,
                                   const RuntimeTask &task) {
  emitWordTable(out, task.postTable,
                {"bank_b", "bank_b", "0", "0", "bank_b", "bank_b",
                 std::to_string(task.inChannels), std::to_string(task.width),
                 "0", "0", "0", "0", "0", "0", "0", "0"});
}

static void emitPatchCopyOutputTable(std::string &out,
                                     const RuntimeTask &task) {
  if (task.isDestinationCopy) {
    emitWordTable(
        out, task.outputTable,
        {"bank_b", "bank_b", "0x" + llvm::utohexstr(task.outputAddr, true),
         std::to_string(task.patchDataBytes / 16 - 1), "0",
         std::to_string(task.inChannels),
         std::to_string(task.patchRowBytes),
         std::to_string(task.outputRowBytes),
         std::to_string(task.height),
         std::to_string(task.patchRowChunksMinus1), "0", "0", "0", "0", "0",
         "0"});
    return;
  }
  emitWordTable(
      out, task.outputTable,
      {"bank_b", "bank_b", "0x" + llvm::utohexstr(task.outputAddr, true),
       std::to_string(task.patchDataBytes / 16 - 1), "0",
       std::to_string(task.inChannels), "0", "0", "0", "0", "0", "0", "0",
       "0", "0", "0"});
}

static void emitPoolInputTable(std::string &out, const RuntimeTask &task) {
  int64_t inputCtr = std::max<int64_t>(task.inputBytes / (8 * 32) - 1, 0);
  emitWordTable(
      out, task.inputTable,
      {std::to_string(task.inChannels), "0x270f", "0",
       "0x" + llvm::utohexstr(task.inputAddr, true), "bank_1", "0x270f",
       "0x270f", std::to_string(inputCtr), std::to_string(task.inChannels),
       "0x270f", "0x270f", std::to_string(task.width),
       std::to_string(task.width * task.width * 2), "0", "0", "0"});
}

static void emitPoolFilterTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.filterTable,
      {std::to_string(task.inChannels), std::to_string(task.outChannels),
       "0x270f", "bank_1", "0x270f", std::to_string(task.width * 2),
       "0x270f", "0x270f", "0x270f", "0x270f", std::to_string(task.width),
       std::to_string(task.width * task.width * 2), "0", "0", "0", "0"});
}

static void emitPoolPostTable(std::string &out, const RuntimeTask &task) {
  emitWordTable(
      out, task.postTable,
      {"bank_1", "0x270f",
       std::to_string(std::max<int64_t>(task.width * task.width * 2 - 1, 0)),
       "8", "bank_c", "0x270f", std::to_string(task.outChannels),
       std::to_string(task.width), std::to_string(task.outputWidth), "0", "0",
       "0", "0", "0", "0", "0"});
}

static void emitPoolOutputTable(std::string &out, const RuntimeTask &task) {
  int64_t outputLoop = std::max<int64_t>(task.outputSpatialNumel / 8, 1);
  emitWordTable(
      out, task.outputTable,
      {"bank_c", "bank_e", "0x" + llvm::utohexstr(task.outputAddr, true),
       std::to_string(outputLoop),
       std::to_string(std::max<int64_t>(task.width * task.width - 1, 0)),
       std::to_string(task.inChannels), "0", "0", "0", "0", "0", "0", "0",
       "0", "0", "0"});
}
static void emitTeacherRegisterClear(std::string &out) {
  for (int i = 0; i < 16; ++i)
    out += "  copyi  $r" + std::to_string(i) + ",0\n";
  for (int i = 0; i < 16; ++i)
    out += "  copyui $r" + std::to_string(i) + ",0\n";
}

static void emitPreamble(std::string &out, StringRef modelName) {
  out += "# GSNN assembly generated from MLIR\n";
  out += "# model: " + modelName.str() + "\n\n";
  out += ".def ddr_base,0x000000\n";
  out += ".def ddr_weight_offset,0x000000\n";
  out += ".def ddr_input_offset,0x04000000\n";
  out += ".def ddr_input_num,1\n";
  out += ".def ddr_output_offset,0x0A000000\n";
  out += ".def ddr_output_num,0\n";
  out += ".def ddr_temp_offset,0x06800000\n";
  for (int i = 0; i < 16; ++i) {
    SmallString<16> line;
    llvm::raw_svector_ostream os(line);
    os << ".def bank_" << llvm::format_hex_no_prefix(i, 1) << ",0x"
       << llvm::format_hex_no_prefix(i * 0x4000, 5) << "\n";
    out += line.str().str();
  }
  for (int i = 0; i < 8; ++i)
    out += ".initial $g" + std::to_string(i) + ",0\n";
  out += ".initial $g8,ddr_base\n";
  out += ".initial $g9,ddr_weight_offset\n";
  out += ".initial $g10,ddr_input_offset\n";
  out += ".initial $g11,ddr_input_num\n";
  out += ".initial $g12,ddr_temp_offset\n";
  out += ".initial $g13,ddr_output_offset\n";
  out += ".initial $g14,ddr_output_num\n";
  out += ".initial $ctl,0xfc\n";
  out += "# .memory is owned by weights_bundle.s\n\n";
}

static StringRef selectTeacherRuntimeResource(StringRef filename,
                                              bool teacherRuntimeStyle) {
  if (!teacherRuntimeStyle)
    return filename;
  if (filename == "output_main_conv0_s1.s")
    return "output_main_conv0_s1_teacher_style.s";
  if (filename == "f_glb_ps_K3x3_pp_s1_b.s")
    return "f_glb_ps_K3x3_pp_s1_b_teacher_style.s";
  if (filename == "f_glb_ps_K1x1_pp_b.s")
    return "f_glb_ps_K1x1_pp_b_teacher_style.s";
  if (filename == "i_conv0_s1_d_ss_w_b.s")
    return "i_conv0_s1_d_ss_w_b_teacher_style.s";
  if (filename == "i_pp_d_w_b.s")
    return "i_pp_d_w_b_teacher_style.s";
  if (filename == "i_pp_d.s")
    return "i_pp_d_teacher_style.s";
  if (filename == "i_wv_glb_1bank_d_w_K3x3_b.s")
    return "i_wv_glb_1bank_d_w_K3x3_b_teacher_style.s";
  return filename;
}

static LogicalResult appendResource(std::string &out, StringRef resourceDir,
                                    StringRef filename,
                                    llvm::StringSet<> &included) {
  if (filename.empty() || included.contains(filename))
    return success();
  SmallString<256> path(resourceDir);
  llvm::sys::path::append(path, filename);
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    llvm::errs() << "gsnn-emit-assembly: cannot read resource " << path << "\n";
    return failure();
  }
  out += "# resource: " + filename.str() + "\n";
  out += (*buffer)->getBuffer().str();
  if (out.empty() || out.back() != '\n')
    out += "\n";
  out += "\n";
  included.insert(filename);
  return success();
}

static LogicalResult emitInputTableForTask(std::string &out,
                                           const RuntimeTask &task) {
  switch (task.inputTableEmitter) {
  case TableEmitterKind::ConvInput:
    emitConvInputTable(out, task);
    return success();
  case TableEmitterKind::Conv0Input:
    emitConv0InputTable(out, task);
    return success();
  case TableEmitterKind::WideConvInput:
    emitWideConvInputTable(out, task);
    return success();
  case TableEmitterKind::SplitInput:
    emitSplitInputTable(out, task);
    return success();
  case TableEmitterKind::PoolInput:
    emitPoolInputTable(out, task);
    return success();
  case TableEmitterKind::PatchCopyInput:
    emitPatchCopyInputTable(out, task);
    return success();
  default:
    llvm::errs() << "gsnn-emit-assembly: task '" << task.blockName
                 << "' has no valid input table emitter\n";
    return failure();
  }
}

static LogicalResult emitFilterTableForTask(std::string &out,
                                            const RuntimeTask &task) {
  switch (task.filterTableEmitter) {
  case TableEmitterKind::None:
    return success();
  case TableEmitterKind::ConvFilter:
    emitConvFilterTable(out, task);
    return success();
  case TableEmitterKind::ConvFilterStride2:
    emitConvFilterStride2Table(out, task);
    return success();
  case TableEmitterKind::Conv0Filter:
    emitConv0FilterTable(out, task);
    return success();
  case TableEmitterKind::Conv0PickFilter:
    emitConv0PickFilterTable(out, task);
    return success();
  case TableEmitterKind::WideConvFilter:
    emitWideConvFilterTable(out, task);
    return success();
  case TableEmitterKind::PoolFilter:
    emitPoolFilterTable(out, task);
    return success();
  default:
    llvm::errs() << "gsnn-emit-assembly: task '" << task.blockName
                 << "' has no valid filter table emitter\n";
    return failure();
  }
}

static LogicalResult emitPostTableForTask(std::string &out,
                                          const RuntimeTask &task) {
  switch (task.postTableEmitter) {
  case TableEmitterKind::ConvPost:
    emitConvPostTable(out, task);
    return success();
  case TableEmitterKind::ConvPostStride2:
    emitConvPostStride2Table(out, task);
    return success();
  case TableEmitterKind::SubsampleConvPost:
    emitSubsampleConvPostTable(out, task);
    return success();
  case TableEmitterKind::FusedPoolConvPost:
    emitFusedPoolConvPostTable(out, task);
    return success();
  case TableEmitterKind::WideConvPost:
    emitWideConvPostTable(out, task);
    return success();
  case TableEmitterKind::Conv0Post:
    emitConv0PostTable(out, task);
    return success();
  case TableEmitterKind::Conv0PickPost:
    emitConv0PickPostTable(out, task);
    return success();
  case TableEmitterKind::PoolPost:
    emitPoolPostTable(out, task);
    return success();
  case TableEmitterKind::CopyPost:
    emitCopyPostTable(out, task);
    return success();
  case TableEmitterKind::PatchCopyPost:
    emitPatchCopyPostTable(out, task);
    return success();
  default:
    llvm::errs() << "gsnn-emit-assembly: task '" << task.blockName
                 << "' has no valid post table emitter\n";
    return failure();
  }
}

static LogicalResult emitOutputTableForTask(std::string &out,
                                            const RuntimeTask &task) {
  switch (task.outputTableEmitter) {
  case TableEmitterKind::ConvOutput:
    emitConvOutputTable(out, task);
    return success();
  case TableEmitterKind::Conv0Output:
    emitConv0OutputTable(out, task);
    return success();
  case TableEmitterKind::Conv0PickOutput:
    emitConv0PickOutputTable(out, task);
    return success();
  case TableEmitterKind::PoolOutput:
    emitPoolOutputTable(out, task);
    return success();
  case TableEmitterKind::CopyOutput:
    emitCopyOutputTable(out, task);
    return success();
  case TableEmitterKind::PatchCopyOutput:
    emitPatchCopyOutputTable(out, task);
    return success();
  default:
    llvm::errs() << "gsnn-emit-assembly: task '" << task.blockName
                 << "' has no valid output table emitter\n";
    return failure();
  }
}

static FailureOr<std::vector<std::string>>
extractEmittedTableWords(StringRef text, StringRef label) {
  const std::string marker = label.str() + ":\n";
  size_t begin = text.find(marker);
  if (begin == StringRef::npos)
    return failure();
  begin += marker.size();
  const size_t alignEnd = text.find(".balign", begin);
  const size_t textEnd = text.find("\n.text", begin);
  size_t end = StringRef::npos;
  if (alignEnd != StringRef::npos)
    end = alignEnd;
  if (textEnd != StringRef::npos && (end == StringRef::npos || textEnd < end))
    end = textEnd;
  if (end == StringRef::npos)
    return failure();

  std::vector<std::string> words;
  std::istringstream body(text.substr(begin, end - begin).str());
  std::string line;
  constexpr StringLiteral prefix = "  .word ";
  while (std::getline(body, line)) {
    if (line.compare(0, prefix.size(), prefix) == 0)
      words.push_back(line.substr(prefix.size()));
  }
  return words;
}

static LogicalResult contractFailure(const RuntimeTask &task,
                                     const std::string &message) {
  llvm::errs() << "gsnn-emit-assembly: engine contract failure for '"
               << task.blockName << "': " << message << "\n";
  return failure();
}

static LogicalResult verifyEmittedTaskContracts(
    const std::vector<RuntimeTask> &tasks, StringRef assembly) {
  for (const RuntimeTask &task : tasks) {
    auto inputWords =
        extractEmittedTableWords(assembly, task.inputTable);
    auto postWords = extractEmittedTableWords(assembly, task.postTable);
    auto outputWords =
        extractEmittedTableWords(assembly, task.outputTable);
    if (failed(inputWords) || failed(postWords) || failed(outputWords))
      return contractFailure(task, "missing input, post, or output table");
    auto padTable = [&](std::vector<std::string> &words) -> bool {
      if (words.size() > 16)
        return false;
      words.resize(16, "0");
      return true;
    };
    if (!padTable(*inputWords) || !padTable(*postWords) ||
        !padTable(*outputWords))
      return contractFailure(task, "engine tables must contain at most 16 words");

    const std::string expectedChannels = std::to_string(task.outChannels);
    if ((*postWords)[6] != expectedChannels ||
        (*outputWords)[5] != expectedChannels)
      return contractFailure(
          task, "post/output output_channels disagree with task contract");

    if (task.isPatchCopy) {
      const std::string expectedOutputAddress =
          "0x" + llvm::utohexstr(task.outputAddr, true);
      if ((*inputWords)[8] != expectedChannels ||
          (*inputWords)[9] != (*outputWords)[3])
        return contractFailure(
            task, "patch input channel/byte contract disagrees with output");
      if ((*postWords)[4] != (*outputWords)[0] ||
          (*postWords)[5] != (*outputWords)[1])
        return contractFailure(
            task, "patch post output bank != output input bank");
      if ((*outputWords)[2] != expectedOutputAddress)
        return contractFailure(
            task, "patch output target address != task output address");
      continue;
    }

    std::vector<std::string> filterWords;
    if (task.filterTableEmitter != TableEmitterKind::None) {
      auto words = extractEmittedTableWords(assembly, task.filterTable);
      if (failed(words))
        return contractFailure(task, "missing filter table");
      filterWords = *words;
      if (filterWords.size() > 16)
        return contractFailure(task,
                               "filter table must contain at most 16 words");
      filterWords.resize(16, "0");
      if (task.filterTableEmitter == TableEmitterKind::ConvFilterStride2) {
        if (filterWords[0] != std::to_string(task.spatialNumel))
          return contractFailure(
              task, "filter.spatial_numel != task input spatial numel");
      } else if (filterWords[0] != (*inputWords)[0]) {
        return contractFailure(
            task, "input.in_channels != filter.in_channels");
      }
      if (filterWords[1] != (*postWords)[6])
        return contractFailure(
            task, "filter.out_channels != post.out_channels");
    } else if ((*postWords)[6] != (*outputWords)[5]) {
      return contractFailure(task,
                             "copy post.out_channels != output.out_channels");
    }

    if (!filterWords.empty()) {
      if (task.filterTableEmitter == TableEmitterKind::PoolFilter) {
        if (filterWords[3] != (*postWords)[0])
          return contractFailure(
              task, "pool filter output bank != post input bank");
      } else if (filterWords[6] != (*postWords)[0] ||
                 filterWords[7] != (*postWords)[1]) {
        return contractFailure(
            task, "filter output banks != post input banks");
      }
    }

    if (task.postTableEmitter == TableEmitterKind::PoolPost) {
      if ((*postWords)[4] != (*outputWords)[0])
        return contractFailure(
            task, "pool post output bank != output input bank");
    } else if ((*postWords)[4] != (*outputWords)[0] ||
               (*postWords)[5] != (*outputWords)[1]) {
      return contractFailure(
          task, "post output banks != output input banks");
    }

    const std::string expectedOutputAddress =
        "0x" + llvm::utohexstr(task.outputAddr, true);
    if ((*outputWords)[2] != expectedOutputAddress)
      return contractFailure(task,
                             "output target address != task output address");
  }
  return success();
}

static void emitPatchCopyInputHelper(std::string &out) {
  out += "L.f_patch_copy_input_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "  copyi  $r5,0\n";
  out += "L.patch_copy_channel_begin:\n";
  out += "  ld     $r3,$r2,2\n";
  out += "  mul    $r3,$r5,$r3\n";
  out += "  ld     $base1,$r2,0\n";
  out += "  add    $base1,$base1,$r3\n";
  out += "  ld     $r3,$r2,3\n";
  out += "  mul    $r3,$r5,$r3\n";
  out += "  ld     $base0,$r2,1\n";
  out += "  add    $base0,$base0,$r3\n";
  out += "  copyi  $r6,0\n";
  out += "L.patch_copy_row_begin:\n";
  out += "  ld     $ctr,$r2,6\n";
  out += "  copyi  $incr0,16\n";
  out += "  copyi  $incr1,16\n";
  out += "  inputi fp16,normal,0\n";
  out += "  ld     $r3,$r2,4\n";
  out += "  ld     $r4,$r2,5\n";
  out += "  sub    $r3,$r3,$r4\n";
  out += "  add    $base1,$base1,$r3\n";
  out += "  addi   $r6,$r6,1\n";
  out += "  ld     $r3,$r2,7\n";
  out += "  sub    $r1,$r3,$r6\n";
  out += "  ja     gt,$r1,L.patch_copy_row_begin\n";
  out += "  addi   $r5,$r5,1\n";
  out += "  ld     $r3,$r2,8\n";
  out += "  sub    $r1,$r3,$r5\n";
  out += "  ja     gt,$r1,L.patch_copy_channel_begin\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n\n";
}

static void emitPatchCopyPostHelper(std::string &out) {
  out += "L.f_patch_copy_post_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "  wait   eq,$g4\n";
  out += "  wait   ne,$g2\n";
  out += "  copyi  $g2,0\n";
  out += "  copyi  $g4,1\n";
  out += "  wait   ne,$g5\n";
  out += "  copyi  $g5,0\n";
  out += "  copyi  $g3,0\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n\n";
}

static void emitPatchCopyOutputHelper(std::string &out) {
  out += "L.f_patch_copy_output_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "  wait   ne,$g4\n";
  out += "  ld     $base1,$r2,0\n";
  out += "  ld     $base0,$r2,2\n";
  out += "  ld     $ctr,$r2,3\n";
  out += "  copyi  $incr0,16\n";
  out += "  copyi  $incr1,16\n";
  out += "  outputi fp16\n";
  out += "  copyi  $g4,0\n";
  out += "  copyi  $g5,1\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n\n";
}

static void emitPatchCopyDestinationOutputHelper(std::string &out) {
  out += "L.f_patch_copy_dest_output_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "  wait   ne,$g4\n";
  out += "  ld     $base1,$r2,0\n";
  out += "  ld     $base0,$r2,2\n";
  out += "  copyi  $r6,0\n";
  out += "L.patch_copy_dest_row_begin:\n";
  out += "  ld     $ctr,$r2,9\n";
  out += "  copyi  $incr0,16\n";
  out += "  copyi  $incr1,16\n";
  out += "  outputi fp16\n";
  out += "  ld     $r3,$r2,7\n";
  out += "  ld     $r4,$r2,6\n";
  out += "  sub    $r3,$r3,$r4\n";
  out += "  add    $base0,$base0,$r3\n";
  out += "  addi   $r6,$r6,1\n";
  out += "  ld     $r3,$r2,8\n";
  out += "  sub    $r1,$r3,$r6\n";
  out += "  ja     gt,$r1,L.patch_copy_dest_row_begin\n";
  out += "  copyi  $g4,0\n";
  out += "  copyi  $g5,1\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n\n";
}
static void trimTrailingDataPadding(std::string &out) {
  while (!out.empty()) {
    size_t end = out.size();
    while (end > 0 && (out[end - 1] == '\n' || out[end - 1] == '\r'))
      --end;
    if (end == 0) {
      out.clear();
      break;
    }
    size_t begin = out.rfind('\n', end - 1);
    begin = begin == std::string::npos ? 0 : begin + 1;
    StringRef line(out.data() + begin, end - begin);
    line = line.trim();
    const bool removable = line.empty() || line == ".balign 64" ||
                           line == ".word 0" || line == ".word 0x0" ||
                           line == ".word 0x00000000";
    if (!removable)
      break;
    out.resize(begin);
  }
  if (!out.empty() && out.back() != '\n')
    out.push_back('\n');
}

static void emitTeacherCommonStart(std::string &out) {
  out += "  wait   eq,$g15\n";
  emitTeacherRegisterClear(out);
  out += "  copyi  $r0,0x0FF8\n";
}

static void emitTeacherGlobalFrameInit(std::string &out) {
  out += "  st     $g14,$r0,7\n";
  out += "  st     $g13,$r0,6\n";
  out += "  st     $g12,$r0,5\n";
  out += "  st     $g11,$r0,4\n";
  out += "  st     $g10,$r0,3\n";
  out += "  st     $g8,$r0,2\n";
  out += "  st     $g9,$r0,1\n";
}

static void emitTeacherTerminal(std::string &out, StringRef /*doneLabel*/,
                                StringRef jumpRegister) {
  out += "L.l_loop_to_death_:\n";
  out += "  ja     always," + jumpRegister.str() + ",L.l_loop_to_death_\n";
  out += "L._stop:\n";
  out += "  ja     always,$r0,0x0\n\n";
}

static LogicalResult emitInputEngine(std::string &out,
                                    const std::vector<RuntimeTask> &tasks,
                                    bool teacherRuntimeStyle) {
  out += ".engine input\n.data\n.balign 64\n";
  for (const RuntimeTask &task : tasks)
    if (failed(emitInputTableForTask(out, task)))
      return failure();
  trimTrailingDataPadding(out);
  out += teacherRuntimeStyle ? "\n.text\nL._start:\n"
                            : "\n.text\nL.input_runtime_start:\n";
  if (!teacherRuntimeStyle) {
    out += "  wait   eq,$g15\n";
    out += "  copyi  $r0,0x0FF8\n";
    out += "  copyi  $spec,0\n";
    for (size_t i = 0; i < tasks.size(); ++i) {
      out += "  copyi  $r2," + tasks[i].inputTable + "\n";
      out += "  calla  $r1," + tasks[i].inputEntry + "\n";
      out += "  copyi  $g0,1\n";
      out += "  wait   ne,$g6\n";
      if (i + 1 < tasks.size())
        out += "  copyi  $g6,0\n";
    }
    out += "  copyui $g15,0x4000\n";
    out += "L.input_runtime_done:\n";
    out += "  ja     always,$r1,L.input_runtime_done\n\n";
  } else {
    emitTeacherCommonStart(out);
    out += "  copyi  $r2,0\n";
    emitTeacherGlobalFrameInit(out);
    out += "  copyi  $g15,1\n";
    out += "  ld     $r15,$r0,2\n";
    out += "  copyi  $r15,2\n";
    for (size_t i = 0; i < tasks.size(); ++i) {
      out += "  wait   ne,$g6\n";
      out += "  copyi  $g6,0\n";
      if (i == 0) {
        out += "  subi   $r0,$r0,2\n";
        out += "  copyi  $r1,1\n";
        out += "  st     $r1,$r0,1\n";
      } else {
        out += "  ld     $r1,$r0,0\n";
        out += "  subi   $r1,$r1,1\n";
        out += "  st     $r1,$r0,0\n";
        out += "  addi   $r2,$r2,0x10\n";
        out += "  subi   $r0,$r0,6\n";
        out += "  st     $r3,$r0,5\n";
        out += "  st     $r3,$r0,4\n";
        out += "  st     $r8,$r0,3\n";
        out += "  st     $r9,$r0,2\n";
        out += "  st     $r10,$r0,1\n";
      }
      out += "  calla  $r1," + tasks[i].inputEntry + "\n";
      out += i + 1 == tasks.size() ? "  addi   $r0,$r0,2\n"
                                   : "  addi   $r0,$r0,6\n";
      out += "  copyi  $g0,1\n";
    }
    emitTeacherTerminal(out, "L.input_runtime_done", "$r1");
  }
  if (std::any_of(tasks.begin(), tasks.end(), [](const RuntimeTask &task) {
        return task.isPatchCopy;
      }))
    emitPatchCopyInputHelper(out);
  return success();
}

static void emitSplitHelpers(std::string &out) {
  out += "L.f_input_split_tensor_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "  ld     $base1,$r2,0\n";
  out += "  ld     $base0,$r2,1\n";
  out += "  ld     $ctr,$r2,4\n";
  out += "  subi   $r0,$r0,4\n";
  out += "  st     $ctr,$r0,3\n";
  out += "  st     $base0,$r0,2\n";
  out += "  st     $base1,$r0,1\n";
  out += "  calla  $r1,L.f_input_split_slices_be\n";
  out += "  addi   $r0,$r0,4\n";
  out += "  ld     $base1,$r2,2\n";
  out += "  ld     $base0,$r2,3\n";
  out += "  ld     $ctr,$r2,4\n";
  out += "  subi   $r0,$r0,4\n";
  out += "  st     $ctr,$r0,3\n";
  out += "  st     $base0,$r0,2\n";
  out += "  st     $base1,$r0,1\n";
  out += "  calla  $r1,L.f_input_split_slices_be\n";
  out += "  addi   $r0,$r0,4\n";
  out += "L.f_input_split_tensor_en:\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n";
  out += "L.f_input_split_slices_be:\n";
  out += "  st     $r1,$r0,0\n";
  out += "L.9200_forinit_:\n";
  out += "  copyi  $r7,0\n";
  out += "L.9200_forbegin_:\n";
  out += "  ld     $base0,$r0,2\n";
  out += "  copy   $r3,$r7\n";
  out += "  shli   $r3,$r3,18\n";
  out += "  add    $base0,$base0,$r3\n";
  out += "  copyi  $incr0,32\n";
  out += "  copyi  $incr1,32\n";
  out += "  ld     $ctr,$r0,3\n";
  out += "  inputi fp16,normal,1\n";
  out += "L.9200_forend_:\n";
  out += "  addi   $r7,$r7,1\n";
  out += "  copyi  $r1,8\n";
  out += "  sub    $r1,$r1,$r7\n";
  out += "  ja     gt,$r1,L.9200_forbegin_\n";
  out += "L.f_input_split_slices_en:\n";
  out += "  ld     $r1,$r0,0\n";
  out += "  j      always,$r1,$r1\n\n";
}

static LogicalResult emitFilterEngine(std::string &out,
                                     const std::vector<RuntimeTask> &tasks,
                                     bool teacherRuntimeStyle) {
  out += ".engine filter\n.data\n.balign 64\n";
  for (const RuntimeTask &task : tasks)
    if (failed(emitFilterTableForTask(out, task)))
      return failure();
  trimTrailingDataPadding(out);
  out += teacherRuntimeStyle ? "\n.text\nL._start:\n"
                            : "\n.text\nL.filter_runtime_start:\n";
  out += "  wait   eq,$g15\n";
  emitTeacherRegisterClear(out);
  out += "  copyi  $r0,0x0FF8\n";
  if (teacherRuntimeStyle) {
    bool firstIsConv0 = !tasks.empty() && !tasks.front().isCopy &&
                        tasks.front().inChannels <= 3;
    out += firstIsConv0 ? "  copyi  $r15,0x00F8\n"
                        : "  copyi  $r15,0x0000\n";
  } else {
    out += "  copyi  $r15,0x0000\n";
  }
  for (size_t index = 0; index < tasks.size(); ++index) {
    const RuntimeTask &task = tasks[index];
    out += "  wait   ne,$g0\n";
    if (!task.isCopy) {
      out += "  subi   $r0,$r0,5\n";
      out += "  st     $r3,$r0,1\n";
      out += "  calla  $r1," + task.filterEntry + "\n";
      out += "  addi   $r0,$r0,5\n";
      out += "  copyi  $g0,0\n";
      if (!teacherRuntimeStyle || index + 1 < tasks.size()) {
        out += "  ld     $r1,$r0,0\n";
        out += "  subi   $r1,$r1,1\n";
        out += "  st     $r1,$r0,0\n";
        out += "  addi   $r2,$r2,0x10\n";
        out += "  copyi  $r15,0\n";
      }
    } else {
      out += "  copyi  $g2,1\n";
      out += "  copyi  $g3,1\n";
      out += "  copyi  $g0,0\n";
    }
  }
  if (teacherRuntimeStyle) {
    emitTeacherTerminal(out, "L.filter_runtime_done", "$r1");
  } else {
    out += "L.filter_runtime_done:\n";
    out += "  ja     always,$r0,L.filter_runtime_done\n\n";
  }
  return success();
}

static LogicalResult emitPostEngine(std::string &out,
                                    const std::vector<RuntimeTask> &tasks,
                                    bool teacherRuntimeStyle) {
  out += ".engine post\n.data\n.balign 64\n";
  for (const RuntimeTask &task : tasks)
    if (failed(emitPostTableForTask(out, task)))
      return failure();
  trimTrailingDataPadding(out);
  out += teacherRuntimeStyle ? "\n.text\nL._start:\n"
                            : "\n.text\nL.post_runtime_start:\n";
  if (!teacherRuntimeStyle) {
    out += "  wait   eq,$g15\n";
    out += "  copyi  $r0,0x0FF8\n";
    out += "  copyi  $spec,0\n";
    for (const RuntimeTask &task : tasks) {
      out += "  copyi  $r2," + task.postTable + "\n";
      out += "  calla  $r1," + task.postEntry + "\n";
    }
    out += "L.post_runtime_done:\n";
    out += "  ja     always,$r1,L.post_runtime_done\n\n";
  } else {
    emitTeacherCommonStart(out);
    for (size_t index = 0; index < tasks.size(); ++index) {
      if (index == 0) {
        out += "  subi   $r0,$r0,2\n";
        out += "  copyi  $r1,1\n";
        out += "  st     $r1,$r0,1\n";
      } else {
        out += "  ld     $r1,$r0,0\n";
        out += "  subi   $r1,$r1,1\n";
        out += "  st     $r1,$r0,0\n";
        out += "  addi   $r2,$r2,0x10\n";
        out += "  subi   $r0,$r0,2\n";
        out += "  copyi  $r1,1\n";
        out += "  st     $r1,$r0,1\n";
      }
      out += "  calla  $r1," + tasks[index].postEntry + "\n";
      out += "  addi   $r0,$r0,2\n";
    }
    emitTeacherTerminal(out, "L.post_runtime_done", "$r1");
  }
  if (std::any_of(tasks.begin(), tasks.end(), [](const RuntimeTask &task) {
        return task.isPatchCopy;
      }))
    emitPatchCopyPostHelper(out);
  return success();
}

static LogicalResult emitOutputEngine(std::string &out,
                                     const std::vector<RuntimeTask> &tasks,
                                     bool teacherRuntimeStyle) {
  out += ".engine output\n.data\n.balign 64\n";
  for (const RuntimeTask &task : tasks)
    if (failed(emitOutputTableForTask(out, task)))
      return failure();
  trimTrailingDataPadding(out);
  out += teacherRuntimeStyle ? "\n.text\nL._start:\n"
                            : "\n.text\nL.output_runtime_start:\n";
  if (!teacherRuntimeStyle) {
    out += "  wait   eq,$g15\n";
    out += "  copyi  $r0,0x0FF8\n";
    out += "  copyi  $spec,0\n";
    for (const RuntimeTask &task : tasks) {
      out += "  copyi  $r2," + task.outputTable + "\n";
      out += "  calla  $r1," + task.outputEntry + "\n";
      out += "  copyi  $g6,1\n";
    }
    out += "L.output_runtime_done:\n";
    out += "  ja     always,$r1,L.output_runtime_done\n\n";
  } else {
    emitTeacherCommonStart(out);
    out += "  copyi  $r2,0\n";
    emitTeacherGlobalFrameInit(out);
    out += "  copyi  $g6,1\n";
    out += "  ld     $r15,$r0,2\n";
    out += "  copyi  $r15,2\n";
    for (size_t index = 0; index < tasks.size(); ++index) {
      out += "  wait   eq,$g6\n";
      out += "  subi   $r0,$r0,2\n";
      out += "  copyi  $r1,1\n";
      out += "  st     $r1,$r0,1\n";
      out += "  calla  $r1," + tasks[index].outputEntry + "\n";
      out += "  addi   $r0,$r0,2\n";
      if (index + 1 < tasks.size()) {
        out += "  copyi  $g6,1\n";
        out += "  ld     $r1,$r0,0\n";
        out += "  subi   $r1,$r1,1\n";
        out += "  st     $r1,$r0,0\n";
        out += "  addi   $r2,$r2,0x10\n";
      }
    }
    out += "  ja     always,$r0,L.output_runtime_halt\n\n";
  }
  if (std::any_of(tasks.begin(), tasks.end(), [](const RuntimeTask &task) {
        return task.isPatchCopy && !task.isDestinationCopy;
      }))
    emitPatchCopyOutputHelper(out);
  if (std::any_of(tasks.begin(), tasks.end(), [](const RuntimeTask &task) {
        return task.isDestinationCopy;
      }))
    emitPatchCopyDestinationOutputHelper(out);
  return success();
}

static LogicalResult emitExpectSections(std::string &out, func::FuncOp func,
                                        StringRef expectGoldenDir) {
  auto returnOp = dyn_cast<func::ReturnOp>(func.getBody().front().getTerminator());
  if (!returnOp) {
    func.emitError("expected golden emission requires func.return");
    return failure();
  }
  if (returnOp.getNumOperands() == 0) {
    func.emitError("expected golden emission requires at least one output");
    return failure();
  }

  llvm::SmallString<256> orderPath(expectGoldenDir);
  llvm::sys::path::append(orderPath, "expect-order.txt");
  auto orderBufferOrError = llvm::MemoryBuffer::getFile(orderPath);
  if (!orderBufferOrError) {
    func.emitError("cannot read independent expected golden order: ")
        << orderPath << ": " << orderBufferOrError.getError().message();
    return failure();
  }
  std::vector<std::string> expectedFiles;
  StringRef orderText = orderBufferOrError.get()->getBuffer();
  while (!orderText.empty()) {
    auto split = orderText.split('\n');
    StringRef line = split.first.trim();
    orderText = split.second;
    if (line.empty() || line.starts_with("#"))
      continue;
    if (llvm::sys::path::filename(line) != line || line.contains("\\")) {
      func.emitError("invalid independent expected golden filename: ") << line;
      return failure();
    }
    expectedFiles.push_back(line.str());
  }
  if (expectedFiles.size() != returnOp.getNumOperands()) {
    func.emitError("independent expected golden order count mismatch: ")
        << "outputs=" << returnOp.getNumOperands()
        << ", order entries=" << expectedFiles.size();
    return failure();
  }

  size_t outputIndex = 0;
  for (Value value : returnOp.getOperands()) {
    auto tensorType = getTensorType(value);
    if (failed(tensorType)) {
      func.emitError("expected golden output is not a static rank-4 tensor");
      return failure();
    }
    auto address = getTensorAddress(value);
    if (failed(address)) {
      func.emitError("expected golden output has no gsnn.address");
      return failure();
    }

    llvm::SmallString<256> expectedPath(expectGoldenDir);
    llvm::sys::path::append(expectedPath, expectedFiles[outputIndex]);
    auto bufferOrError = llvm::MemoryBuffer::getFile(expectedPath);
    if (!bufferOrError) {
      func.emitError("cannot read independent expected golden: ")
          << expectedPath << ": " << bufferOrError.getError().message();
      return failure();
    }
    StringRef bytes = bufferOrError.get()->getBuffer();
    const uint64_t expectedBytes =
        static_cast<uint64_t>(tensorType->getNumElements()) * 2;
    if (bytes.size() != expectedBytes) {
      func.emitError("independent expected golden size mismatch: ")
          << expectedPath << ": expected " << expectedBytes << " bytes, got "
          << bytes.size();
      return failure();
    }
    if ((bytes.size() & 1) != 0) {
      func.emitError("independent expected golden is not halfword aligned: ")
          << expectedPath;
      return failure();
    }

    out += "\n.expect 0x";
    out += llvm::utohexstr(static_cast<uint64_t>(*address), true);
    out += "\n# independent golden: ";
    out += std::string(expectedPath.str());
    out += "\n";
    for (size_t offset = 0; offset < bytes.size(); offset += 2) {
      const uint16_t halfword =
          static_cast<uint8_t>(bytes[offset]) |
          (static_cast<uint16_t>(static_cast<uint8_t>(bytes[offset + 1])) << 8);
      std::string hex = llvm::utohexstr(halfword, true);
      out += "  .hword 0x";
      out.append(4 - std::min<size_t>(hex.size(), 4), '0');
      out += hex;
      out += "\n";
    }
    ++outputIndex;
  }
  return success();
}

static void replaceAll(std::string &text, const std::string &from,
                        const std::string &to) {
  size_t offset = 0;
  while ((offset = text.find(from, offset)) != std::string::npos) {
    text.replace(offset, from.size(), to);
    offset += to.size();
  }
}

static LogicalResult rewriteTeacherSymbolContract(
    std::string &out, const std::vector<RuntimeTask> &tasks) {
  for (const RuntimeTask &task : tasks) {
    for (const std::string &label :
         {task.inputTable, task.filterTable, task.postTable, task.outputTable}) {
      if (label.empty())
        continue;
      const std::string marker = label + ":\n";
      if (out.find(marker) == std::string::npos)
        continue;
      replaceAll(out, marker, "# task-table " + label + "\n");
    }
  }

  for (StringRef engine : {"input", "filter", "post", "output"}) {
    const std::string marker =
        ".engine " + engine.str() + "\n.data\n.balign 64\n";
    const size_t offset = out.find(marker);
    if (offset == std::string::npos) {
      llvm::errs() << "gsnn-emit-assembly: cannot rewrite teacher data symbol "
                   << "for missing engine " << engine << "\n";
      return failure();
    }
    out.insert(offset + marker.size(), "L.var_table:\n");
  }
  return success();
}

static LogicalResult emitFunctionAssembly(func::FuncOp func,
                                          StringRef resourceDir,
                                          StringRef expectGoldenDir,
                                          bool teacherRuntimeStyle,
                                          std::string &out) {
  std::vector<RuntimeTask> tasks;
  bool hasCopy = false;
  for (Operation &op : func.getBody().front()) {
    if (isa<gsnnisa::ConvOp>(op)) {
      auto task = buildConvTask(&op);
      if (failed(task)) {
        op.emitError("cannot build legacy conv runtime task");
        return failure();
      }
      tasks.push_back(*task);
    } else if (isa<gsnnisa::PoolOp>(op)) {
      auto task = buildPoolTask(&op);
      if (failed(task)) {
        op.emitError("cannot build legacy maxpool runtime task");
        return failure();
      }
      tasks.push_back(*task);
    } else if (isa<gsnnisa::PatchCopyOp>(op)) {
      if (failed(appendPatchCopyTasks(&op, tasks))) {
        op.emitError("cannot build legacy patch-copy runtime task");
        return failure();
      }
    } else if (isa<gsnnisa::ConcatOp>(op)) {
      if (canRemapConcatByAddress(&op, tasks)) {
        if (failed(remapConcatOutputsByAddress(&op, tasks)))
          return failure();
        continue;
      }
      if (failed(appendConcatTasks(&op, tasks))) {
        op.emitError("cannot build legacy concat runtime task");
        return failure();
      }
      hasCopy = true;
    }
  }
  if (tasks.empty()) {
    func.emitError("gsnn-emit-assembly found no executable ISA tasks");
    return failure();
  }

  emitPreamble(out, func.getSymName());
  if (failed(emitInputEngine(out, tasks, teacherRuntimeStyle)))
    return failure();
  if (hasCopy)
    emitSplitHelpers(out);

  llvm::StringSet<> included;
  for (const RuntimeTask &task : tasks) {
    StringRef inputLib =
        selectTeacherRuntimeResource(task.inputLib, teacherRuntimeStyle);
    if (failed(appendResource(out, resourceDir, inputLib, included)))
      return failure();
  }

  if (failed(emitFilterEngine(out, tasks, teacherRuntimeStyle)))
    return failure();
  for (const RuntimeTask &task : tasks) {
    StringRef filterLib =
        selectTeacherRuntimeResource(task.filterLib, teacherRuntimeStyle);
    if (failed(appendResource(out, resourceDir, filterLib, included)))
      return failure();
  }

  if (failed(emitPostEngine(out, tasks, teacherRuntimeStyle)))
    return failure();
  for (const RuntimeTask &task : tasks) {
    StringRef postLib =
        selectTeacherRuntimeResource(task.postLib, teacherRuntimeStyle);
    if (failed(appendResource(out, resourceDir, postLib, included)))
      return failure();
  }

  if (failed(emitOutputEngine(out, tasks, teacherRuntimeStyle)))
    return failure();
  if (failed(verifyEmittedTaskContracts(tasks, out)))
    return failure();

  for (const RuntimeTask &task : tasks) {
    StringRef outputLib =
        selectTeacherRuntimeResource(task.outputLib, teacherRuntimeStyle);
    if (failed(appendResource(out, resourceDir, outputLib, included)))
      return failure();
  }
  if (teacherRuntimeStyle) {
    out += "L.output_runtime_halt:\n";
    out += "  copyui $g15,0x4000\n";
    out += "L.output_loop_to_death:\n";
    out += "  ja     always,$r1,L.output_loop_to_death\n\n";
    if (failed(rewriteTeacherSymbolContract(out, tasks)))
      return failure();
    replaceAll(out, "L.output_runtime_halt:", "L.f_end_end:");
    replaceAll(out, "L.output_loop_to_death:", "L.l_loop_to_death_:");
    replaceAll(out, ",L.output_runtime_halt", ",L.f_end_end");
    replaceAll(out, ",L.output_loop_to_death", ",L.l_loop_to_death_");
  }

  if (!expectGoldenDir.empty() &&
      failed(emitExpectSections(out, func, expectGoldenDir)))
    return failure();

  return success();
}

struct GSNNEmitAssemblyPass
    : public impl::GSNNEmitAssemblyBase<GSNNEmitAssemblyPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (output.empty()) {
      module.emitError("gsnn-emit-assembly requires output=<path>");
      signalPassFailure();
      return;
    }

    std::string text;
    unsigned functionCount = 0;
    StringRef effectiveResourceDir =
        resourceDir.empty() ? StringRef("aitools/resource") : StringRef(resourceDir);
    for (func::FuncOp func : module.getOps<func::FuncOp>()) {
      ++functionCount;
      if (failed(emitFunctionAssembly(func, effectiveResourceDir,
                                      expectGoldenDir, teacherRuntimeStyle,
                                      text))) {
        signalPassFailure();
        return;
      }
    }
    if (functionCount != 1) {
      module.emitError("gsnn-emit-assembly currently requires exactly one func")
          << " (found " << functionCount << ")";
      signalPassFailure();
      return;
    }

    std::error_code error;
    llvm::raw_fd_ostream stream(output, error, llvm::sys::fs::OF_Text);
    if (error) {
      module.emitError("cannot open assembly output: ") << output << ": "
                                                       << error.message();
      signalPassFailure();
      return;
    }
    stream << text;
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNEmitAssemblyPass() {
  return std::make_unique<GSNNEmitAssemblyPass>();
}

} // namespace mlir::gsnn
