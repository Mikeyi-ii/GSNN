#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNASSIGNLAYOUT
#include "GSNN/Transforms/Passes.h.inc"

namespace {

struct Allocation {
  int64_t begin;
  int64_t end;
  Operation *op;
};

struct LayoutProfile {
  int64_t inputAddress = 0;
  int64_t inputSlotBytes = 0;
  std::map<std::string, int64_t> tensorAddresses;
};

static bool parseProfileInteger(const std::string &value, int64_t &result) {
  errno = 0;
  char *end = nullptr;
  long long parsed = std::strtoll(value.c_str(), &end, 0);
  if (errno || !end || *end || parsed < 0)
    return false;
  result = static_cast<int64_t>(parsed);
  return true;
}

static FailureOr<LayoutProfile> loadLayoutProfile(StringRef path,
                                                   Operation *diagnosticOp) {
  std::ifstream stream(path.str());
  if (!stream) {
    diagnosticOp->emitError("cannot open layout profile: ") << path;
    return failure();
  }
  LayoutProfile profile;
  bool hasInput = false;
  std::string raw;
  size_t lineNumber = 0;
  while (std::getline(stream, raw)) {
    ++lineNumber;
    size_t comment = raw.find('#');
    if (comment != std::string::npos)
      raw.resize(comment);
    std::istringstream line(raw);
    std::vector<std::string> tokens;
    std::string token;
    while (line >> token)
      tokens.push_back(token);
    if (tokens.empty())
      continue;
    if (tokens[0] == "input") {
      int64_t address = 0;
      int64_t bytes = 0;
      if (tokens.size() != 3 || !parseProfileInteger(tokens[1], address) ||
          !parseProfileInteger(tokens[2], bytes) || bytes <= 0) {
        diagnosticOp->emitError("invalid input layout profile entry at ")
            << path << ":" << lineNumber;
        return failure();
      }
      if (hasInput) {
        diagnosticOp->emitError("duplicate input layout profile entry at ")
            << path << ":" << lineNumber;
        return failure();
      }
      hasInput = true;
      profile.inputAddress = address;
      profile.inputSlotBytes = bytes;
      continue;
    }
    int64_t address = 0;
    if (tokens.size() != 2 || !parseProfileInteger(tokens[1], address)) {
      diagnosticOp->emitError("invalid tensor layout profile entry at ")
          << path << ":" << lineNumber;
      return failure();
    }
    if (!profile.tensorAddresses.emplace(tokens[0], address).second) {
      diagnosticOp->emitError("duplicate tensor layout profile entry at ")
          << path << ":" << lineNumber;
      return failure();
    }
  }
  if (!hasInput) {
    diagnosticOp->emitError("layout profile is missing input entry: ") << path;
    return failure();
  }
  return profile;
}

static bool isPowerOfTwo(int64_t value) {
  return value > 0 && (value & (value - 1)) == 0;
}

static FailureOr<int64_t> alignUp(int64_t value, int64_t alignment,
                                  Operation *diagnosticOp) {
  if (value < 0 || value > std::numeric_limits<int64_t>::max() - alignment + 1) {
    diagnosticOp->emitError("address alignment overflow");
    return failure();
  }
  return (value + alignment - 1) / alignment * alignment;
}

static FailureOr<int64_t> logicalStorageBytes(Operation *op,
                                             int64_t elementBytes) {
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type || !type.hasStaticShape()) {
    op->emitError("layout assignment requires a ranked static tensor result");
    return failure();
  }
  int64_t elementCount = type.getNumElements();
  if (elementCount < 0 ||
      elementCount > std::numeric_limits<int64_t>::max() / elementBytes) {
    op->emitError("tensor logical storage size overflow");
    return failure();
  }
  return elementCount * elementBytes;
}

static FailureOr<int64_t> physicalStorageBytes(Operation *op,
                                              int64_t elementBytes) {
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type || !type.hasStaticShape()) {
    op->emitError("layout assignment requires a ranked static tensor result");
    return failure();
  }

  // The legacy output path writes channels in 16-channel groups. Reserve the
  // padded physical slot while keeping size_bytes as the logical tensor size.
  int64_t elementCount = type.getNumElements();
  if (type.getRank() == 4) {
    int64_t channels = type.getDimSize(1);
    if (channels > 0) {
      if (channels > std::numeric_limits<int64_t>::max() - 15) {
        op->emitError("tensor channel padding overflow");
        return failure();
      }
      int64_t paddedChannels = (channels + 15) / 16 * 16;
      int64_t spatialElements = elementCount / channels;
      if (spatialElements >
          std::numeric_limits<int64_t>::max() / paddedChannels) {
        op->emitError("tensor physical storage size overflow");
        return failure();
      }
      elementCount = spatialElements * paddedChannels;
    }
  }

  if (elementCount < 0 ||
      elementCount > std::numeric_limits<int64_t>::max() / elementBytes) {
    op->emitError("tensor physical storage size overflow");
    return failure();
  }
  int64_t physicalBytes = elementCount * elementBytes;
  if (physicalBytes > std::numeric_limits<int64_t>::max() - 15) {
    op->emitError("tensor physical storage alignment overflow");
    return failure();
  }
  return (physicalBytes + 15) / 16 * 16;
}

static void attachLayout(Operation *op, int64_t logicalId, int64_t tileIndex,
                         int64_t address, int64_t logicalBytes,
                         int64_t slotBytes, StringRef role) {
  Builder builder(op->getContext());
  op->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(logicalId));
  op->setAttr("gsnn.tile_index", builder.getI64IntegerAttr(tileIndex));
  op->setAttr("gsnn.address", builder.getI64IntegerAttr(address));
  op->setAttr("gsnn.size_bytes", builder.getI64IntegerAttr(logicalBytes));
  op->setAttr("gsnn.slot_bytes", builder.getI64IntegerAttr(slotBytes));
  op->setAttr("gsnn.layout_role", builder.getStringAttr(role));
}

static LogicalResult verifyNoOverlap(ArrayRef<Allocation> allocations,
                                     Operation *diagnosticOp) {
  SmallVector<Allocation> sorted(allocations.begin(), allocations.end());
  llvm::sort(sorted, [](const Allocation &left, const Allocation &right) {
    if (left.begin != right.begin)
      return left.begin < right.begin;
    return left.end < right.end;
  });
  for (size_t index = 1; index < sorted.size(); ++index) {
    const Allocation &previous = sorted[index - 1];
    const Allocation &current = sorted[index];
    if (previous.end > current.begin) {
      diagnosticOp->emitError("tensor address overlap between allocations")
          << " [" << previous.begin << ", " << previous.end << ") and ["
          << current.begin << ", " << current.end << ")";
      return failure();
    }
  }
  return success();
}

static bool isFullStaticSlice(ArrayRef<int64_t> offsets,
                              ArrayRef<int64_t> sizes,
                              ArrayRef<int64_t> strides,
                              ArrayRef<int64_t> sourceShape) {
  if (offsets.size() != sourceShape.size() ||
      sizes.size() != sourceShape.size() ||
      strides.size() != sourceShape.size())
    return false;
  for (auto [offset, size, stride, sourceExtent] :
       llvm::zip_equal(offsets, sizes, strides, sourceShape)) {
    if (offset != 0 || size != sourceExtent || stride != 1)
      return false;
  }
  return true;
}

static bool isFullSlice(tensor::ExtractSliceOp extract) {
  auto sourceType = dyn_cast<RankedTensorType>(extract.getSource().getType());
  auto resultType = dyn_cast<RankedTensorType>(extract.getResult().getType());
  if (!sourceType || !resultType ||
      sourceType.getShape() != resultType.getShape())
    return false;
  return isFullStaticSlice(extract.getStaticOffsets(), extract.getStaticSizes(),
                           extract.getStaticStrides(), sourceType.getShape());
}

static bool isFullSlice(tensor::InsertSliceOp insert) {
  auto sourceType = dyn_cast<RankedTensorType>(insert.getSource().getType());
  auto destType = dyn_cast<RankedTensorType>(insert.getDest().getType());
  auto resultType = dyn_cast<RankedTensorType>(insert.getResult().getType());
  if (!sourceType || !destType || !resultType ||
      sourceType.getShape() != destType.getShape() ||
      sourceType.getShape() != resultType.getShape())
    return false;
  return isFullStaticSlice(insert.getStaticOffsets(), insert.getStaticSizes(),
                           insert.getStaticStrides(), sourceType.getShape());
}

// A full-slice tensor.extract_slice is a view, not a new allocation. TileSpatial
// can leave a whole-tile producer-to-consumer edge wrapped in extract/insert
// slice operations, so follow only full slices back to the actual spatial
// producer. Any partial slice still requires its own input buffer and an
// explicit copy/merge task.
static Operation *findAliasedSpatialProducer(Value value) {
  while (Operation *definition = value.getDefiningOp()) {
    if (isa<Conv2DOp, MaxPool2DOp, ConcatOp>(definition))
      return definition;
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(definition)) {
      if (!isFullSlice(insert))
        return nullptr;
      value = insert.getSource();
      continue;
    }
    if (auto extract = dyn_cast<tensor::ExtractSliceOp>(definition)) {
      if (!isFullSlice(extract))
        return nullptr;
      value = extract.getSource();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

static bool collectInsertChain(Value value,
                               SmallVector<tensor::InsertSliceOp> &inserts) {
  while (auto insert = value.getDefiningOp<tensor::InsertSliceOp>()) {
    inserts.push_back(insert);
    value = insert.getDest();
  }
  return value.getDefiningOp<tensor::EmptyOp>() != nullptr;
}

static Operation *findDirectOrAliasedSpatialProducer(Value value) {
  if (Operation *definition = value.getDefiningOp()) {
    if (isa<Conv2DOp, MaxPool2DOp, ConcatOp>(definition))
      return definition;
    if (auto extract = dyn_cast<tensor::ExtractSliceOp>(definition))
      return findAliasedSpatialProducer(extract.getSource());
  }
  return findAliasedSpatialProducer(value);
}

struct GSNNAssignLayoutPass
    : public impl::GSNNAssignLayoutBase<GSNNAssignLayoutPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!isPowerOfTwo(alignment)) {
      func.emitError("alignment must be a positive power of two");
      signalPassFailure();
      return;
    }
    if (elementBytes <= 0) {
      func.emitError("element-bytes must be positive");
      signalPassFailure();
      return;
    }
    LayoutProfile fixedProfile;
    const bool useFixedProfile = !layoutProfile.empty();
    if (useFixedProfile) {
      auto loaded = loadLayoutProfile(layoutProfile, func.getOperation());
      if (failed(loaded)) {
        signalPassFailure();
        return;
      }
      fixedProfile = *loaded;
      inputAddress = fixedProfile.inputAddress;
      if (inputSlotBytes == 0)
        inputSlotBytes = fixedProfile.inputSlotBytes;
    }
    if (inputSlotBytes < 0) {
      func.emitError("input-slot-bytes must be non-negative");
      signalPassFailure();
      return;
    }
    if (arenaBase < 0 || inputAddress < 0 || weightLimit < 0) {
      func.emitError(
          "arena-base, input-address, and weight-limit must be non-negative");
      signalPassFailure();
      return;
    }

    // The legacy target keeps packed constants in a separate memory region.
    // A fixture or front-end can attach the actual end of that region to the
    // conv op. Consume it here so address planning cannot silently place an
    // input or an intermediate tensor on top of a large packed weight blob.
    int64_t protectedWeightEnd = weightLimit;
    bool hasConstDataRegion = false;
    WalkResult constRegionResult = func.walk([&](Conv2DOp conv) {
      int64_t constDataEnd = 0;
      if (auto endAttr =
              conv->getAttrOfType<IntegerAttr>("gsnn.const_data_end")) {
        constDataEnd = endAttr.getInt();
      } else {
        auto weightBytesAttr =
            conv->getAttrOfType<IntegerAttr>("gsnn.weight_bytes");
        auto biasOffsetAttr =
            conv->getAttrOfType<IntegerAttr>("gsnn.bias_offset");
        auto biasBytesAttr =
            conv->getAttrOfType<IntegerAttr>("gsnn.bias_bytes");
        if (weightBytesAttr) {
          constDataEnd = weightBytesAttr.getInt();
          if (biasOffsetAttr) {
            if (biasOffsetAttr.getInt() < 0 ||
                (biasBytesAttr && biasBytesAttr.getInt() < 0) ||
                biasOffsetAttr.getInt() >
                    std::numeric_limits<int64_t>::max() -
                        (biasBytesAttr ? biasBytesAttr.getInt() : 0)) {
              conv.emitError("constant-data region size overflow");
              return WalkResult::interrupt();
            }
            constDataEnd =
                std::max(constDataEnd,
                         biasOffsetAttr.getInt() +
                             (biasBytesAttr ? biasBytesAttr.getInt() : 0));
          }
        }
      }
      if (constDataEnd < 0) {
        conv.emitError("constant-data region end must be non-negative");
        return WalkResult::interrupt();
      }
      if (constDataEnd > 0) {
        hasConstDataRegion = true;
        protectedWeightEnd = std::max(protectedWeightEnd, constDataEnd);
      }
      return WalkResult::advance();
    });
    if (constRegionResult.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    if (hasConstDataRegion) {
      auto alignedProtectedEnd =
          alignUp(protectedWeightEnd, alignment, func.getOperation());
      if (failed(alignedProtectedEnd)) {
        signalPassFailure();
        return;
      }
      inputAddress = std::max<int64_t>(static_cast<int64_t>(inputAddress),
                                       *alignedProtectedEnd);
      arenaBase = std::max<int64_t>(static_cast<int64_t>(arenaBase),
                                    *alignedProtectedEnd);
    }
    if (arenaBase < weightLimit || inputAddress < weightLimit) {
      func.emitError("tensor arena must not overlap the protected weight region");
      signalPassFailure();
      return;
    }
    if (arenaBase % alignment != 0 || inputAddress % alignment != 0) {
      func.emitError("arena-base and input-address must be aligned");
      signalPassFailure();
      return;
    }

    Block &body = func.getBody().front();
    SmallVector<Operation *> spatialOps;
    SmallVector<tensor::ExtractSliceOp> patchExtracts;

    for (Operation &op : body) {
      if (isa<Conv2DOp, MaxPool2DOp, ConcatOp>(&op)) {
        auto tileAttr = op.getAttrOfType<IntegerAttr>("gsnn.tile_index");
        if (!tileAttr) {
          op.emitError("gsnn-assign-layout requires gsnn-tile-spatial first");
          signalPassFailure();
          return;
        }
        int64_t tileIndex = tileAttr.getInt();
        if (tileIndex < 0) {
          op.emitError("tile_index must be non-negative");
          signalPassFailure();
          return;
        }
        spatialOps.push_back(&op);
      }
    }

    bool patchExtractError = false;
    func.walk([&](tensor::ExtractSliceOp extract) {
      if (patchExtractError || !extract->hasAttr("gsnn.patch_extract"))
        return;
      auto tileAttr = extract->getAttrOfType<IntegerAttr>("gsnn.tile_index");
      if (!tileAttr) {
        extract.emitError("patch extract is missing gsnn.tile_index");
        patchExtractError = true;
        return;
      }
      int64_t tileIndex = tileAttr.getInt();
      if (tileIndex < 0) {
        extract.emitError("patch tile_index must be non-negative");
        patchExtractError = true;
        return;
      }
      patchExtracts.push_back(extract);
    });
    if (patchExtractError) {
      signalPassFailure();
      return;
    }

    if (spatialOps.empty()) {
      func.emitError("layout assignment found no tiled GSNN operations");
      signalPassFailure();
      return;
    }

    llvm::DenseMap<int64_t, SmallVector<Operation *>> logicalGroups;
    for (Operation *op : spatialOps) {
      auto idAttr = op->getAttrOfType<IntegerAttr>("gsnn.logical_id");
      auto tileAttr = op->getAttrOfType<IntegerAttr>("gsnn.tile_index");
      if (!idAttr || !tileAttr) {
        op->emitError("tiled GSNN op is missing logical_id or tile_index");
        signalPassFailure();
        return;
      }
      int64_t logicalId = idAttr.getInt();
      int64_t tileIndex = tileAttr.getInt();
      auto &slots = logicalGroups[logicalId];
      if (tileIndex >= static_cast<int64_t>(slots.size()))
        slots.resize(tileIndex + 1);
      if (slots[tileIndex]) {
        op->emitError("duplicate tile index in logical group");
        signalPassFailure();
        return;
      }
      slots[tileIndex] = op;
    }

    llvm::DenseMap<Operation *, Operation *> patchAliasTargets;
    llvm::DenseMap<Operation *, Operation *> patchCopyProducers;
    llvm::DenseMap<Operation *, int64_t> patchCopySourceAddresses;
    llvm::DenseMap<Operation *, Operation *> assemblyExtractSources;
    llvm::DenseSet<Operation *> assemblyRoots;
    SmallVector<SmallVector<tensor::InsertSliceOp>> assemblyChains;
    llvm::DenseMap<Operation *, int64_t> assemblyAddressByRoot;
    llvm::DenseMap<Operation *, std::pair<int64_t, int64_t>>
        assemblyStorageByRoot;
    SmallVector<tensor::ExtractSliceOp> patchCopyExtracts;

    for (tensor::ExtractSliceOp extract : patchExtracts) {
      if (Operation *producer =
              findDirectOrAliasedSpatialProducer(extract.getSource())) {
        if (isFullSlice(extract)) {
          patchAliasTargets[extract.getOperation()] = producer;
        } else {
          patchCopyExtracts.push_back(extract);
          patchCopyProducers[extract.getOperation()] = producer;
        }
        continue;
      }

      SmallVector<tensor::InsertSliceOp> chain;
      if (collectInsertChain(extract.getSource(), chain) && !chain.empty()) {
        Operation *root = chain.front().getOperation();
        assemblyExtractSources[extract.getOperation()] = root;
        if (assemblyRoots.insert(root).second)
          assemblyChains.push_back(chain);
      }
    }

    llvm::DenseMap<Value, SmallVector<Operation *>> inputGroups;
    SmallVector<Value> inputOrder;
    for (tensor::ExtractSliceOp extract : patchExtracts) {
      if (patchAliasTargets.count(extract.getOperation()) ||
          patchCopyProducers.count(extract.getOperation()) ||
          assemblyExtractSources.count(extract.getOperation()))
        continue;
      Value source = extract.getSource();
      auto &slots = inputGroups[source];
      if (slots.empty())
        inputOrder.push_back(source);
      int64_t tileIndex =
          extract->getAttrOfType<IntegerAttr>("gsnn.tile_index").getInt();
      if (tileIndex >= static_cast<int64_t>(slots.size()))
        slots.resize(tileIndex + 1);
      if (slots[tileIndex]) {
        extract.emitError("duplicate input patch tile index");
        signalPassFailure();
        return;
      }
      slots[tileIndex] = extract;
    }

    for (auto &entry : logicalGroups) {
      for (Operation *op : entry.second) {
        if (!op) {
          func.emitError("logical tensor group is missing one or more tiles");
          signalPassFailure();
          return;
        }
      }
    }
    for (auto &entry : inputGroups) {
      for (Operation *op : entry.second) {
        if (!op) {
          func.emitError("input tensor group is missing one or more tiles");
          signalPassFailure();
          return;
        }
      }
    }

    SmallVector<Allocation> allocations;
    auto allocateGroup = [&](ArrayRef<Operation *> slots, int64_t base,
                             int64_t logicalId, StringRef role,
                             int64_t slotBytesOverride,
                             bool recordAllocation) -> FailureOr<int64_t> {
      auto logicalBytesOr = logicalStorageBytes(slots.front(), elementBytes);
      auto slotBytesOr = physicalStorageBytes(slots.front(), elementBytes);
      if (failed(logicalBytesOr) || failed(slotBytesOr))
        return failure();
      int64_t logicalBytes = *logicalBytesOr;
      int64_t naturalSlotBytes = *slotBytesOr;
      int64_t slotBytes = naturalSlotBytes;
      if (slotBytesOverride > 0) {
        if (slots.size() != 1) {
          slots.front()->emitError(
              "fixed slot byte override requires exactly one tile");
          return failure();
        }
        if (slotBytesOverride < logicalBytes) {
          slots.front()->emitError(
              "fixed slot byte override is smaller than the logical tensor");
          return failure();
        }
        slotBytes = slotBytesOverride;
      }
      for (Operation *op : slots) {
        auto logicalBytesResult = logicalStorageBytes(op, elementBytes);
        auto physicalBytesResult = physicalStorageBytes(op, elementBytes);
        if (failed(logicalBytesResult) || *logicalBytesResult != logicalBytes ||
            failed(physicalBytesResult) ||
            *physicalBytesResult != naturalSlotBytes) {
          op->emitError(
              "all tiles in one logical group must have identical logical "
              "and physical sizes");
          return failure();
        }
      }
      if (static_cast<int64_t>(slots.size()) >
          (std::numeric_limits<int64_t>::max() - base) / slotBytes) {
        slots.front()->emitError("tensor group address range overflow");
        return failure();
      }
      for (auto [tileIndex, op] : llvm::enumerate(slots)) {
        int64_t address = base + static_cast<int64_t>(tileIndex) * slotBytes;
        attachLayout(op, logicalId, static_cast<int64_t>(tileIndex), address,
                     logicalBytes, slotBytes, role);
        if (recordAllocation)
          allocations.push_back({address, address + slotBytes, op});
      }
      return base + static_cast<int64_t>(slots.size()) * slotBytes;
    };

    int64_t inputCursor = inputAddress;
    int64_t inputLogicalId = -1;
    for (Value source : inputOrder) {
      auto aligned = alignUp(inputCursor, alignment, func.getOperation());
      if (failed(aligned)) {
        signalPassFailure();
        return;
      }
      auto next = allocateGroup(inputGroups[source], *aligned, inputLogicalId,
                                "input", inputSlotBytes, true);
      if (failed(next)) {
        signalPassFailure();
        return;
      }
      inputCursor = *next;
      --inputLogicalId;
    }

    SmallVector<int64_t> logicalIds;
    for (auto &entry : logicalGroups)
      logicalIds.push_back(entry.first);
    llvm::sort(logicalIds);

    int64_t arenaCursor = arenaBase;
    if (arenaCursor < inputCursor) {
      auto alignedInputEnd = alignUp(inputCursor, alignment, func.getOperation());
      if (failed(alignedInputEnd)) {
        signalPassFailure();
        return;
      }
      arenaCursor = *alignedInputEnd;
    }
    for (int64_t logicalId : logicalIds) {
      auto aligned = alignUp(arenaCursor, alignment, func.getOperation());
      if (failed(aligned)) {
        signalPassFailure();
        return;
      }
      bool isOutput = false;
      for (Operation *op : logicalGroups[logicalId]) {
        for (OpOperand &use : op->getResult(0).getUses()) {
          if (isa<tensor::ExtractSliceOp, func::ReturnOp>(use.getOwner())) {
            isOutput = true;
            break;
          }
        }
        if (isOutput)
          break;
      }
      bool recordAllocation = true;
      int64_t profileBase = *aligned;
      Operation *firstOp = logicalGroups[logicalId].front();
      if (useFixedProfile) {
        auto blockName =
            firstOp->getAttrOfType<StringAttr>("gsnn.original_block_name");
        if (!blockName || blockName.getValue().empty()) {
          firstOp->emitError(
              "fixed layout profile requires gsnn.original_block_name");
          signalPassFailure();
          return;
        }
        auto found = fixedProfile.tensorAddresses.find(blockName.getValue().str());
        if (found == fixedProfile.tensorAddresses.end()) {
          firstOp->emitError("fixed layout profile is missing tensor '")
              << blockName.getValue() << "'";
          signalPassFailure();
          return;
        }
        profileBase = found->second;
        if (profileBase % alignment != 0) {
          firstOp->emitError("fixed layout profile tensor address is not aligned");
          signalPassFailure();
          return;
        }
        recordAllocation = !isa<ConcatOp>(firstOp);
      }
      auto next = allocateGroup(logicalGroups[logicalId], profileBase, logicalId,
                                isOutput ? "output" : "intermediate", 0,
                                recordAllocation);
      if (failed(next)) {
        signalPassFailure();
        return;
      }
      arenaCursor = std::max(arenaCursor, *next);
    }

    if (useFixedProfile) {
      for (Operation *op : spatialOps) {
        auto concat = dyn_cast<ConcatOp>(op);
        if (!concat)
          continue;
        auto outputAddress =
            op->getAttrOfType<IntegerAttr>("gsnn.address");
        auto outputType =
            dyn_cast<RankedTensorType>(op->getResult(0).getType());
        if (!outputAddress || !outputType) {
          op->emitError("fixed concat layout is missing output metadata");
          signalPassFailure();
          return;
        }
        int64_t offset = 0;
        for (Value input : concat.getInputs()) {
          Operation *producer = input.getDefiningOp();
          auto inputAddress =
              producer ? producer->getAttrOfType<IntegerAttr>("gsnn.address")
                       : IntegerAttr();
          auto inputType = dyn_cast<RankedTensorType>(input.getType());
          if (!inputAddress || !inputType) {
            op->emitError(
                "fixed concat input is missing a laid-out producer address");
            signalPassFailure();
            return;
          }
          int64_t expected = outputAddress.getInt() + offset;
          if (inputAddress.getInt() != expected) {
            op->emitError("fixed concat inputs must be contiguous with the "
                          "concat output address");
            signalPassFailure();
            return;
          }
          offset += inputType.getNumElements() * elementBytes;
        }
        if (offset != outputType.getNumElements() * elementBytes) {
          op->emitError(
              "fixed concat input ranges do not match the output size");
          signalPassFailure();
          return;
        }
      }
    }

    // TileSpatial assembles multi-tile outputs with tensor.empty +
    // tensor.insert_slice. The assembly emitter cannot infer those tensor
    // writes, so materialize one shared destination buffer and turn every
    // insert into an explicit strided copy task.
    for (auto [chainIndex, chain] : llvm::enumerate(assemblyChains)) {
      tensor::InsertSliceOp root = chain.front();
      auto aligned = alignUp(arenaCursor, alignment, func.getOperation());
      if (failed(aligned)) {
        signalPassFailure();
        return;
      }
      Operation *singleRoot[1] = {root.getOperation()};
      int64_t assemblyLogicalId = -2000000 - static_cast<int64_t>(chainIndex);
      auto next = allocateGroup(singleRoot, *aligned, assemblyLogicalId,
                                "intermediate", 0, true);
      if (failed(next)) {
        signalPassFailure();
        return;
      }
      int64_t assemblyAddress = *aligned;
      int64_t assemblyBytes =
          root->getAttrOfType<IntegerAttr>("gsnn.size_bytes").getInt();
      int64_t assemblySlotBytes =
          root->getAttrOfType<IntegerAttr>("gsnn.slot_bytes").getInt();
      arenaCursor = *next;
      assemblyAddressByRoot[root.getOperation()] = assemblyAddress;
      assemblyStorageByRoot[root.getOperation()] =
          {assemblyBytes, assemblySlotBytes};

      for (auto insert : chain)
        attachLayout(insert.getOperation(), assemblyLogicalId, 0,
                     assemblyAddress, assemblyBytes, assemblySlotBytes,
                     "intermediate");

      for (auto insert : llvm::reverse(chain)) {
        Value source = insert.getSource();
        auto sourceExtract =
            dyn_cast<tensor::ExtractSliceOp>(source.getDefiningOp());
        Operation *producer = findDirectOrAliasedSpatialProducer(source);
        auto sourceType =
            producer ? dyn_cast<RankedTensorType>(producer->getResult(0).getType())
                     : RankedTensorType();
        auto destType =
            dyn_cast<RankedTensorType>(insert.getResult().getType());
        auto producerAddress =
            producer ? producer->getAttrOfType<IntegerAttr>("gsnn.address")
                     : IntegerAttr();
        auto sourceOffsets = sourceExtract
                                 ? sourceExtract.getStaticOffsets()
                                 : ArrayRef<int64_t>();
        auto sizes = insert.getStaticSizes();
        if (!producer || !sourceType || !sourceType.hasStaticShape() ||
            sourceType.getRank() != 4 || !destType ||
            !destType.hasStaticShape() || destType.getRank() != 4 ||
            !producerAddress || sizes.size() != 4 ||
            (sourceExtract && sourceOffsets.size() != 4)) {
          insert.emitError(
              "tensor assembly copy requires a laid-out static NCHW spatial "
              "producer");
          signalPassFailure();
          return;
        }

        int64_t sourceRowBytes = sourceType.getDimSize(3) * elementBytes;
        int64_t sourcePlaneBytes =
            sourceType.getDimSize(2) * sourceRowBytes;
        int64_t destinationRowBytes = destType.getDimSize(3) * elementBytes;
        int64_t destinationPlaneBytes =
            destType.getDimSize(2) * destinationRowBytes;
        int64_t sourceY = sourceExtract ? sourceOffsets[2] : 0;
        int64_t sourceX = sourceExtract ? sourceOffsets[3] : 0;
        if (sourceX < 0 || sourceY < 0 || sourceRowBytes % 16 != 0 ||
            sourcePlaneBytes % 16 != 0 ||
            destinationRowBytes % 16 != 0 ||
            destinationPlaneBytes % 16 != 0 ||
            sourceX * elementBytes % 16 != 0 ||
            insert.getStaticOffsets()[3] * elementBytes % 16 != 0 ||
            sizes[3] * elementBytes % 16 != 0) {
          insert.emitError(
              "tensor assembly copy requires 16-byte-aligned source and "
              "destination windows");
          signalPassFailure();
          return;
        }
        Builder builder(insert.getContext());
        insert->setAttr("gsnn.patch_copy_required",
                        UnitAttr::get(insert.getContext()));
        insert->setAttr("gsnn.copy_source_address",
                        builder.getI64IntegerAttr(producerAddress.getInt()));
        insert->setAttr("gsnn.copy_source_row_bytes",
                        builder.getI64IntegerAttr(sourceRowBytes));
        insert->setAttr("gsnn.copy_source_plane_bytes",
                        builder.getI64IntegerAttr(sourcePlaneBytes));
        insert->setAttr("gsnn.copy_x", builder.getI64IntegerAttr(sourceX));
        insert->setAttr("gsnn.copy_y", builder.getI64IntegerAttr(sourceY));
        insert->setAttr("gsnn.copy_dest_offset_y",
                        builder.getI64IntegerAttr(insert.getStaticOffsets()[2]));
        insert->setAttr("gsnn.copy_dest_offset_x",
                        builder.getI64IntegerAttr(insert.getStaticOffsets()[3]));
        insert->setAttr("gsnn.copy_dest_row_bytes",
                        builder.getI64IntegerAttr(destinationRowBytes));
        insert->setAttr("gsnn.copy_dest_plane_bytes",
                        builder.getI64IntegerAttr(destinationPlaneBytes));
        insert->setAttr("gsnn.copy_core_h",
                        builder.getI64IntegerAttr(sizes[2]));
        insert->setAttr("gsnn.copy_core_w",
                        builder.getI64IntegerAttr(sizes[3]));
      }
    }
    for (auto &entry : patchCopyProducers) {
      auto producerAddress =
          entry.second->getAttrOfType<IntegerAttr>("gsnn.address");
      if (!producerAddress) {
        entry.second->emitError(
            "partial patch producer is missing a layout address");
        signalPassFailure();
        return;
      }
      patchCopySourceAddresses[entry.first] = producerAddress.getInt();
    }

    for (auto &entry : assemblyExtractSources) {
      auto extract = cast<tensor::ExtractSliceOp>(entry.first);
      Operation *root = entry.second;
      auto addressIt = assemblyAddressByRoot.find(root);
      auto storageIt = assemblyStorageByRoot.find(root);
      auto logicalId = root->getAttrOfType<IntegerAttr>("gsnn.logical_id");
      if (addressIt == assemblyAddressByRoot.end() ||
          storageIt == assemblyStorageByRoot.end() || !logicalId) {
        extract.emitError("assembly patch is missing its destination layout");
        signalPassFailure();
        return;
      }
      if (isFullSlice(extract)) {
        attachLayout(extract.getOperation(), logicalId.getInt(), 0,
                     addressIt->second, storageIt->second.first,
                     storageIt->second.second, "input");
        continue;
      }
      patchCopyExtracts.push_back(extract);
      patchCopySourceAddresses[extract.getOperation()] = addressIt->second;
    }
    // A partial producer patch cannot alias the producer tile because its
    // compact destination layout is different. Assign a concrete destination
    // slot and preserve the source geometry needed by the C++ copy emitter.
    for (auto [copyIndex, extract] : llvm::enumerate(patchCopyExtracts)) {
      auto sourceAddress =
          patchCopySourceAddresses.find(extract.getOperation());
      auto sourceType =
          dyn_cast<RankedTensorType>(extract.getSource().getType());
      auto patchType =
          dyn_cast<RankedTensorType>(extract.getResult().getType());
      if (sourceAddress == patchCopySourceAddresses.end() || !sourceType ||
          !patchType || !sourceType.hasStaticShape() ||
          !patchType.hasStaticShape() || sourceType.getRank() != 4 ||
          patchType.getRank() != 4) {
        extract.emitError(
            "partial patch copy requires a laid-out source and static NCHW tensors");
        signalPassFailure();
        return;
      }

      auto offsets = extract.getStaticOffsets();
      auto sizes = extract.getStaticSizes();
      if (offsets.size() != 4 || sizes.size() != 4 || offsets[2] < 0 ||
          offsets[3] < 0) {
        extract.emitError(
            "partial patch copy requires static spatial offsets and sizes");
        signalPassFailure();
        return;
      }

      auto aligned = alignUp(arenaCursor, alignment, func.getOperation());
      if (failed(aligned)) {
        signalPassFailure();
        return;
      }
      Operation *singleCopy[1] = {extract.getOperation()};
      auto next = allocateGroup(singleCopy, *aligned,
                                -1000000 - static_cast<int64_t>(copyIndex),
                                "input", 0, true);
      if (failed(next)) {
        signalPassFailure();
        return;
      }
      arenaCursor = *next;

      int64_t sourceRowBytes =
          sourceType.getDimSize(3) * static_cast<int64_t>(elementBytes);
      int64_t sourcePlaneBytes =
          sourceType.getDimSize(2) * sourceRowBytes;
      Builder builder(extract.getContext());
      extract->setAttr("gsnn.patch_copy_required",
                       UnitAttr::get(extract.getContext()));
      extract->setAttr("gsnn.copy_source_address",
                       builder.getI64IntegerAttr(sourceAddress->second));
      extract->setAttr("gsnn.copy_source_row_bytes",
                       builder.getI64IntegerAttr(sourceRowBytes));
      extract->setAttr("gsnn.copy_source_plane_bytes",
                       builder.getI64IntegerAttr(sourcePlaneBytes));
      extract->setAttr("gsnn.copy_x",
                       builder.getI64IntegerAttr(offsets[3]));
      extract->setAttr("gsnn.copy_y",
                       builder.getI64IntegerAttr(offsets[2]));
    }

    for (tensor::ExtractSliceOp extract : patchExtracts) {
      auto alias = patchAliasTargets.find(extract.getOperation());
      if (alias == patchAliasTargets.end())
        continue;
      Operation *producer = alias->second;
      auto logicalId =
          producer->getAttrOfType<IntegerAttr>("gsnn.logical_id");
      auto tileIndex = producer->getAttrOfType<IntegerAttr>("gsnn.tile_index");
      auto address = producer->getAttrOfType<IntegerAttr>("gsnn.address");
      auto logicalBytes = producer->getAttrOfType<IntegerAttr>("gsnn.size_bytes");
      auto slotBytes = producer->getAttrOfType<IntegerAttr>("gsnn.slot_bytes");
      auto patchTileIndex =
          extract->getAttrOfType<IntegerAttr>("gsnn.tile_index");
      if (!logicalId || !tileIndex || !address || !logicalBytes || !slotBytes ||
          !patchTileIndex) {
        extract.emitError(
            "full-slice patch producer is missing layout attributes");
        signalPassFailure();
        return;
      }
      if (patchTileIndex.getInt() != tileIndex.getInt()) {
        extract.emitError(
            "full-slice patch tile_index must match its producer");
        signalPassFailure();
        return;
      }
      attachLayout(extract.getOperation(), logicalId.getInt(),
                   tileIndex.getInt(), address.getInt(), logicalBytes.getInt(),
                   slotBytes.getInt(), "input");
    }

    if (failed(verifyNoOverlap(allocations, func.getOperation()))) {
      signalPassFailure();
      return;
    }
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNAssignLayoutPass() {
  return std::make_unique<GSNNAssignLayoutPass>();
}

} // namespace mlir::gsnn
