#include "GSNN/Transforms/Passes.h"
#include "GSNN/Transforms/TemplateRegistry.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <string>

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNTILESPATIAL
#include "GSNN/Transforms/Passes.h.inc"

namespace {

struct SpatialTile {
  int64_t index;
  int64_t coreY;
  int64_t coreX;
  int64_t coreH;
  int64_t coreW;
  int64_t patchY;
  int64_t patchX;
  int64_t patchH;
  int64_t patchW;
  int64_t coreOffsetY;
  int64_t coreOffsetX;
};

static LogicalResult planTiles(int64_t height, int64_t width, int64_t tileSize,
                               int64_t halo, int64_t patchAlignment,
                               Operation *diagnosticOp,
                               SmallVectorImpl<SpatialTile> &tiles) {
  if (height <= 0 || width <= 0) {
    diagnosticOp->emitError("spatial dimensions must be positive");
    return failure();
  }
  if (tileSize <= 2 * halo) {
    diagnosticOp->emitError("tile-size must be greater than 2 * halo");
    return failure();
  }
  // If the whole logical tensor exactly fits one hardware patch, the image
  // boundary supplies the missing halo via convolution padding. Splitting this
  // case into 2x2 cores would create unnecessary copies and a fake output merge.
  if (height == tileSize && width == tileSize) {
    tiles.push_back(SpatialTile{
        0, 0, 0, height, width, 0, 0, tileSize, tileSize, 0, 0});
    return success();
  }
  if (height < tileSize || width < tileSize) {
    diagnosticOp->emitError(
        "spatial tiling currently requires static height and width >= tile-size");
    return failure();
  }

  if (patchAlignment <= 0) {
    diagnosticOp->emitError("patch alignment must be positive");
    return failure();
  }
  int64_t coreSize = tileSize - 2 * halo;
  if (coreSize % patchAlignment != 0) {
    diagnosticOp->emitError(
        "tile core size must preserve the requested patch alignment");
    return failure();
  }
  int64_t maxPatchY = height - tileSize;
  int64_t maxPatchX = width - tileSize;
  int64_t index = 0;
  for (int64_t coreY = 0; coreY < height; coreY += coreSize) {
    int64_t coreH = std::min(coreSize, height - coreY);
    for (int64_t coreX = 0; coreX < width; coreX += coreSize) {
      int64_t coreW = std::min(coreSize, width - coreX);
      int64_t patchY = std::max(coreY - halo, int64_t{0});
      int64_t patchX = std::max(coreX - halo, int64_t{0});
      patchY -= patchY % patchAlignment;
      patchX -= patchX % patchAlignment;
      patchY = std::min(patchY, maxPatchY);
      patchX = std::min(patchX, maxPatchX);
      tiles.push_back(SpatialTile{
          index++,
          coreY,
          coreX,
          coreH,
          coreW,
          patchY,
          patchX,
          tileSize,
          tileSize,
          coreY - patchY,
          coreX - patchX,
      });
    }
  }
  return success();
}

static LogicalResult getStaticNCHW(Value value, Operation *diagnosticOp,
                                   RankedTensorType &type) {
  type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 4) {
    diagnosticOp->emitError("spatial tiling requires rank-4 NCHW tensors");
    return failure();
  }
  if (type.getDimSize(0) != 1) {
    diagnosticOp->emitError("spatial tiling currently requires batch size 1");
    return failure();
  }
  for (int64_t dim = 0; dim < 4; ++dim) {
    if (ShapedType::isDynamic(type.getDimSize(dim))) {
      diagnosticOp->emitError("spatial tiling requires fully static tensor shapes");
      return failure();
    }
  }
  return success();
}

static int64_t getRequiredI64Attr(Operation *op, StringRef name) {
  return cast<IntegerAttr>(op->getAttr(name)).getInt();
}

static bool hasFusedUpsample(Operation *op) {
  return op->hasAttr("gsnn.fused_upsample");
}

static LogicalResult resolveRequiredHalo(
    llvm::ArrayRef<Operation *> spatialOps,
    const llvm::DenseSet<Operation *> &spatialSet, int64_t requestedHalo,
    int64_t &effectiveHalo) {
  llvm::DenseMap<Operation *, int64_t> requiredHaloByOp;
  int64_t inferredHalo = 0;

  for (Operation *op : spatialOps) {
    int64_t inputHalo = 0;
    for (Value input : op->getOperands()) {
      Operation *definition = input.getDefiningOp();
      if (!definition || !spatialSet.contains(definition))
        continue;
      auto required = requiredHaloByOp.find(definition);
      if (required == requiredHaloByOp.end()) {
        op->emitError(
            "spatial operand is not ordered before its consumer in the function");
        return failure();
      }
      inputHalo = std::max(inputHalo, required->second);
    }

    int64_t requiredHalo = inputHalo;
    if (auto conv = dyn_cast<Conv2DOp>(op)) {
      int64_t kernelH = getRequiredI64Attr(op, "kernel_h");
      int64_t kernelW = getRequiredI64Attr(op, "kernel_w");
      int64_t dilationH = 1;
      int64_t dilationW = 1;
      if (auto attr = op->getAttrOfType<IntegerAttr>("dilation_h"))
        dilationH = attr.getInt();
      if (auto attr = op->getAttrOfType<IntegerAttr>("dilation_w"))
        dilationW = attr.getInt();

      int64_t footprintH = (kernelH - 1) * dilationH;
      int64_t footprintW = (kernelW - 1) * dilationW;
      if (footprintH % 2 != 0 || footprintW % 2 != 0) {
        op->emitError(
            "spatial halo inference requires an odd effective kernel footprint");
        return failure();
      }
      int64_t padH = getRequiredI64Attr(op, "pad_h");
      int64_t padW = getRequiredI64Attr(op, "pad_w");
      if (padH < 0 || padW < 0) {
        op->emitError("spatial halo inference requires non-negative padding");
        return failure();
      }
      // Padding applies only at the logical image boundary. It does not
      // supply neighbor data at an internal tile boundary, so the halo must
      // cover the full kernel radius.
      requiredHalo +=
          std::max(std::max(footprintH / 2, int64_t{0}),
                   std::max(footprintW / 2, int64_t{0}));
    }

    requiredHaloByOp[op] = requiredHalo;
    inferredHalo = std::max(inferredHalo, requiredHalo);
    if (requestedHalo >= 0 && requiredHalo > requestedHalo) {
      op->emitError() << "halo=" << requestedHalo
                      << " is too small for this spatial graph; required halo="
                      << requiredHalo;
      return failure();
    }
  }
  effectiveHalo = requestedHalo >= 0 ? requestedHalo : inferredHalo;
  return success();
}

static Value createPatchGeometry(OpBuilder &builder, Location loc,
                                 Value source, RankedTensorType sourceType,
                                 const SpatialTile &tile, int64_t patchY,
                                 int64_t patchX, int64_t patchH,
                                 int64_t patchW);
static void attachTileAttrs(Operation *op, const SpatialTile &tile);
// A smaller source tensor is already a whole tile. Specialized kernels
// currently require a full tile-sized input, so shrink the effective tile to
// the source extent instead of rejecting an operation that cannot be split.
static int64_t capTileSizeToInput(Operation *op, int64_t tileSize) {
  RankedTensorType inputType;
  if (failed(getStaticNCHW(op->getOperand(0), op, inputType)))
    return tileSize;
  int64_t inputHeight = inputType.getDimSize(2);
  int64_t inputWidth = inputType.getDimSize(3);
  if (inputHeight <= 0 || inputWidth <= 0 || inputHeight > tileSize ||
      inputWidth > tileSize)
    return tileSize;
  return std::max(inputHeight, inputWidth);
}

static LogicalResult tileSingleStride2Conv(func::FuncOp func, Conv2DOp conv,
                                           int64_t tileSize) {
  Operation *op = conv.getOperation();
  RankedTensorType inputType;
  RankedTensorType outputType;
  if (failed(getStaticNCHW(conv.getInput(), op, inputType)) ||
      failed(getStaticNCHW(conv.getResult(), op, outputType)))
    return failure();
  if (getRequiredI64Attr(op, "kernel_h") != 3 ||
      getRequiredI64Attr(op, "kernel_w") != 3 ||
      getRequiredI64Attr(op, "stride_h") != 2 ||
      getRequiredI64Attr(op, "stride_w") != 2 ||
      getRequiredI64Attr(op, "pad_h") != 1 ||
      getRequiredI64Attr(op, "pad_w") != 1) {
    op->emitError(
        "stride-2 tiling currently requires 3x3 kernel, stride 2, pad 1");
    return failure();
  }
  int64_t inputH = inputType.getDimSize(2);
  int64_t inputW = inputType.getDimSize(3);
  int64_t outputH = outputType.getDimSize(2);
  int64_t outputW = outputType.getDimSize(3);
  int64_t effectiveTileSize = capTileSizeToInput(op, tileSize);
  const auto descriptorId =
      op->getAttrOfType<StringAttr>("gsnn.template_descriptor");
  const TemplateDescriptor *descriptor =
      descriptorId ? lookupTemplateDescriptorById(descriptorId.getValue())
                   : nullptr;
  const bool descriptorFullPlane = descriptor && descriptor->fullPlaneSpatial;
  if (!descriptorFullPlane &&
      (inputH > effectiveTileSize || inputW > effectiveTileSize ||
       outputH > effectiveTileSize || outputW > effectiveTileSize)) {
    op->emitError(
        "stride-2 tiling currently supports one hardware-sized input tile");
    return failure();
  }
  if (outputH != (inputH - 1) / 2 + 1 ||
      outputW != (inputW - 1) / 2 + 1) {
    op->emitError("stride-2 convolution has inconsistent output geometry");
    return failure();
  }

  SpatialTile tile{0, 0, 0, outputH, outputW, 0, 0, inputH, inputW, 0, 0};
  OpBuilder builder(func.getContext());
  builder.setInsertionPoint(op);
  Value patch = createPatchGeometry(builder, op->getLoc(), conv.getInput(),
                                    inputType, tile, 0, 0, inputH, inputW);
  Operation *tiled = conv.clone();
  tiled->setOperand(0, patch);
  attachTileAttrs(tiled, tile);
  tiled->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
  if (!tiled->hasAttr("gsnn.original_block_name")) {
    if (auto blockName =
            tiled->getAttrOfType<StringAttr>("gsnn.block_name"))
      tiled->setAttr("gsnn.original_block_name", blockName);
  }
  auto originalBlockName =
      tiled->getAttrOfType<StringAttr>("gsnn.original_block_name");
  std::string tiledBlockName =
      originalBlockName ? originalBlockName.getValue().str() : "conv";
  tiledBlockName += "/spatial_tile_00";
  tiled->setAttr("gsnn.block_name", builder.getStringAttr(tiledBlockName));
  builder.insert(tiled);
  conv.getResult().replaceAllUsesWith(tiled->getResult(0));
  op->erase();
  return success();
}

static LogicalResult validateConv(Conv2DOp conv, int64_t tileSize,
                                  int64_t halo) {
  Operation *op = conv.getOperation();
  RankedTensorType inputType;
  RankedTensorType outputType;
  if (failed(getStaticNCHW(conv.getOperand(0), op, inputType)) ||
      failed(getStaticNCHW(conv.getResult(), op, outputType)))
    return failure();

  bool fusedUpsample = hasFusedUpsample(op);
  bool fusedPool = op->hasAttr("gsnn.fused_pool");
  if (fusedPool) {
    int64_t inputHeight = inputType.getDimSize(2);
    int64_t inputWidth = inputType.getDimSize(3);
    int64_t outputHeight = outputType.getDimSize(2);
    int64_t outputWidth = outputType.getDimSize(3);
    if (fusedUpsample || getRequiredI64Attr(op, "kernel_h") != 3 ||
        getRequiredI64Attr(op, "kernel_w") != 3 ||
        getRequiredI64Attr(op, "pad_h") != 1 ||
        getRequiredI64Attr(op, "pad_w") != 1 || !op->hasAttr("relu") ||
        inputHeight % 2 != 0 || inputWidth % 2 != 0 ||
        outputHeight != inputHeight / 2 || outputWidth != inputWidth / 2) {
      op->emitError(
          "fused conv+maxpool requires 3x3 pad-1 ReLU conv followed by exact "
          "2x2 stride-2 pooling");
      return failure();
    }
  } else if (fusedUpsample) {
    int64_t inputHeight = inputType.getDimSize(2);
    int64_t inputWidth = inputType.getDimSize(3);
    int64_t outputHeight = outputType.getDimSize(2);
    int64_t outputWidth = outputType.getDimSize(3);
    if (getRequiredI64Attr(op, "kernel_h") != 1 ||
        getRequiredI64Attr(op, "kernel_w") != 1 || halo != 0 ||
        outputHeight != 2 * inputHeight || outputWidth != 2 * inputWidth ||
        outputHeight != tileSize || outputWidth != tileSize) {
      op->emitError(
          "fused 2x upsample tiling currently requires 1x1 Conv, halo=0, "
          "and one even output tile");
      return failure();
    }
  } else if (inputType.getDimSize(2) != outputType.getDimSize(2) ||
             inputType.getDimSize(3) != outputType.getDimSize(3)) {
    op->emitError("first tiling pass requires stride-1 spatial-preserving conv2d");
    return failure();
  }
  if (getRequiredI64Attr(op, "stride_h") != 1 ||
      getRequiredI64Attr(op, "stride_w") != 1) {
    op->emitError("spatial tiling currently requires stride_h = stride_w = 1");
    return failure();
  }

  int64_t kernelH = getRequiredI64Attr(op, "kernel_h");
  int64_t kernelW = getRequiredI64Attr(op, "kernel_w");
  int64_t dilationH = 1;
  int64_t dilationW = 1;
  auto dilationHAttr = op->getAttrOfType<IntegerAttr>("dilation_h");
  auto dilationWAttr = op->getAttrOfType<IntegerAttr>("dilation_w");
  if (dilationHAttr)
    dilationH = dilationHAttr.getInt();
  if (dilationWAttr)
    dilationW = dilationWAttr.getInt();
  if (kernelH <= 0 || kernelW <= 0 || dilationH <= 0 || dilationW <= 0) {
    op->emitError("conv2d kernel and dilation dimensions must be positive");
    return failure();
  }
  int64_t padH = getRequiredI64Attr(op, "pad_h");
  int64_t padW = getRequiredI64Attr(op, "pad_w");
  if (padH < 0 || padW < 0) {
    op->emitError("spatial tiling requires non-negative padding");
    return failure();
  }
  // Logical padding is unavailable across an internal tile boundary.
  int64_t requiredKernelHaloH =
      std::max((kernelH - 1) * dilationH / 2, int64_t{0});
  int64_t requiredKernelHaloW =
      std::max((kernelW - 1) * dilationW / 2, int64_t{0});
  if (halo < requiredKernelHaloH || halo < requiredKernelHaloW) {
    op->emitError("halo is too small for the convolution kernel footprint");
    return failure();
  }

  int64_t inputHeight = inputType.getDimSize(2);
  int64_t inputWidth = inputType.getDimSize(3);
  int64_t minimumInputSize = fusedUpsample ? tileSize / 2 : tileSize;
  if (inputHeight < minimumInputSize || inputWidth < minimumInputSize) {
    op->emitError() << "spatial tiling currently requires input height and "
                       "width >= "
                    << minimumInputSize;
    return failure();
  }
  return success();
}

static LogicalResult validateConcat(ConcatOp concat, int64_t tileSize) {
  Operation *op = concat.getOperation();
  RankedTensorType outputType;
  if (failed(getStaticNCHW(concat.getResult(), op, outputType)))
    return failure();
  int64_t outputChannels = outputType.getDimSize(1);
  int64_t inputChannels = 0;
  for (Value input : concat.getOperands()) {
    RankedTensorType inputType;
    if (failed(getStaticNCHW(input, op, inputType)))
      return failure();
    if (inputType.getDimSize(2) != outputType.getDimSize(2) ||
        inputType.getDimSize(3) != outputType.getDimSize(3)) {
      op->emitError("concat inputs and output must have identical spatial dimensions");
      return failure();
    }
    if (inputType.getDimSize(2) < tileSize ||
        inputType.getDimSize(3) < tileSize) {
      op->emitError(
          "spatial tiling currently requires input height and width >= tile-size");
      return failure();
    }
    inputChannels += inputType.getDimSize(1);
  }
  if (inputChannels != outputChannels) {
    op->emitError("concat input channels do not sum to the output channel count");
    return failure();
  }
  return success();
}

static Value createPatchGeometry(OpBuilder &builder, Location loc,
                                 Value source, RankedTensorType sourceType,
                                 const SpatialTile &tile, int64_t patchY,
                                 int64_t patchX, int64_t patchH,
                                 int64_t patchW) {
  auto patchType = RankedTensorType::get(
      {1, sourceType.getDimSize(1), patchH, patchW},
      sourceType.getElementType());
  SmallVector<OpFoldResult> offsets = {
      builder.getIndexAttr(0), builder.getIndexAttr(0),
      builder.getIndexAttr(patchY), builder.getIndexAttr(patchX)};
  SmallVector<OpFoldResult> sizes = {
      builder.getIndexAttr(1), builder.getIndexAttr(sourceType.getDimSize(1)),
      builder.getIndexAttr(patchH), builder.getIndexAttr(patchW)};
  SmallVector<OpFoldResult> strides(4, builder.getIndexAttr(1));
  auto extract = tensor::ExtractSliceOp::create(
      builder, loc, patchType, source, offsets, sizes, strides);
  extract->setAttr("gsnn.tile_index", builder.getI64IntegerAttr(tile.index));
  extract->setAttr("gsnn.patch_extract", UnitAttr::get(builder.getContext()));
  return extract;
}

static Value createPatch(OpBuilder &builder, Location loc, Value source,
                         RankedTensorType sourceType, const SpatialTile &tile) {
  return createPatchGeometry(builder, loc, source, sourceType, tile,
                             tile.patchY, tile.patchX, tile.patchH,
                             tile.patchW);
}

static Value insertCore(OpBuilder &builder, Location loc, Value tileValue,
                        Value destination, const SpatialTile &tile,
                        int64_t channels) {
  auto tileType = cast<RankedTensorType>(tileValue.getType());
  auto coreType = RankedTensorType::get(
      {1, channels, tile.coreH, tile.coreW}, tileType.getElementType());
  SmallVector<OpFoldResult> coreOffsets = {
      builder.getIndexAttr(0), builder.getIndexAttr(0),
      builder.getIndexAttr(tile.coreOffsetY),
      builder.getIndexAttr(tile.coreOffsetX)};
  SmallVector<OpFoldResult> coreSizes = {
      builder.getIndexAttr(1), builder.getIndexAttr(channels),
      builder.getIndexAttr(tile.coreH), builder.getIndexAttr(tile.coreW)};
  SmallVector<OpFoldResult> strides(4, builder.getIndexAttr(1));
  Value core = tensor::ExtractSliceOp::create(
      builder, loc, coreType, tileValue, coreOffsets, coreSizes, strides);

  SmallVector<OpFoldResult> destinationOffsets = {
      builder.getIndexAttr(0), builder.getIndexAttr(0),
      builder.getIndexAttr(tile.coreY), builder.getIndexAttr(tile.coreX)};
  return tensor::InsertSliceOp::create(builder, loc, core, destination,
                                       destinationOffsets, coreSizes, strides);
}

static void attachTileAttrs(Operation *op, const SpatialTile &tile) {
  Builder builder(op->getContext());
  auto setI64 = [&](StringRef name, int64_t value) {
    op->setAttr(name, builder.getI64IntegerAttr(value));
  };
  setI64("gsnn.tile_index", tile.index);
  setI64("gsnn.core_y", tile.coreY);
  setI64("gsnn.core_x", tile.coreX);
  setI64("gsnn.core_h", tile.coreH);
  setI64("gsnn.core_w", tile.coreW);
  setI64("gsnn.patch_y", tile.patchY);
  setI64("gsnn.patch_x", tile.patchX);
  setI64("gsnn.patch_h", tile.patchH);
  setI64("gsnn.patch_w", tile.patchW);
  setI64("gsnn.core_offset_y", tile.coreOffsetY);
  setI64("gsnn.core_offset_x", tile.coreOffsetX);
}

static LogicalResult tileSingleMaxPool(func::FuncOp func, MaxPool2DOp pool,
                                       int64_t tileSize) {
  Operation *op = pool.getOperation();
  RankedTensorType inputType;
  RankedTensorType outputType;
  if (failed(getStaticNCHW(op->getOperand(0), op, inputType)) ||
      failed(getStaticNCHW(pool.getResult(), op, outputType)))
    return failure();

  if (getRequiredI64Attr(op, "kernel_h") != 2 ||
      getRequiredI64Attr(op, "kernel_w") != 2 ||
      getRequiredI64Attr(op, "stride_h") != 2 ||
      getRequiredI64Attr(op, "stride_w") != 2 ||
      getRequiredI64Attr(op, "pad_h") != 0 ||
      getRequiredI64Attr(op, "pad_w") != 0) {
    op->emitError(
        "spatial tiling currently supports only 2x2 stride-2 pad-0 maxpool");
    return failure();
  }
  if (inputType.getDimSize(1) != outputType.getDimSize(1) ||
      outputType.getDimSize(2) != inputType.getDimSize(2) / 2 ||
      outputType.getDimSize(3) != inputType.getDimSize(3) / 2) {
    op->emitError(
        "maxpool tiling requires 2x2 stride-2 pad-0 pooling with matching channels");
    return failure();
  }

  auto setBlockName = [](Operation *tiledOp, int64_t tileIndex) {
    Builder builder(tiledOp->getContext());
    if (!tiledOp->hasAttr("gsnn.original_block_name")) {
      if (auto blockName =
              tiledOp->getAttrOfType<StringAttr>("gsnn.block_name"))
        tiledOp->setAttr("gsnn.original_block_name", blockName);
    }
    auto originalBlockName =
        tiledOp->getAttrOfType<StringAttr>("gsnn.original_block_name");
    std::string tiledBlockName =
        originalBlockName ? originalBlockName.getValue().str() : "pool";
    tiledBlockName += "/spatial_tile_";
    if (tileIndex < 10)
      tiledBlockName += "0";
    tiledBlockName += std::to_string(tileIndex);
    tiledOp->setAttr("gsnn.block_name",
                     builder.getStringAttr(tiledBlockName));
  };

  // A pool whose input is larger than one hardware tile is planned in output
  // coordinates. Each output tile maps to a non-overlapping 2x input patch.
  if (inputType.getDimSize(2) > tileSize ||
      inputType.getDimSize(3) > tileSize) {
    if (tileSize % 2 != 0) {
      op->emitError("multi-tile maxpool requires an even tile-size");
      return failure();
    }
    SmallVector<SpatialTile> tiles;
    if (failed(planTiles(outputType.getDimSize(2), outputType.getDimSize(3),
                         tileSize / 2, 0, 2, op, tiles)))
      return failure();

    OpBuilder builder(func.getContext());
    SmallVector<Value> poolTiles;
    poolTiles.reserve(tiles.size());
    for (const SpatialTile &poolTile : tiles) {
      SpatialTile inputTile{poolTile.index,
                            2 * poolTile.coreY,
                            2 * poolTile.coreX,
                            2 * poolTile.coreH,
                            2 * poolTile.coreW,
                            2 * poolTile.patchY,
                            2 * poolTile.patchX,
                            2 * poolTile.patchH,
                            2 * poolTile.patchW,
                            2 * poolTile.coreOffsetY,
                            2 * poolTile.coreOffsetX};
      builder.setInsertionPoint(pool);
      Value patch = createPatch(builder, pool.getLoc(), op->getOperand(0),
                                inputType, inputTile);
      Operation *tiledPool = pool.clone();
      tiledPool->setOperand(0, patch);
      auto tiledPoolType = RankedTensorType::get(
          {1, outputType.getDimSize(1), poolTile.patchH, poolTile.patchW},
          outputType.getElementType());
      tiledPool->getResult(0).setType(tiledPoolType);
      attachTileAttrs(tiledPool, poolTile);
      tiledPool->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
      setBlockName(tiledPool, poolTile.index);
      builder.insert(tiledPool);
      poolTiles.push_back(tiledPool->getResult(0));
    }

    auto empty = tensor::EmptyOp::create(
        builder, pool.getLoc(), outputType.getShape(),
        outputType.getElementType());
    Value assembled = empty.getResult();
    for (auto [index, poolTile] : llvm::enumerate(tiles))
      assembled = insertCore(builder, pool.getLoc(), poolTiles[index],
                             assembled, poolTile,
                             outputType.getDimSize(1));
    pool.getResult().replaceAllUsesWith(assembled);
    pool.erase();
    return success();
  }

  int64_t effectiveTileSize = capTileSizeToInput(op, tileSize);
  if (inputType.getDimSize(2) != effectiveTileSize ||
      inputType.getDimSize(3) != effectiveTileSize ||
      outputType.getDimSize(2) != effectiveTileSize / 2 ||
      outputType.getDimSize(3) != effectiveTileSize / 2) {
    op->emitError(
        "standalone maxpool tiling currently requires one full tile input");
    return failure();
  }

  SpatialTile tile{0,
                   0,
                   0,
                   outputType.getDimSize(2),
                   outputType.getDimSize(3),
                   0,
                   0,
                   inputType.getDimSize(2),
                   inputType.getDimSize(3),
                   0,
                   0};
  OpBuilder builder(func.getContext());
  builder.setInsertionPoint(pool);
  Value patch = createPatch(builder, pool.getLoc(), op->getOperand(0),
                            inputType, tile);
  Operation *tiledOp = pool.clone();
  tiledOp->setOperand(0, patch);
  attachTileAttrs(tiledOp, tile);
  tiledOp->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
  setBlockName(tiledOp, 0);
  builder.setInsertionPoint(pool);
  builder.insert(tiledOp);
  pool.getResult().replaceAllUsesWith(tiledOp->getResult(0));
  pool.erase();
  return success();
}

static LogicalResult tileSingleConvThenMaxPool(func::FuncOp func,
                                               Conv2DOp conv,
                                               MaxPool2DOp pool,
                                               int64_t tileSize,
                                               int64_t halo) {
  Operation *convOp = conv.getOperation();
  Operation *poolOp = pool.getOperation();
  RankedTensorType inputType;
  RankedTensorType convType;
  RankedTensorType poolType;
  if (failed(getStaticNCHW(conv.getOperand(0), convOp, inputType)) ||
      failed(getStaticNCHW(conv.getResult(), convOp, convType)) ||
      failed(getStaticNCHW(pool.getResult(), poolOp, poolType)))
    return failure();

  if (failed(validateConv(conv, tileSize, halo)))
    return failure();
  if (!conv.getResult().hasOneUse() ||
      conv.getResult().use_begin()->getOwner() != poolOp) {
    convOp->emitError(
        "conv+maxpool tiling requires the pool to be the conv's only use");
    return failure();
  }
  if (tileSize % 2 != 0) {
    poolOp->emitError("maxpool tiling requires an even tile-size");
    return failure();
  }
  if (getRequiredI64Attr(poolOp, "kernel_h") != 2 ||
      getRequiredI64Attr(poolOp, "kernel_w") != 2 ||
      getRequiredI64Attr(poolOp, "stride_h") != 2 ||
      getRequiredI64Attr(poolOp, "stride_w") != 2 ||
      getRequiredI64Attr(poolOp, "pad_h") != 0 ||
      getRequiredI64Attr(poolOp, "pad_w") != 0) {
    poolOp->emitError(
        "conv+maxpool tiling requires 2x2 stride-2 pad-0 maxpool");
    return failure();
  }
  if (inputType.getDimSize(2) != convType.getDimSize(2) ||
      inputType.getDimSize(3) != convType.getDimSize(3) ||
      convType.getDimSize(2) % 2 != 0 ||
      convType.getDimSize(3) % 2 != 0 ||
      poolType.getDimSize(1) != convType.getDimSize(1) ||
      poolType.getDimSize(2) != convType.getDimSize(2) / 2 ||
      poolType.getDimSize(3) != convType.getDimSize(3) / 2) {
    poolOp->emitError(
        "conv+maxpool tiling requires spatial-preserving conv followed by "
        "exact 2x2 stride-2 pooling");
    return failure();
  }

  SmallVector<SpatialTile> tiles;
  if (failed(planTiles(convType.getDimSize(2), convType.getDimSize(3),
                       tileSize, halo, 2, poolOp, tiles)))
    return failure();

  auto setBlockName = [](Operation *tiledOp, StringRef fallback,
                         int64_t tileIndex) {
    Builder builder(tiledOp->getContext());
    if (!tiledOp->hasAttr("gsnn.original_block_name")) {
      if (auto blockName =
              tiledOp->getAttrOfType<StringAttr>("gsnn.block_name"))
        tiledOp->setAttr("gsnn.original_block_name", blockName);
    }
    auto originalBlockName =
        tiledOp->getAttrOfType<StringAttr>("gsnn.original_block_name");
    std::string tiledBlockName =
        originalBlockName ? originalBlockName.getValue().str() : fallback.str();
    tiledBlockName += "/spatial_tile_";
    if (tileIndex < 10)
      tiledBlockName += "0";
    tiledBlockName += std::to_string(tileIndex);
    tiledOp->setAttr("gsnn.block_name",
                     builder.getStringAttr(tiledBlockName));
  };

  OpBuilder builder(func.getContext());
  SmallVector<Value> poolTiles;
  poolTiles.reserve(tiles.size());
  for (const SpatialTile &tile : tiles) {
    if (tile.coreY % 2 != 0 || tile.coreX % 2 != 0 ||
        tile.coreH % 2 != 0 || tile.coreW % 2 != 0 ||
        tile.patchY % 2 != 0 || tile.patchX % 2 != 0 ||
        tile.coreOffsetY % 2 != 0 || tile.coreOffsetX % 2 != 0) {
      poolOp->emitError(
          "conv+maxpool tiles must align to the 2x2 pooling grid");
      return failure();
    }
    SpatialTile poolTile{tile.index,
                         tile.coreY / 2,
                         tile.coreX / 2,
                         tile.coreH / 2,
                         tile.coreW / 2,
                         tile.patchY / 2,
                         tile.patchX / 2,
                         tile.patchH / 2,
                         tile.patchW / 2,
                         tile.coreOffsetY / 2,
                         tile.coreOffsetX / 2};

    builder.setInsertionPoint(convOp);
    Value patch = createPatch(builder, convOp->getLoc(), conv.getOperand(0),
                              inputType, tile);
    Operation *tiledConv = conv.clone();
    tiledConv->setOperand(0, patch);
    auto tiledConvType = RankedTensorType::get(
        {1, convType.getDimSize(1), tile.patchH, tile.patchW},
        convType.getElementType());
    tiledConv->getResult(0).setType(tiledConvType);
    attachTileAttrs(tiledConv, tile);
    tiledConv->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
    setBlockName(tiledConv, "conv", tile.index);
    builder.insert(tiledConv);

    builder.setInsertionPoint(poolOp);
    Operation *tiledPool = pool.clone();
    tiledPool->setOperand(0, tiledConv->getResult(0));
    auto tiledPoolType = RankedTensorType::get(
        {1, poolType.getDimSize(1), poolTile.patchH, poolTile.patchW},
        poolType.getElementType());
    tiledPool->getResult(0).setType(tiledPoolType);
    attachTileAttrs(tiledPool, poolTile);
    tiledPool->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(1));
    setBlockName(tiledPool, "pool", tile.index);
    builder.insert(tiledPool);
    poolTiles.push_back(tiledPool->getResult(0));
  }

  Value assembled = poolTiles.front();
  bool wholeTensor = tiles.size() == 1;
  if (wholeTensor) {
    const SpatialTile &tile = tiles.front();
    wholeTensor = tile.coreY == 0 && tile.coreX == 0 &&
                  tile.coreH == poolType.getDimSize(2) &&
                  tile.coreW == poolType.getDimSize(3) &&
                  tile.coreOffsetY == 0 && tile.coreOffsetX == 0;
  }
  if (!wholeTensor) {
    auto empty = tensor::EmptyOp::create(
        builder, poolOp->getLoc(), poolType.getShape(),
        poolType.getElementType());
    assembled = empty.getResult();
    for (auto [index, tile] : llvm::enumerate(tiles)) {
      SpatialTile poolTile{tile.index,
                           tile.coreY / 2,
                           tile.coreX / 2,
                           tile.coreH / 2,
                           tile.coreW / 2,
                           tile.patchY / 2,
                           tile.patchX / 2,
                           tile.patchH / 2,
                           tile.patchW / 2,
                           tile.coreOffsetY / 2,
                           tile.coreOffsetX / 2};
      assembled = insertCore(builder, poolOp->getLoc(),
                             poolTiles[index], assembled, poolTile,
                             poolType.getDimSize(1));
    }
  }

  pool.getResult().replaceAllUsesWith(assembled);
  pool.erase();
  conv.erase();
  return success();
}

static LogicalResult foldLegacyFusedPools(func::FuncOp func) {
  SmallVector<MaxPool2DOp> fusedPools;
  func.walk([&](MaxPool2DOp pool) {
    if (pool->hasAttr("gsnn.fused_into_producer"))
      fusedPools.push_back(pool);
  });

  for (MaxPool2DOp pool : fusedPools) {
    auto conv = pool.getInput().getDefiningOp<Conv2DOp>();
    if (!conv || !conv->hasAttr("gsnn.fused_pool")) {
      pool.emitError("fused maxpool is missing its fused conv producer");
      return failure();
    }
    if (!conv.getResult().hasOneUse() ||
        conv.getResult().use_begin()->getOwner() != pool.getOperation()) {
      pool.emitError("fused maxpool must be the conv's only use");
      return failure();
    }
    auto convType = dyn_cast<RankedTensorType>(conv.getResult().getType());
    auto poolType = dyn_cast<RankedTensorType>(pool.getResult().getType());
    if (!convType || !poolType || convType.getRank() != 4 ||
        poolType.getRank() != 4 ||
        poolType.getDimSize(1) != convType.getDimSize(1) ||
        poolType.getDimSize(2) != convType.getDimSize(2) / 2 ||
        poolType.getDimSize(3) != convType.getDimSize(3) / 2) {
      pool.emitError("fused maxpool has incompatible tensor geometry");
      return failure();
    }
    conv.getResult().setType(poolType);
    pool.getResult().replaceAllUsesWith(conv.getResult());
    pool.erase();
  }
  return success();
}

static LogicalResult tileSingleFusedConvPool(func::FuncOp func, Conv2DOp conv,
                                             int64_t tileSize, int64_t halo) {
  Operation *convOp = conv.getOperation();
  RankedTensorType inputType;
  RankedTensorType outputType;
  if (failed(getStaticNCHW(conv.getInput(), convOp, inputType)) ||
      failed(getStaticNCHW(conv.getResult(), convOp, outputType)))
    return failure();
  if (!convOp->hasAttr("gsnn.fused_pool")) {
    convOp->emitError("expected a fused conv+maxpool operation");
    return failure();
  }
  int64_t effectiveTileSize = capTileSizeToInput(convOp, tileSize);
  if (failed(validateConv(conv, effectiveTileSize, halo)))
    return failure();

  SmallVector<SpatialTile> tiles;
  if (failed(planTiles(inputType.getDimSize(2), inputType.getDimSize(3),
                       effectiveTileSize, halo, 2, convOp, tiles)))
    return failure();

  OpBuilder builder(func.getContext());
  SmallVector<Value> tileValues;
  tileValues.reserve(tiles.size());
  for (const SpatialTile &tile : tiles) {
    if (tile.coreY % 2 != 0 || tile.coreX % 2 != 0 ||
        tile.coreH % 2 != 0 || tile.coreW % 2 != 0 ||
        tile.patchY % 2 != 0 || tile.patchX % 2 != 0 ||
        tile.coreOffsetY % 2 != 0 || tile.coreOffsetX % 2 != 0) {
      convOp->emitError(
          "fused conv+maxpool tiles must align to the 2x2 pooling grid");
      return failure();
    }
    SpatialTile poolTile{tile.index,
                         tile.coreY / 2,
                         tile.coreX / 2,
                         tile.coreH / 2,
                         tile.coreW / 2,
                         tile.patchY / 2,
                         tile.patchX / 2,
                         tile.patchH / 2,
                         tile.patchW / 2,
                         tile.coreOffsetY / 2,
                         tile.coreOffsetX / 2};

    builder.setInsertionPoint(convOp);
    Value patch = createPatch(builder, convOp->getLoc(), conv.getInput(),
                              inputType, tile);
    Operation *tiledConv = conv.clone();
    tiledConv->setOperand(0, patch);
    auto tiledType = RankedTensorType::get(
        {1, outputType.getDimSize(1), poolTile.patchH, poolTile.patchW},
        outputType.getElementType());
    tiledConv->getResult(0).setType(tiledType);
    // The result is pooled, but the fused template consumes the pre-pool
    // conv patch. Keep core coordinates in pooled space and patch metadata in
    // the original conv input space.
    SpatialTile attrTile{tile.index,
                         poolTile.coreY,
                         poolTile.coreX,
                         poolTile.coreH,
                         poolTile.coreW,
                         tile.patchY,
                         tile.patchX,
                         tile.patchH,
                         tile.patchW,
                         poolTile.coreOffsetY,
                         poolTile.coreOffsetX};
    attachTileAttrs(tiledConv, attrTile);
    tiledConv->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
    if (!tiledConv->hasAttr("gsnn.original_block_name")) {
      if (auto blockName =
              tiledConv->getAttrOfType<StringAttr>("gsnn.block_name"))
        tiledConv->setAttr("gsnn.original_block_name", blockName);
    }
    auto originalBlockName =
        tiledConv->getAttrOfType<StringAttr>("gsnn.original_block_name");
    std::string tiledBlockName =
        originalBlockName ? originalBlockName.getValue().str() : "conv_pool";
    tiledBlockName += "/spatial_tile_";
    if (tile.index < 10)
      tiledBlockName += "0";
    tiledBlockName += std::to_string(tile.index);
    tiledConv->setAttr("gsnn.block_name",
                       builder.getStringAttr(tiledBlockName));
    builder.insert(tiledConv);
    tileValues.push_back(tiledConv->getResult(0));
  }

  Value assembled = tileValues.front();
  bool wholeTensor = tiles.size() == 1;
  if (wholeTensor) {
    const SpatialTile &tile = tiles.front();
    wholeTensor = tile.coreY == 0 && tile.coreX == 0 &&
                  tile.coreH == outputType.getDimSize(2) &&
                  tile.coreW == outputType.getDimSize(3) &&
                  tile.coreOffsetY == 0 && tile.coreOffsetX == 0;
  }
  if (!wholeTensor) {
    auto empty = tensor::EmptyOp::create(
        builder, convOp->getLoc(), outputType.getShape(),
        outputType.getElementType());
    assembled = empty.getResult();
    for (auto [index, tile] : llvm::enumerate(tiles)) {
      SpatialTile poolTile{tile.index,
                           tile.coreY / 2,
                           tile.coreX / 2,
                           tile.coreH / 2,
                           tile.coreW / 2,
                           tile.patchY / 2,
                           tile.patchX / 2,
                           tile.patchH / 2,
                           tile.patchW / 2,
                           tile.coreOffsetY / 2,
                           tile.coreOffsetX / 2};
      assembled = insertCore(builder, convOp->getLoc(), tileValues[index],
                             assembled, poolTile,
                             outputType.getDimSize(1));
    }
  }

  conv.getResult().replaceAllUsesWith(assembled);
  conv.erase();
  return success();
}

static bool isFusedPoolConv(Operation *op) {
  return isa<Conv2DOp>(op) && op->hasAttr("gsnn.fused_pool");
}

static int64_t getKernelHalo(Operation *op) {
  auto conv = dyn_cast<Conv2DOp>(op);
  if (!conv)
    return 0;
  int64_t kernelH = getRequiredI64Attr(op, "kernel_h");
  int64_t kernelW = getRequiredI64Attr(op, "kernel_w");
  int64_t dilationH = 1;
  int64_t dilationW = 1;
  if (auto attr = op->getAttrOfType<IntegerAttr>("dilation_h"))
    dilationH = attr.getInt();
  if (auto attr = op->getAttrOfType<IntegerAttr>("dilation_w"))
    dilationW = attr.getInt();
  return std::max((kernelH - 1) * dilationH / 2,
                  (kernelW - 1) * dilationW / 2);
}

static LogicalResult tileWholeSpatialOp(func::FuncOp func, Operation *op,
                                        int64_t tileSize) {
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType || resultType.getRank() != 4) {
    op->emitError("mixed-scale tiling requires rank-4 spatial results");
    return failure();
  }
  int64_t height = resultType.getDimSize(2);
  int64_t width = resultType.getDimSize(3);
  if (height <= 0 || width <= 0 || height > tileSize || width > tileSize) {
    op->emitError()
        << "mixed-scale tiling currently supports non-fused spatial ops up "
           "to one hardware tile; got "
        << height << "x" << width << " with tile-size=" << tileSize;
    return failure();
  }

  int64_t opTileSize = std::max(height, width);
  int64_t halo = getKernelHalo(op);
  if (auto conv = dyn_cast<Conv2DOp>(op)) {
    if (failed(validateConv(conv, opTileSize, halo)))
      return failure();
  } else if (auto concat = dyn_cast<ConcatOp>(op)) {
    if (failed(validateConcat(concat, opTileSize)))
      return failure();
  }

  SpatialTile tile{0, 0, 0, height, width, 0, 0, height, width, 0, 0};
  OpBuilder builder(func.getContext());
  builder.setInsertionPoint(op);
  Operation *tiledOp = op->clone();
  attachTileAttrs(tiledOp, tile);
  tiledOp->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
  if (!tiledOp->hasAttr("gsnn.original_block_name")) {
    if (auto blockName = tiledOp->getAttrOfType<StringAttr>("gsnn.block_name"))
      tiledOp->setAttr("gsnn.original_block_name", blockName);
  }
  auto originalBlockName =
      tiledOp->getAttrOfType<StringAttr>("gsnn.original_block_name");
  std::string tiledBlockName =
      originalBlockName ? originalBlockName.getValue().str() : "block";
  tiledBlockName += "/spatial_tile_00";
  tiledOp->setAttr("gsnn.block_name",
                   builder.getStringAttr(tiledBlockName));
  builder.insert(tiledOp);
  op->getResult(0).replaceAllUsesWith(tiledOp->getResult(0));
  op->erase();
  return success();
}

static LogicalResult tileSpatialPreservingConv(func::FuncOp func,
                                               Conv2DOp conv,
                                               int64_t tileSize,
                                               int64_t halo) {
  Operation *op = conv.getOperation();
  RankedTensorType inputType;
  RankedTensorType outputType;
  if (failed(getStaticNCHW(conv.getOperand(0), op, inputType)) ||
      failed(getStaticNCHW(conv.getResult(), op, outputType)))
    return failure();
  if (failed(validateConv(conv, tileSize, halo)))
    return failure();

  SmallVector<SpatialTile> tiles;
  if (failed(planTiles(outputType.getDimSize(2), outputType.getDimSize(3),
                       tileSize, halo, 2, op, tiles)))
    return failure();

  OpBuilder builder(func.getContext());
  SmallVector<Value> convTiles;
  convTiles.reserve(tiles.size());
  for (const SpatialTile &tile : tiles) {
    builder.setInsertionPoint(op);
    Value patch = createPatch(builder, op->getLoc(), conv.getOperand(0),
                              inputType, tile);
    Operation *tiledConv = conv.clone();
    tiledConv->setOperand(0, patch);
    auto tiledType = RankedTensorType::get(
        {1, outputType.getDimSize(1), tile.patchH, tile.patchW},
        outputType.getElementType());
    tiledConv->getResult(0).setType(tiledType);
    attachTileAttrs(tiledConv, tile);
    tiledConv->setAttr("gsnn.logical_id", builder.getI64IntegerAttr(0));
    if (!tiledConv->hasAttr("gsnn.original_block_name")) {
      if (auto blockName =
              tiledConv->getAttrOfType<StringAttr>("gsnn.block_name"))
        tiledConv->setAttr("gsnn.original_block_name", blockName);
    }
    auto originalBlockName =
        tiledConv->getAttrOfType<StringAttr>("gsnn.original_block_name");
    std::string tiledBlockName =
        originalBlockName ? originalBlockName.getValue().str() : "conv";
    tiledBlockName += "/spatial_tile_";
    if (tile.index < 10)
      tiledBlockName += "0";
    tiledBlockName += std::to_string(tile.index);
    tiledConv->setAttr("gsnn.block_name",
                       builder.getStringAttr(tiledBlockName));
    builder.insert(tiledConv);
    convTiles.push_back(tiledConv->getResult(0));
  }

  Value assembled = convTiles.front();
  bool wholeTensor = tiles.size() == 1;
  if (wholeTensor) {
    const SpatialTile &tile = tiles.front();
    wholeTensor = tile.coreY == 0 && tile.coreX == 0 &&
                  tile.coreH == outputType.getDimSize(2) &&
                  tile.coreW == outputType.getDimSize(3) &&
                  tile.coreOffsetY == 0 && tile.coreOffsetX == 0;
  }
  if (!wholeTensor) {
    auto empty = tensor::EmptyOp::create(
        builder, op->getLoc(), outputType.getShape(),
        outputType.getElementType());
    assembled = empty.getResult();
    for (auto [index, tile] : llvm::enumerate(tiles))
      assembled = insertCore(builder, op->getLoc(), convTiles[index],
                             assembled, tile, outputType.getDimSize(1));
  }

  conv.getResult().replaceAllUsesWith(assembled);
  op->erase();
  return success();
}

static SmallVector<Operation *> collectUntiledSpatialOps(func::FuncOp func) {
  SmallVector<Operation *> spatialOps;
  for (Operation &op : func.getBody().front()) {
    if ((isa<Conv2DOp, MaxPool2DOp, ConcatOp>(&op)) &&
        !op.hasAttr("gsnn.tile_index"))
      spatialOps.push_back(&op);
  }
  return spatialOps;
}

static void renumberMixedSpatialLogicalGroups(func::FuncOp func) {
  llvm::StringMap<int64_t> logicalIdByBlock;
  int64_t nextLogicalId = 0;
  for (Operation &op : func.getBody().front()) {
    if (!isa<Conv2DOp, MaxPool2DOp, ConcatOp>(&op))
      continue;
    auto original =
        op.getAttrOfType<StringAttr>("gsnn.original_block_name");
    if (!original)
      continue;
    std::string key = original.getValue().str();
    auto [it, inserted] = logicalIdByBlock.try_emplace(key, nextLogicalId);
    if (inserted)
      ++nextLogicalId;
    op.setAttr("gsnn.logical_id",
               IntegerAttr::get(IntegerType::get(func.getContext(), 64),
                                it->second));
  }
}

static LogicalResult tileMixedSpatialGraphByOp(func::FuncOp func,
                                               int64_t tileSize) {
  while (true) {
    SmallVector<Operation *> untiled = collectUntiledSpatialOps(func);
    if (untiled.empty()) {
      renumberMixedSpatialLogicalGroups(func);
      return success();
    }
    size_t previousCount = untiled.size();
    Operation *op = untiled.front();
    auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
    int64_t height = resultType.getDimSize(2);
    int64_t width = resultType.getDimSize(3);

    LogicalResult result = failure();
    if (auto conv = dyn_cast<Conv2DOp>(op)) {
      if (isFusedPoolConv(op)) {
        result = tileSingleFusedConvPool(func, conv, tileSize,
                                         std::max(getKernelHalo(op), int64_t{0}));
      } else if (getRequiredI64Attr(op, "stride_h") == 2 &&
                 getRequiredI64Attr(op, "stride_w") == 2) {
        result = tileSingleStride2Conv(func, conv, tileSize);
      } else if (height > tileSize || width > tileSize) {
        result = tileSpatialPreservingConv(
            func, conv, tileSize, std::max(getKernelHalo(op), int64_t{0}));
      } else {
        result = tileWholeSpatialOp(func, op, tileSize);
      }
    } else if (auto pool = dyn_cast<MaxPool2DOp>(op)) {
      result = tileSingleMaxPool(func, pool, tileSize);
    } else if (height <= tileSize && width <= tileSize) {
      result = tileWholeSpatialOp(func, op, tileSize);
    } else {
      auto blockName = op->getAttrOfType<StringAttr>("gsnn.block_name");
      op->emitError()
          << "mixed-scale tiling has no path for block "
          << (blockName ? blockName.getValue() : llvm::StringRef("<unnamed>"))
          << " with " << height << "x" << width
          << " output and tile-size=" << tileSize;
      return failure();
    }
    if (failed(result))
      return failure();
    if (collectUntiledSpatialOps(func).size() >= previousCount) {
      func.emitError("mixed-scale spatial tiling made no forward progress");
      return failure();
    }
  }
}

struct GSNNTileSpatialPass
    : public impl::GSNNTileSpatialBase<GSNNTileSpatialPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!func.getBody().hasOneBlock()) {
      func.emitError("spatial tiling requires a single-block function");
      signalPassFailure();
      return;
    }
    if (halo >= 0 && tileSize <= 2 * halo) {
      func.emitError("tile-size must be greater than 2 * halo");
      signalPassFailure();
      return;
    }

    if (failed(foldLegacyFusedPools(func))) {
      signalPassFailure();
      return;
    }

    Block &body = func.getBody().front();
    SmallVector<Operation *> spatialOps;
    llvm::DenseSet<Operation *> spatialSet;
    for (Operation &op : body) {
      if (isa<Conv2DOp, MaxPool2DOp, ConcatOp>(&op)) {
        spatialOps.push_back(&op);
        spatialSet.insert(&op);
      }
    }
    if (spatialOps.empty()) {
      func.emitError("spatial tiling found no gsnn.conv2d, maxpool2d, or concat ops");
      signalPassFailure();
      return;
    }

    RankedTensorType firstSpatialType;
    bool mixedSpatialDimensions = false;
    for (Operation *op : spatialOps) {
      auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!resultType || resultType.getRank() != 4)
        continue;
      if (!firstSpatialType) {
        firstSpatialType = resultType;
        continue;
      }
      if (resultType.getDimSize(2) != firstSpatialType.getDimSize(2) ||
          resultType.getDimSize(3) != firstSpatialType.getDimSize(3)) {
        mixedSpatialDimensions = true;
        break;
      }
    }
    if (mixedSpatialDimensions) {
      if (failed(tileMixedSpatialGraphByOp(func, tileSize))) {
        signalPassFailure();
        return;
      }
      return;
    }

    int64_t effectiveHalo = halo;
    if (failed(resolveRequiredHalo(spatialOps, spatialSet, halo, effectiveHalo))) {
      signalPassFailure();
      return;
    }
    if (tileSize <= 2 * effectiveHalo) {
      func.emitError() << "tile-size=" << tileSize
                       << " must be greater than 2 * effective halo="
                       << effectiveHalo;
      signalPassFailure();
      return;
    }

    if (spatialOps.size() == 1 && isa<Conv2DOp>(spatialOps.front())) {
      auto conv = cast<Conv2DOp>(spatialOps.front());
      if (getRequiredI64Attr(conv, "stride_h") == 2 &&
          getRequiredI64Attr(conv, "stride_w") == 2) {
        if (failed(tileSingleStride2Conv(func, conv, tileSize)))
          signalPassFailure();
        return;
      }
    }

    if (spatialOps.size() == 1 && isa<Conv2DOp>(spatialOps.front()) &&
        spatialOps.front()->hasAttr("gsnn.fused_pool")) {
      if (failed(tileSingleFusedConvPool(
              func, cast<Conv2DOp>(spatialOps.front()), tileSize,
              effectiveHalo)))
        signalPassFailure();
      return;
    }

    if (spatialOps.size() == 1 && isa<MaxPool2DOp>(spatialOps.front())) {
      if (failed(tileSingleMaxPool(func, cast<MaxPool2DOp>(spatialOps.front()),
                                  tileSize)))
        signalPassFailure();
      return;
    }

    if (spatialOps.size() == 2 && isa<Conv2DOp>(spatialOps[0]) &&
        isa<MaxPool2DOp>(spatialOps[1])) {
      if (failed(tileSingleConvThenMaxPool(
              func, cast<Conv2DOp>(spatialOps[0]),
              cast<MaxPool2DOp>(spatialOps[1]), tileSize, effectiveHalo)))
        signalPassFailure();
      return;
    }

    Operation *firstSpatialOp = spatialOps.front();
    RankedTensorType firstResultType;
    for (Operation *op : spatialOps) {
      if (op->getNumResults() != 1 || !isa<RankedTensorType>(op->getResult(0).getType())) {
        op->emitError("spatial tiling requires exactly one ranked tensor result");
        signalPassFailure();
        return;
      }
      auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
      if (!firstResultType)
        firstResultType = resultType;
      if (resultType.getRank() != 4 ||
          resultType.getDimSize(2) != firstResultType.getDimSize(2) ||
          resultType.getDimSize(3) != firstResultType.getDimSize(3)) {
        op->emitError(
            "tile-major spatial tiling requires identical logical spatial dimensions");
        signalPassFailure();
        return;
      }
      if (auto conv = dyn_cast<Conv2DOp>(op)) {
        if (failed(validateConv(conv, tileSize, effectiveHalo))) {
          signalPassFailure();
          return;
        }
      } else if (auto concat = dyn_cast<ConcatOp>(op)) {
        if (failed(validateConcat(concat, tileSize))) {
          signalPassFailure();
          return;
        }
      }

      // Tile-major cloning happens at the first spatial op. Any non-spatial
      // value consumed by the graph must already dominate that insertion point.
      for (Value operand : op->getOperands()) {
        Operation *definition = operand.getDefiningOp();
        if (!definition || spatialSet.contains(definition))
          continue;
        if (definition->getBlock() != &body ||
            !definition->isBeforeInBlock(firstSpatialOp)) {
          op->emitError(
              "non-spatial operands must dominate the first spatial op");
          signalPassFailure();
          return;
        }
      }
    }

    int64_t height = firstResultType.getDimSize(2);
    int64_t width = firstResultType.getDimSize(3);
    SmallVector<SpatialTile> tiles;
    if (failed(planTiles(height, width, tileSize, effectiveHalo, 1,
                             firstSpatialOp, tiles))) {
      signalPassFailure();
      return;
    }

    SmallVector<bool> needsAssembly;
    needsAssembly.reserve(spatialOps.size());
    for (Operation *op : spatialOps) {
      bool hasExternalUse = false;
      for (OpOperand &use : op->getResult(0).getUses()) {
        if (!spatialSet.contains(use.getOwner())) {
          hasExternalUse = true;
          break;
        }
      }
      if (hasExternalUse && tiles.size() == 1) {
        const SpatialTile &tile = tiles.front();
        auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
        hasExternalUse =
            tile.coreOffsetY != 0 || tile.coreOffsetX != 0 ||
            tile.coreH != resultType.getDimSize(2) ||
            tile.coreW != resultType.getDimSize(3);
      }
      needsAssembly.push_back(hasExternalUse);
    }

    OpBuilder builder(func.getContext());
    builder.setInsertionPoint(firstSpatialOp);
    llvm::DenseMap<Operation *, SmallVector<Value>> tileValues;
    llvm::DenseMap<Operation *, int64_t> logicalIds;
    for (auto [index, op] : llvm::enumerate(spatialOps))
      logicalIds[op] = static_cast<int64_t>(index);

    for (const SpatialTile &tile : tiles) {
      llvm::DenseMap<Value, Value> tilePatches;
      auto getInputPatch = [&](Value input, Location loc) {
        Value &patch = tilePatches[input];
        if (!patch) {
          patch = createPatch(builder, loc, input,
                              cast<RankedTensorType>(input.getType()), tile);
        }
        return patch;
      };

      for (Operation *op : spatialOps) {
        Location loc = op->getLoc();
        SmallVector<Value> tiledOperands;
        if (auto conv = dyn_cast<Conv2DOp>(op)) {
          Value input = conv.getOperand(0);
          if (Operation *definition = input.getDefiningOp();
              definition && spatialSet.contains(definition)) {
            tiledOperands.push_back(tileValues[definition][tile.index]);
          } else if (hasFusedUpsample(op)) {
            auto inputType = cast<RankedTensorType>(input.getType());
            if (tile.patchY % 2 != 0 || tile.patchX % 2 != 0 ||
                tile.patchH % 2 != 0 || tile.patchW % 2 != 0) {
              op->emitError(
                  "fused 2x upsample requires an even aligned input patch");
              signalPassFailure();
              return;
            }
            tiledOperands.push_back(createPatchGeometry(
                builder, loc, input, inputType, tile, tile.patchY / 2,
                tile.patchX / 2, tile.patchH / 2, tile.patchW / 2));
          } else {
            tiledOperands.push_back(getInputPatch(input, loc));
          }
          tiledOperands.push_back(conv.getOperand(1));
          tiledOperands.push_back(conv.getOperand(2));
        } else {
          for (Value input : op->getOperands()) {
            if (Operation *definition = input.getDefiningOp();
                definition && spatialSet.contains(definition)) {
              tiledOperands.push_back(tileValues[definition][tile.index]);
            } else {
              tiledOperands.push_back(getInputPatch(input, loc));
            }
          }
        }

        Operation *tiledOp = op->clone();
        for (auto [index, operand] : llvm::enumerate(tiledOperands))
          tiledOp->setOperand(index, operand);
        auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
        auto tiledResultType = RankedTensorType::get(
            {1, resultType.getDimSize(1), tile.patchH, tile.patchW},
            resultType.getElementType());
        tiledOp->getResult(0).setType(tiledResultType);
        attachTileAttrs(tiledOp, tile);
        if (!tiledOp->hasAttr("gsnn.original_block_name")) {
          if (auto blockName = tiledOp->getAttrOfType<StringAttr>("gsnn.block_name"))
            tiledOp->setAttr("gsnn.original_block_name", blockName);
        }
        auto originalBlockName =
            tiledOp->getAttrOfType<StringAttr>("gsnn.original_block_name");
        std::string tiledBlockName =
            originalBlockName ? originalBlockName.getValue().str() : "block";
        tiledBlockName += "/spatial_tile_";
        if (tile.index < 10)
          tiledBlockName += "0";
        tiledBlockName += std::to_string(tile.index);
        tiledOp->setAttr("gsnn.block_name", builder.getStringAttr(tiledBlockName));
        tiledOp->setAttr("gsnn.logical_id",
                         builder.getI64IntegerAttr(logicalIds[op]));
        builder.insert(tiledOp);
        tileValues[op].push_back(tiledOp->getResult(0));
      }
    }

    for (auto [index, op] : llvm::enumerate(spatialOps)) {
      auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
      if (tiles.size() == 1) {
        const SpatialTile &tile = tiles.front();
        bool isWholeTensor =
            tile.coreY == 0 && tile.coreX == 0 &&
            tile.coreH == resultType.getDimSize(2) &&
            tile.coreW == resultType.getDimSize(3) &&
            tile.coreOffsetY == 0 && tile.coreOffsetX == 0;
        if (isWholeTensor) {
          op->getResult(0).replaceAllUsesWith(tileValues[op].front());
          continue;
        }
      }
      if (!needsAssembly[index])
        continue;
      auto empty = tensor::EmptyOp::create(
          builder, op->getLoc(), resultType.getShape(), resultType.getElementType());
      Value assembled = empty.getResult();
      for (const SpatialTile &tile : tiles) {
        assembled = insertCore(builder, op->getLoc(),
                               tileValues[op][tile.index], assembled, tile,
                               resultType.getDimSize(1));
      }
      op->getResult(0).replaceAllUsesWith(assembled);
    }

    // Original ops are ordered definition-before-use. Erase consumers first so
    // remaining operations never retain operands owned by an erased producer.
    for (auto it = spatialOps.rbegin(); it != spatialOps.rend(); ++it)
      (*it)->erase();
  }
};
} // namespace

std::unique_ptr<Pass> createGSNNTileSpatialPass() {
  return std::make_unique<GSNNTileSpatialPass>();
}

} // namespace mlir::gsnn
