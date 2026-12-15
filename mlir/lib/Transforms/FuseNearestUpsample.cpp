#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNFUSENEARESTUPSAMPLE
#include "GSNN/Transforms/Passes.h.inc"

namespace {

static bool hasI64Attr(Operation *op, StringRef name, int64_t expected) {
  auto attr = op->getAttrOfType<IntegerAttr>(name);
  return attr && attr.getInt() == expected;
}

static LogicalResult fuseResize(ResizeNearest2xOp resize) {
  Operation *resizeOp = resize.getOperation();
  auto conv = resize.getInput().getDefiningOp<Conv2DOp>();
  if (!conv) {
    resizeOp->emitError(
        "2x nearest resize must be consumed from a gsnn.conv2d for fusion");
    return failure();
  }

  if (!conv.getResult().hasOneUse()) {
    resizeOp->emitError(
        "fused upsample conv result must have exactly one use: the resize");
    return failure();
  }
  if (!conv->hasAttr("relu") || !hasI64Attr(conv, "kernel_h", 1) ||
      !hasI64Attr(conv, "kernel_w", 1) || !hasI64Attr(conv, "stride_h", 1) ||
      !hasI64Attr(conv, "stride_w", 1) || !hasI64Attr(conv, "pad_h", 0) ||
      !hasI64Attr(conv, "pad_w", 0)) {
    resizeOp->emitError(
        "fused upsample currently requires 1x1 Conv+ReLU with stride=1 and pad=0");
    return failure();
  }
  if (auto groups = conv->getAttrOfType<IntegerAttr>("groups");
      groups && groups.getInt() != 1) {
    resizeOp->emitError("fused upsample currently requires groups = 1");
    return failure();
  }

  auto inputType = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto convType = dyn_cast<RankedTensorType>(conv.getResult().getType());
  auto resizeType = dyn_cast<RankedTensorType>(resize.getResult().getType());
  if (!inputType || !convType || !resizeType || inputType.getRank() != 4 ||
      convType.getRank() != 4 || resizeType.getRank() != 4 ||
      !inputType.hasStaticShape() || !convType.hasStaticShape() ||
      !resizeType.hasStaticShape()) {
    resizeOp->emitError("fused upsample requires static rank-4 NCHW tensors");
    return failure();
  }
  if (inputType.getDimSize(0) != 1 || convType.getDimSize(0) != 1 ||
      resizeType.getDimSize(0) != 1 ||
      convType.getDimSize(1) != resizeType.getDimSize(1)) {
    resizeOp->emitError(
        "fused upsample requires batch-1 and unchanged Conv-to-Resize channel "
        "count");
    return failure();
  }
  if (resizeType.getDimSize(2) != 2 * convType.getDimSize(2) ||
      resizeType.getDimSize(3) != 2 * convType.getDimSize(3)) {
    resizeOp->emitError("resize_nearest_2x must exactly double H and W");
    return failure();
  }

  conv.getResult().setType(resizeType);
  conv->setAttr("gsnn.fused_upsample", UnitAttr::get(conv.getContext()));
  resize.getResult().replaceAllUsesWith(conv.getResult());
  resizeOp->erase();
  return success();
}

struct GSNNFuseNearestUpsamplePass
    : public impl::GSNNFuseNearestUpsampleBase<GSNNFuseNearestUpsamplePass> {
  using Base::Base;

  void runOnOperation() override {
    llvm::SmallVector<ResizeNearest2xOp> resizes;
    getOperation().walk(
        [&](ResizeNearest2xOp resize) { resizes.push_back(resize); });
    for (ResizeNearest2xOp resize : resizes) {
      if (failed(fuseResize(resize))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNFuseNearestUpsamplePass() {
  return std::make_unique<GSNNFuseNearestUpsamplePass>();
}

} // namespace mlir::gsnn
