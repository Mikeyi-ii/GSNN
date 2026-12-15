#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "GSNN/Transforms/TemplateRegistry.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNPLANLEGACYTARGET
#include "GSNN/Transforms/Passes.h.inc"

namespace {

static int64_t getI64Attr(Operation *op, StringRef name) {
  return cast<IntegerAttr>(op->getAttr(name)).getInt();
}

static bool hasUnitAttr(Operation *op, StringRef name) {
  return op->hasAttr(name);
}

static bool hasStaticNCHW(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 4 || type.getDimSize(0) != 1)
    return false;
  for (int64_t dim = 0; dim < 4; ++dim)
    if (ShapedType::isDynamic(type.getDimSize(dim)))
      return false;
  return true;
}

static bool isLegacyFusedPoolCandidate(Conv2DOp conv, MaxPool2DOp pool) {
  Operation *convOp = conv.getOperation();
  Operation *poolOp = pool.getOperation();
  if (getI64Attr(convOp, "kernel_h") != 3 ||
      getI64Attr(convOp, "kernel_w") != 3 ||
      getI64Attr(convOp, "stride_h") != 1 ||
      getI64Attr(convOp, "stride_w") != 1 ||
      getI64Attr(convOp, "pad_h") != 1 ||
      getI64Attr(convOp, "pad_w") != 1 ||
      (convOp->hasAttr("groups") && getI64Attr(convOp, "groups") != 1) ||
      !hasUnitAttr(convOp, "relu") ||
      convOp->hasAttr("gsnn.fused_upsample"))
    return false;
  if (getI64Attr(poolOp, "kernel_h") != 2 ||
      getI64Attr(poolOp, "kernel_w") != 2 ||
      getI64Attr(poolOp, "stride_h") != 2 ||
      getI64Attr(poolOp, "stride_w") != 2 ||
      getI64Attr(poolOp, "pad_h") != 0 ||
      getI64Attr(poolOp, "pad_w") != 0)
    return false;
  if (!conv.getResult().hasOneUse() ||
      conv.getResult().use_begin()->getOwner() != poolOp ||
      pool.getInput() != conv.getResult())
    return false;
  if (!hasStaticNCHW(conv.getInput()) || !hasStaticNCHW(conv.getResult()) ||
      !hasStaticNCHW(pool.getResult()))
    return false;

  auto inputType = cast<RankedTensorType>(conv.getInput().getType());
  auto convType = cast<RankedTensorType>(conv.getResult().getType());
  auto poolType = cast<RankedTensorType>(pool.getResult().getType());
  int64_t inputH = inputType.getDimSize(2);
  int64_t inputW = inputType.getDimSize(3);
  return inputH % 2 == 0 && inputW % 2 == 0 &&
         convType.getDimSize(2) == inputH &&
         convType.getDimSize(3) == inputW &&
         poolType.getDimSize(1) == convType.getDimSize(1) &&
         poolType.getDimSize(2) == inputH / 2 &&
         poolType.getDimSize(3) == inputW / 2;
}

struct GSNNPlanLegacyTargetPass
    : public impl::GSNNPlanLegacyTargetBase<GSNNPlanLegacyTargetPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    OpBuilder builder(func.getContext());
    bool sawSpatialOp = false;

    WalkResult result = func.walk([&](Operation *op) {
      if (isa<ResizeNearest2xOp>(op)) {
        op->emitError(
            "gsnn.resize_nearest_2x requires --gsnn-fuse-nearest-upsample "
            "before legacy target planning");
        return WalkResult::interrupt();
      }

      if (isa<Conv2DOp>(op)) {
        sawSpatialOp = true;
        int64_t kernelH = getI64Attr(op, "kernel_h");
        int64_t kernelW = getI64Attr(op, "kernel_w");
        int64_t strideH = getI64Attr(op, "stride_h");
        int64_t strideW = getI64Attr(op, "stride_w");
        int64_t groups = op->hasAttr("groups")
                             ? getI64Attr(op, "groups")
                             : int64_t{1};
        bool relu = hasUnitAttr(op, "relu");
        bool fusedUpsample = hasUnitAttr(op, "gsnn.fused_upsample");
        MaxPool2DOp fusedPool;
        if (!fusedUpsample && op->getNumResults() == 1 &&
            op->getResult(0).hasOneUse()) {
          Operation *user = op->getResult(0).use_begin()->getOwner();
          if (auto pool = dyn_cast<MaxPool2DOp>(user))
            if (isLegacyFusedPoolCandidate(cast<Conv2DOp>(op), pool))
              fusedPool = pool;
        }
        if (groups != 1) {
          op->emitError("legacy GSNN target currently requires groups = 1");
          return WalkResult::interrupt();
        }
        const bool stride2 = strideH == 2 && strideW == 2;
        if ((strideH != 1 || strideW != 1) &&
            !(stride2 && kernelH == 3 && kernelW == 3 && relu &&
              getI64Attr(op, "pad_h") == 1 &&
              getI64Attr(op, "pad_w") == 1 && !fusedPool &&
              !fusedUpsample)) {
          op->emitError(
              "legacy GSNN target supports stride 1x1, or 3x3 ReLU stride "
              "2x2 with pad 1x1");
          return WalkResult::interrupt();
        }

        StringRef templateName;
        if (kernelH == 1 && kernelW == 1 && relu)
          templateName = fusedUpsample ? "conv1x1_bn_relu_upsample"
                                       : "conv1x1_bn_relu";
        else if (kernelH == 1 && kernelW == 1 && !relu)
          templateName = "conv1x1_bias";
        else if (kernelH == 3 && kernelW == 3 && relu)
          templateName = stride2
                             ? "conv3x3_bn_relu_s2"
                             : (fusedPool ? "conv3x3_bn_relu_pool2x2"
                                          : "conv3x3_bn_relu");
        else if (kernelH == 3 && kernelW == 3 && !relu && !fusedPool)
          templateName = "conv3x3_bias";
        else {
          op->emitError("legacy GSNN target has no matching conv template");
          return WalkResult::interrupt();
        }
        auto inputType = cast<RankedTensorType>(
            cast<Conv2DOp>(op).getInput().getType());
        auto outputType = cast<RankedTensorType>(op->getResult(0).getType());
        const TemplateDescriptor *descriptor = selectConvTemplateDescriptor(
            templateName, inputType.getDimSize(1), outputType.getDimSize(1),
            inputType.getDimSize(2), inputType.getDimSize(3));
        if (!descriptor) {
          op->emitError(
              "no template descriptor registered for matched conv template")
              << " '" << templateName << "'";
          return WalkResult::interrupt();
        }
        op->setAttr("gsnn.template_name", builder.getStringAttr(templateName));
        op->setAttr("gsnn.template_descriptor",
                    builder.getStringAttr(descriptor->id));
        if (fusedPool) {
          op->setAttr("gsnn.fused_pool", UnitAttr::get(op->getContext()));
          fusedPool.getOperation()->setAttr("gsnn.fused_into_producer",
                             UnitAttr::get(op->getContext()));
        }
        op->setAttr("gsnn.target_name", builder.getStringAttr("gsnn-legacy-fp16"));
        op->setAttr("gsnn.engine_plan",
                    builder.getArrayAttr({builder.getStringAttr("input"),
                                          builder.getStringAttr("filter"),
                                          builder.getStringAttr("post"),
                                          builder.getStringAttr("output")}));
        return WalkResult::advance();
      }

      if (isa<MaxPool2DOp>(op)) {
        sawSpatialOp = true;
        if (getI64Attr(op, "kernel_h") != 2 ||
            getI64Attr(op, "kernel_w") != 2 ||
            getI64Attr(op, "stride_h") != 2 ||
            getI64Attr(op, "stride_w") != 2 ||
            getI64Attr(op, "pad_h") != 0 ||
            getI64Attr(op, "pad_w") != 0) {
          op->emitError("legacy GSNN maxpool currently requires 2x2 stride 2 pad 0");
          return WalkResult::interrupt();
        }
        const TemplateDescriptor *descriptor = poolTemplateDescriptor();
        op->setAttr("gsnn.template_name",
                    builder.getStringAttr("maxpool2x2"));
        op->setAttr("gsnn.template_descriptor",
                    builder.getStringAttr(descriptor->id));
        op->setAttr("gsnn.target_name", builder.getStringAttr("gsnn-legacy-fp16"));
        op->setAttr("gsnn.engine_plan",
                    builder.getArrayAttr({builder.getStringAttr("input"),
                                          builder.getStringAttr("filter"),
                                          builder.getStringAttr("post"),
                                          builder.getStringAttr("output")}));
        return WalkResult::advance();
      }

      if (isa<ConcatOp>(op)) {
        sawSpatialOp = true;
        if (!op->hasAttr("axis") || getI64Attr(op, "axis") != 1) {
          op->emitError("legacy GSNN concat currently requires axis = 1");
          return WalkResult::interrupt();
        }
        const TemplateDescriptor *descriptor = copyTemplateDescriptor();
        op->setAttr("gsnn.template_name",
                    builder.getStringAttr("concat_channels"));
        op->setAttr("gsnn.template_descriptor",
                    builder.getStringAttr(descriptor->id));
        op->setAttr("gsnn.target_name", builder.getStringAttr("gsnn-legacy-fp16"));
        op->setAttr("gsnn.engine_plan",
                    builder.getArrayAttr({builder.getStringAttr("input"),
                                          builder.getStringAttr("filter"),
                                          builder.getStringAttr("post"),
                                          builder.getStringAttr("output")}));
        return WalkResult::advance();
      }
      return WalkResult::advance();
    });

    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (!sawSpatialOp) {
      func.emitError("gsnn-plan-legacy-target found no conv2d, maxpool2d, or concat ops");
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNPlanLegacyTargetPass() {
  return std::make_unique<GSNNPlanLegacyTargetPass>();
}

} // namespace mlir::gsnn
