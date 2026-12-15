#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.h"
#include "GSNN/Dialect/GSNNISA/IR/GSNNISAOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNLOWERTOISA
#include "GSNN/Transforms/Passes.h.inc"

namespace {

static void copyAttributes(Operation *source, Operation *destination) {
  for (NamedAttribute attr : source->getAttrs())
    destination->setAttr(attr.getName(), attr.getValue());
}

struct GSNNLowerToISAPass
    : public impl::GSNNLowerToISABase<GSNNLowerToISAPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!func.getBody().hasOneBlock()) {
      func.emitError("gsnn-lower-isa requires a single-block function");
      signalPassFailure();
      return;
    }

    SmallVector<Operation *> sourceOps;
    SmallVector<tensor::ExtractSliceOp> patchCopies;
    SmallVector<tensor::InsertSliceOp> assemblyCopies;
    for (Operation &op : func.getBody().front()) {
      if (isa<Conv2DOp, MaxPool2DOp, ConcatOp>(&op))
        sourceOps.push_back(&op);
    }
    func.walk([&](tensor::ExtractSliceOp extract) {
      if (extract->hasAttr("gsnn.patch_copy_required"))
        patchCopies.push_back(extract);
    });
    func.walk([&](tensor::InsertSliceOp insert) {
      if (insert->hasAttr("gsnn.patch_copy_required"))
        assemblyCopies.push_back(insert);
    });
    if (sourceOps.empty() && patchCopies.empty() && assemblyCopies.empty()) {
      func.emitError("gsnn-lower-isa found no executable GSNN operations");
      signalPassFailure();
      return;
    }

    OpBuilder builder(func.getContext());
    for (Operation *source : sourceOps) {
      builder.setInsertionPoint(source);
      Operation *replacement = nullptr;
      if (isa<Conv2DOp>(source)) {
        if (source->getNumOperands() != 3 || source->getNumResults() != 1) {
          source->emitError("gsnn.conv2d must have three operands and one result");
          signalPassFailure();
          return;
        }
        replacement = gsnnisa::ConvOp::create(
            builder, source->getLoc(), source->getResult(0).getType(),
            source->getOperand(0), source->getOperand(1), source->getOperand(2));
      } else if (isa<MaxPool2DOp>(source)) {
        if (source->getNumOperands() != 1 || source->getNumResults() != 1) {
          source->emitError("gsnn.maxpool2d must have one operand and one result");
          signalPassFailure();
          return;
        }
        replacement = gsnnisa::PoolOp::create(
            builder, source->getLoc(), source->getResult(0).getType(),
            source->getOperand(0));
      } else {
        if (source->getNumResults() != 1) {
          source->emitError("gsnn.concat must have one result");
          signalPassFailure();
          return;
        }
        replacement = gsnnisa::ConcatOp::create(
            builder, source->getLoc(), source->getResult(0).getType(),
            source->getOperands());
      }
      copyAttributes(source, replacement);
      source->getResult(0).replaceAllUsesWith(replacement->getResult(0));
      source->erase();
    }

    for (tensor::InsertSliceOp insert : assemblyCopies) {
      builder.setInsertionPoint(insert);
      auto replacement = gsnnisa::PatchCopyOp::create(
          builder, insert.getLoc(), insert.getResult().getType(),
          insert.getSource());
      copyAttributes(insert.getOperation(), replacement.getOperation());
      insert.getResult().replaceAllUsesWith(replacement.getOutput());
      insert.erase();
    }

    for (tensor::ExtractSliceOp extract : patchCopies) {
      builder.setInsertionPoint(extract);
      auto replacement = gsnnisa::PatchCopyOp::create(
          builder, extract.getLoc(), extract.getResult().getType(),
          extract.getSource());
      copyAttributes(extract.getOperation(), replacement.getOperation());
      extract.getResult().replaceAllUsesWith(replacement.getOutput());
      extract.erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNLowerToISAPass() {
  return std::make_unique<GSNNLowerToISAPass>();
}

} // namespace mlir::gsnn
