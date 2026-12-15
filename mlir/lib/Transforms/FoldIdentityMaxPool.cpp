#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNFOLDIDENTITYMAXPOOL
#include "GSNN/Transforms/Passes.h.inc"

namespace {

static bool hasI64Attr(Operation *op, StringRef name, int64_t expected) {
  auto attr = op->getAttrOfType<IntegerAttr>(name);
  return attr && attr.getInt() == expected;
}

static LogicalResult foldIdentityMaxPool(MaxPool2DOp pool) {
  Operation *op = pool.getOperation();
  if (!hasI64Attr(op, "kernel_h", 1) || !hasI64Attr(op, "kernel_w", 1) ||
      !hasI64Attr(op, "stride_h", 1) || !hasI64Attr(op, "stride_w", 1) ||
      !hasI64Attr(op, "pad_h", 0) || !hasI64Attr(op, "pad_w", 0))
    return success();

  if (pool.getInput().getType() != pool.getResult().getType()) {
    op->emitError(
        "identity maxpool requires identical input and output tensor types");
    return failure();
  }

  pool.getResult().replaceAllUsesWith(pool.getInput());
  pool.erase();
  return success();
}

struct GSNNFoldIdentityMaxPoolPass
    : public impl::GSNNFoldIdentityMaxPoolBase<GSNNFoldIdentityMaxPoolPass> {
  using Base::Base;

  void runOnOperation() override {
    llvm::SmallVector<MaxPool2DOp> pools;
    getOperation().walk([&](MaxPool2DOp pool) { pools.push_back(pool); });
    for (MaxPool2DOp pool : pools) {
      if (failed(foldIdentityMaxPool(pool))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNFoldIdentityMaxPoolPass() {
  return std::make_unique<GSNNFoldIdentityMaxPoolPass>();
}

} // namespace mlir::gsnn