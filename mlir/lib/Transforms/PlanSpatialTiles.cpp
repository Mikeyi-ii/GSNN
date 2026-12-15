#include "GSNN/Transforms/Passes.h"

#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

namespace mlir::gsnn {
#define GEN_PASS_DEF_GSNNPLANSPATIALTILES
#include "GSNN/Transforms/Passes.h.inc"

namespace {

struct GSNNPlanSpatialTilesPass
    : public impl::GSNNPlanSpatialTilesBase<GSNNPlanSpatialTilesPass> {
  using Base::Base;

  void runOnOperation() override {
    if (tileSize <= 2 * halo) {
      getOperation().emitError("tile-size must be greater than 2 * halo");
      signalPassFailure();
      return;
    }

    bool failed = false;
    getOperation().walk([&](Operation *op) {
      if (!isa<Conv2DOp, ConcatOp>(op))
        return;
      auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!resultType || resultType.getRank() != 4) {
        op->emitError("GSNN spatial tiling requires a rank-4 NCHW result");
        failed = true;
        return;
      }
      int64_t height = resultType.getDimSize(2);
      int64_t width = resultType.getDimSize(3);
      if (ShapedType::isDynamic(height) || ShapedType::isDynamic(width)) {
        op->emitError("GSNN spatial tiling requires static H and W");
        failed = true;
        return;
      }

      int64_t core = tileSize - 2 * halo;
      int64_t tilesY = (height + core - 1) / core;
      int64_t tilesX = (width + core - 1) / core;
      auto i64 = IntegerType::get(op->getContext(), 64);
      auto attr = [&](StringRef name, int64_t value) {
        return NamedAttribute(name, IntegerAttr::get(i64, value));
      };
      auto plan = DictionaryAttr::get(op->getContext(), {
          attr("tile_h", tileSize),
          attr("tile_w", tileSize),
          attr("halo", halo),
          attr("core_h", core),
          attr("core_w", core),
          attr("tiles_y", tilesY),
          attr("tiles_x", tilesX),
          attr("tile_count", tilesY * tilesX),
      });
      op->setAttr("gsnn.tile_plan", plan);
    });

    if (failed)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createGSNNPlanSpatialTilesPass() {
  return std::make_unique<GSNNPlanSpatialTilesPass>();
}

} // namespace mlir::gsnn
