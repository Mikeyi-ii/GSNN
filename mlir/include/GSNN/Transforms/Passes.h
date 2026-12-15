#ifndef GSNN_TRANSFORMS_PASSES_H
#define GSNN_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir::gsnn {

#define GEN_PASS_DECL
#include "GSNN/Transforms/Passes.h.inc"

std::unique_ptr<Pass> createGSNNFoldIdentityMaxPoolPass();
std::unique_ptr<Pass> createGSNNFuseNearestUpsamplePass();
std::unique_ptr<Pass> createGSNNPlanSpatialTilesPass();
std::unique_ptr<Pass> createGSNNPlanLegacyTargetPass();
std::unique_ptr<Pass> createGSNNTileSpatialPass();
std::unique_ptr<Pass> createGSNNAssignLayoutPass();
std::unique_ptr<Pass> createGSNNLowerToISAPass();
std::unique_ptr<Pass> createGSNNEmitAssemblyPass();

#define GEN_PASS_REGISTRATION
#include "GSNN/Transforms/Passes.h.inc"

} // namespace mlir::gsnn

#endif