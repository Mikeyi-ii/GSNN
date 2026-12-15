
include "mlir/Pass/PassBase.td"

def GSNNPlanSpatialTiles : Pass<"gsnn-plan-spatial-tiles", "func::FuncOp"> {
  let summary = "Compute the fixed-size spatial tile plan for GSNN tensor ops";
  let constructor = "mlir::gsnn::createGSNNPlanSpatialTilesPass()";
  let dependentDialects = ["::mlir::gsnn::GSNNDialect"];
  let options = [
    Option<"tileSize", "tile-size", "int64_t", "16", "Fixed spatial tile size">,
    Option<"halo", "halo", "int64_t", "1", "Tile halo on each spatial edge">
  ];
}

def GSNNFoldIdentityMaxPool : Pass<"gsnn-fold-identity-maxpool", "func::FuncOp"> {
  let summary = "Erase 1x1 stride-1 pad-0 maxpool aliases";
  let constructor = "mlir::gsnn::createGSNNFoldIdentityMaxPoolPass()";
  let dependentDialects = ["::mlir::gsnn::GSNNDialect"];
}

def GSNNFuseNearestUpsample : Pass<"gsnn-fuse-nearest-upsample", "func::FuncOp"> {
  let summary = "Fold ResizeNearest2x into its exclusive Conv producer";
  let constructor = "mlir::gsnn::createGSNNFuseNearestUpsamplePass()";
  let dependentDialects = ["::mlir::gsnn::GSNNDialect"];
}

def GSNNPlanLegacyTarget : Pass<"gsnn-plan-legacy-target", "func::FuncOp"> {
  let summary = "Select target templates and engine plans for the legacy GSNN profile";
  let constructor = "mlir::gsnn::createGSNNPlanLegacyTargetPass()";
  let dependentDialects = ["::mlir::gsnn::GSNNDialect"];
}

def GSNNTileSpatial : Pass<"gsnn-tile-spatial", "func::FuncOp"> {
  let summary = "Materialize spatial tiles and preserve logical tensor semantics";
  let constructor = "mlir::gsnn::createGSNNTileSpatialPass()";
  let dependentDialects = [
    "::mlir::gsnn::GSNNDialect",
    "::mlir::tensor::TensorDialect"
  ];
  let options = [
    Option<"tileSize", "tile-size", "int64_t", "16", "Fixed spatial tile size">,
    Option<"halo", "halo", "int64_t", "1", "Tile halo on each spatial edge; -1 infers accumulated graph halo">
  ];
}

def GSNNAssignLayout : Pass<"gsnn-assign-layout", "func::FuncOp"> {
  let summary = "Assign deterministic non-overlapping tile tensor addresses";
  let constructor = "mlir::gsnn::createGSNNAssignLayoutPass()";
  let dependentDialects = ["::mlir::gsnn::GSNNDialect"];
  let options = [
    Option<"arenaBase", "arena-base", "int64_t", "8388608", "Intermediate/output arena base">,
    Option<"inputAddress", "input-address", "int64_t", "10485760", "Network input base address">,
    Option<"weightLimit", "weight-limit", "int64_t", "8388608", "End of the protected weight region">,
    Option<"inputSlotBytes", "input-slot-bytes", "int64_t", "0", "Optional fixed input storage span in bytes">,
    Option<"layoutProfile", "layout-profile", "std::string", "", "Optional tensor-name to fixed-address layout profile">,
    Option<"alignment", "alignment", "int64_t", "32", "Tensor slot alignment in bytes">,
    Option<"elementBytes", "element-bytes", "int64_t", "2", "Storage bytes per tensor element">
  ];
}
def GSNNLowerToISA : Pass<"gsnn-lower-isa", "func::FuncOp"> {
  let summary = "Lower tiled GSNN operations to the gsnnisa dialect";
  let constructor = "mlir::gsnn::createGSNNLowerToISAPass()";
  let dependentDialects = [
    "::mlir::gsnn::GSNNDialect",
    "::mlir::gsnnisa::GSNNISADialect"
  ];
}
def GSNNEmitAssembly : Pass<"gsnn-emit-assembly", "ModuleOp"> {
  let summary = "Emit GSNN assembly from the lowered ISA dialect";
  let constructor = "mlir::gsnn::createGSNNEmitAssemblyPass()";
  let dependentDialects = ["::mlir::gsnnisa::GSNNISADialect"];
  let options = [
    Option<"output", "output", "std::string", "", "Assembly output path">,
    Option<"resourceDir", "resource-dir", "std::string", "", "Legacy engine resource directory">,
    Option<"expectGoldenDir", "expect-golden-dir", "std::string", "", "Directory of independent <output>.expected.bin oracle files">,
    Option<"teacherRuntimeStyle", "teacher-runtime-style", "bool", "false", "Emit the teacher-compatible runtime wrapper and terminal sequences for byte-level reverse engineering">
  ];
}
