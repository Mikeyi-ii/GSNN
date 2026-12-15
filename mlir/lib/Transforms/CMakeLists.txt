add_mlir_library(GSNNTransforms
  AssignLayout.cpp
  EmitAssembly.cpp
  FoldIdentityMaxPool.cpp
  FuseNearestUpsample.cpp
  LowerToISA.cpp
  PlanLegacyTarget.cpp
  PlanSpatialTiles.cpp
  TemplateRegistry.cpp
  TileSpatial.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/GSNN/Transforms

  DEPENDS
  GSNNPassIncGen

  LINK_LIBS PUBLIC
  GSNNDialect
  GSNNISADialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTensorDialect
)
