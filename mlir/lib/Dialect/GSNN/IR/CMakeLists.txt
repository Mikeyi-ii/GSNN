add_mlir_dialect_library(GSNNDialect
  GSNNDialect.cpp
  GSNNOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/GSNN/Dialect/GSNN

  DEPENDS
  GSNNOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
)
