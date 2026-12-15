add_mlir_tool(gsnn-opt gsnn-opt.cpp)
target_link_libraries(gsnn-opt PRIVATE GSNNDialect GSNNISADialect GSNNTransforms MLIRFuncDialect MLIRIR MLIROptLib MLIRTensorDialect)