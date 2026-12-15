set(LLVM_TARGET_DEFINITIONS GSNNDialect.td)
mlir_tablegen(GSNNDialect.h.inc -gen-dialect-decls -dialect=gsnn)
mlir_tablegen(GSNNDialect.cpp.inc -gen-dialect-defs -dialect=gsnn)

set(LLVM_TARGET_DEFINITIONS GSNNOps.td)
mlir_tablegen(GSNNOps.h.inc -gen-op-decls)
mlir_tablegen(GSNNOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(GSNNOpsIncGen)
