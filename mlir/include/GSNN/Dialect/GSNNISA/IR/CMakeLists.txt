set(LLVM_TARGET_DEFINITIONS GSNNISADialect.td)
mlir_tablegen(GSNNISADialect.h.inc -gen-dialect-decls -dialect=gsnnisa)
mlir_tablegen(GSNNISADialect.cpp.inc -gen-dialect-defs -dialect=gsnnisa)

set(LLVM_TARGET_DEFINITIONS GSNNISAOps.td)
mlir_tablegen(GSNNISAOps.h.inc -gen-op-decls)
mlir_tablegen(GSNNISAOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(GSNNISAOpsIncGen)