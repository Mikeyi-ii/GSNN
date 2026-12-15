#include "GSNN/Dialect/GSNN/IR/GSNNDialect.h"
#include "GSNN/Dialect/GSNN/IR/GSNNOps.h"

#include "mlir/IR/DialectImplementation.h"

#include "GSNN/Dialect/GSNN/IR/GSNNDialect.cpp.inc"


void mlir::gsnn::GSNNDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "GSNN/Dialect/GSNN/IR/GSNNOps.cpp.inc"
      >();
}
