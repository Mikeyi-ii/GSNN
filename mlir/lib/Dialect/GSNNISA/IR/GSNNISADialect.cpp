#include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.h"
#include "GSNN/Dialect/GSNNISA/IR/GSNNISAOps.h"

#include "mlir/IR/DialectImplementation.h"

#include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.cpp.inc"

void mlir::gsnnisa::GSNNISADialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "GSNN/Dialect/GSNNISA/IR/GSNNISAOps.cpp.inc"
      >();
}