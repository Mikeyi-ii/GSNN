#include "GSNN/Dialect/GSNN/IR/GSNNDialect.h"
#include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.h"
#include "GSNN/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::gsnn::registerGSNNPasses();
  mlir::DialectRegistry registry;
  registry.insert<mlir::gsnn::GSNNDialect>();
  registry.insert<mlir::gsnnisa::GSNNISADialect>();
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::tensor::TensorDialect>();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "GSNN optimizer driver\n", registry));
}