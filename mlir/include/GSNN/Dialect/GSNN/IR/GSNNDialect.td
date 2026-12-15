#ifndef GSNN_DIALECT_TD
#define GSNN_DIALECT_TD

include "mlir/IR/OpBase.td"

def GSNN_Dialect : Dialect {
  let name = "gsnn";
  let cppNamespace = "::mlir::gsnn";
  let summary = "GSNN high-level neural network dialect";
  let description = [{
    The high-level dialect represents tensor operations before GSNN ISA
    lowering. It is deliberately independent of model names and teacher
    layouts.
  }];
}

class GSNN_Op<string mnemonic, list<Trait> traits = []>
    : Op<GSNN_Dialect, mnemonic, traits>;

#endif
