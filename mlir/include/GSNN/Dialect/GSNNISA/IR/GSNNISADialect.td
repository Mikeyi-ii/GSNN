include "mlir/IR/OpBase.td"

def GSNNISA_Dialect : Dialect {
  let name = "gsnnisa";
  let cppNamespace = "::mlir::gsnnisa";
  let summary = "GSNN instruction-level tile operations";
  let description = [{
    The instruction-level dialect represents tiled operations after layout
    assignment. Tensor operands preserve SSA data dependencies while explicit
    address and tile attributes describe the hardware-facing buffers.
  }];
}

class GSNNISA_Op<string mnemonic, list<Trait> traits = []>
    : Op<GSNNISA_Dialect, mnemonic, traits>;