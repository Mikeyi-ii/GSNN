include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def GSNNISA_ConvOp : GSNNISA_Op<"conv", [Pure]> {
  let summary = "Instruction-level tile convolution";
  let arguments = (ins
    AnyRankedTensor:$input,
    AnyRankedTensor:$weight,
    AnyRankedTensor:$bias
  );
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$input `,` $weight `,` $bias attr-dict `:` type($input) `,` type($weight) `,` type($bias) `->` type($output)";
}

def GSNNISA_ConcatOp : GSNNISA_Op<"concat", [Pure]> {
  let summary = "Instruction-level tile channel concatenation";
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs);
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$inputs attr-dict `:` type($inputs) `->` type($output)";
}
def GSNNISA_PoolOp : GSNNISA_Op<"pool", [Pure]> {
  let summary = "Instruction-level max-pool tile";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
}

def GSNNISA_PatchCopyOp : GSNNISA_Op<"patch_copy"> {
  let summary = "Materialize a strided partial tensor patch into a compact tile buffer";
  let arguments = (ins AnyRankedTensor:$source);
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($output)";
}
