#ifndef GSNN_OPS_TD
#define GSNN_OPS_TD

include "GSNN/Dialect/GSNN/IR/GSNNDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def GSNN_Conv2DOp : GSNN_Op<"conv2d", [Pure]> {
  let summary = "NCHW convolution with optional ReLU";
  let arguments = (ins
    AnyRankedTensor:$input,
    AnyRankedTensor:$weight,
    AnyRankedTensor:$bias,
    I64Attr:$kernel_h,
    I64Attr:$kernel_w,
    I64Attr:$stride_h,
    I64Attr:$stride_w,
    I64Attr:$pad_h,
    I64Attr:$pad_w,
    UnitAttr:$relu
  );
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$input `,` $weight `,` $bias attr-dict `:` type($input) `,` type($weight) `,` type($bias) `->` type($output)";
}

def GSNN_ResizeNearest2xOp : GSNN_Op<"resize_nearest_2x", [Pure]> {
  let summary = "NCHW nearest-neighbor spatial upsample by 2";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
}

def GSNN_ConcatOp : GSNN_Op<"concat", [Pure]> {
  let summary = "NCHW channel concatenation";
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs, I64Attr:$axis);
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$inputs attr-dict `:` type($inputs) `->` type($output)";
}

def GSNN_MaxPool2DOp : GSNN_Op<"maxpool2d", [Pure]> {
  let summary = "NCHW max pooling with explicit geometry";
  let arguments = (ins
    AnyRankedTensor:$input,
    I64Attr:$kernel_h,
    I64Attr:$kernel_w,
    I64Attr:$stride_h,
    I64Attr:$stride_w,
    I64Attr:$pad_h,
    I64Attr:$pad_w
  );
  let results = (outs AnyRankedTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
}
#endif
