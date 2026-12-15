Project-wide status and documentation policy: E:\biye\docs\README.md

GSNN compiler skeleton

This directory contains a first-pass compiler pipeline:

1. `frontend_onnx.py`
   Reads `yolo_heads.onnx` and records shapes, attributes, and initializers.
2. `frontend_mlir.py`
   Reads ONNX-dialect MLIR emitted by `onnx-mlir` and reconstructs the same
   parsed graph, including `1x1 Conv` patterns lowered into
   `Reshape -> MatMul -> Add -> Reshape`.
3. `graph_fusion.py`
   Fuses `Conv+BN+Relu` and `Pad+MaxPool` into GSNN-facing blocks.
4. `tensor_layout.py`
   Performs a simple sequential internal-memory layout pass.
5. `lower_to_gsnn.py`
   Maps blocks to GSNN template hints.
6. `emit_asm.py`
   Emits a GSNN assembly skeleton with block and layout annotations.
7. `cli.py`
   One-shot entry point for the whole flow.

Example:

python -m compiler.cli \
  --onnx /home/mikey/Documents/aitools/yolo_heads.onnx \
  --json-out build/yolo_heads_gsnn.json \
  --asm-out build/yolo_heads_gsnn.s \
  --artifacts-dir build/artifacts \
  --inc-out-dir build/inc

python -m compiler.cli \
  --mlir /home/mikey/Documents/aitools/yolo_heads_fixed.onnx.mlir \
  --json-out build/yolo_heads_gsnn.json \
  --asm-out build/yolo_heads_gsnn.s \
  --artifacts-dir build/artifacts \
  --inc-out-dir build/inc

Outputs:

- `build/yolo_heads_gsnn.json`
  Lowered IR with fused blocks and template hints.
- `build/yolo_heads_gsnn.s`
  GSNN assembly skeleton with layout and artifact annotations.
- `build/artifacts/*.npy`
  Materialized conv weights and bias tensors. For fused blocks these are the
  post-BN folded values that the backend should feed into GSNN resources.
- `build/inc/*.inc`
  GSNN-ready weight and bias include files using `.hword` fp16 encoding.
- `build/inc/weights_bundle.s`
  Combined GSNN data bundle that can be included by the final assembly stage.

Useful environment switches during mapping bring-up:

- `GSNN_DISABLE_CONV0_POOL_FUSION=1`
  Keeps the first `3x3+ReLU` layer and the following `2x2 maxpool` as two
  separate logical blocks instead of forcing the special fused `conv0` path.
  This is useful when you want the full network to stay on the common
  `conv/maxpool` mapping path.

- `GSNN_REAL_CONV_BLOCKS=all`
- `GSNN_REAL_POOL_BLOCKS=all`
- `GSNN_REAL_UPSAMPLE_BLOCKS=all`
- `GSNN_REAL_CONCAT_BLOCKS=all`
  Select all currently supported blocks of that category for real-runtime emit
  instead of naming them one by one.

Current emit behavior note:

- Selected legacy-real blocks now flow through one mixed runtime path instead
  of separate mutually-exclusive bring-up modes. At the moment this mixed path
  covers the currently supported fused `conv0_s1`, regular conv, maxpool,
  passthrough, upsample, and concat runtime emitters, so those block classes
  can coexist in one emitted assembly build.
