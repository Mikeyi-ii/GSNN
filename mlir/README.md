> Project-wide status, document policy, and current feature context: [`docs/README.md`](../docs/README.md).

# GSNN MLIR

This directory is the real C++/MLIR compiler core. The Python pipeline remains a
reference implementation and verification oracle; it is not the final compiler
IR or pass engine.

## Linux build

```bash
cmake -G Ninja -S mlir -B mlir/build \
  -DMLIR_DIR=/usr/lib/llvm-22/lib/cmake/mlir \
  -DLLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm
ninja -C mlir/build gsnn-opt
```

## First check

```bash
mlir/build/bin/gsnn-opt mlir/test/fire2-conv.mlir
```

The first milestone is not code generation yet. It is proving that the custom
`gsnn` dialect is registered, parsed, verified and printed by MLIR tooling
rather than by a regex parser.
