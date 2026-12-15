# Epsfix Payload Convergence Note (public extract)

> Public redaction note: proprietary runtime-section provenance and local machine paths are omitted from this copy. The numerical records are retained for audit. See `../experiments/parameter_comparison.json` for the paper's full-symbol recomputation from the archived GNX pair.

## Candidate artifacts

- Board-target handoff candidate: `yolo_heads_epsfix_boardtarget.demo.py.gnx` (not redistributed)
- Source payload build: `yolo_heads_direct_mlir_epsfix.demo.py.gnx` (not redistributed)
- Rebuild-verified payload build: `yolo_heads_direct_mlir_epsfix_rebuild.demo.py.gnx` (not redistributed)

## What changed

- The Caffe BN folding epsilon default was changed from `0.0` to `1e-5`.
- Compiler files updated: `compiler/frontend_manifest.py` and `compiler/frontend_caffe_weights.py`.
- The build script was updated to stream large assembly concatenation rather than loading giant text bundles into memory.

## Rebuild status

- `yolo_heads_direct_mlir_epsfix.demo.py.gnx` was assembled successfully.
- `yolo_heads_direct_mlir_epsfix_rebuild.demo.py.gnx` was rebuilt end to end through the patched script.
- The two payload GNX files are byte-identical (SHA-256 `d13c5a5949f2666b4bcc062b1da1238441242e061fba3e96a58b149c2bab7a5f`).

## Head payload convergence

Compared with the archived reference deployment payload:

- `layer18-conv` weight: `62,184 / 65,536 = 0.94885254` to `65,535 / 65,536 = 0.99998474`
- `layer18-conv` bias (reduced logical view): `1,920 / 2,048 = 0.93750000` to `2,048 / 2,048 = 1.00000000`
- `layer21-conv` weight: `3,093,630 / 3,145,728 = 0.98343849` to `3,145,691 / 3,145,728 = 0.99998824`
- `layer21-conv` bias: `3,976 / 4,096 = 0.97070312` to `4,096 / 4,096 = 1.00000000`

## Aggregate payload convergence

Over 26 convolution weight/bias parameter blocks:

- Earlier reduced logical view:
  - before: `30,242,788 / 30,374,720 = 0.99565652`, exact blocks `8 / 26`
  - after: `30,374,447 / 30,374,720 = 0.99999101`, exact blocks `17 / 26`
- Reproducible full packed memory-symbol view used in the revised paper:
  - before: `30,897,316 / 31,029,248 = 0.99574814`, exact blocks `8 / 26`
  - after: `31,028,975 / 31,029,248 = 0.99999120`, exact blocks `17 / 26`
  - residual after correction: `273` halfwords in 9 weight blocks; all 13 bias blocks exact

## Current conclusion

- The epsilon correction reduces the payload mismatch to a near-exact match.
- This offline comparison does not establish board-side load time or box placement; those require separate board runs. The archived board record is reported separately in the paper and its raw serial log was not retained.
