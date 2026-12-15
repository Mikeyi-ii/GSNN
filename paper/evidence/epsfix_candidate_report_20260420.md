# Epsfix Candidate Report 2026-04-20

## Candidate

- Board-target handoff candidate:
  - `E:\biye\build\yolo_heads_epsfix_boardtarget.demo.py.gnx`

- Source payload build:
  - `E:\biye\build\yolo_heads_direct_mlir_epsfix.demo.py.gnx`

- Rebuild-verified payload build:
  - `E:\biye\build\yolo_heads_direct_mlir_epsfix_rebuild.demo.py.gnx`

## What changed

- Caffe BN folding epsilon default was changed from `0.0` to `1e-5`
- Files patched:
  - `E:\biye\compiler\frontend_manifest.py`
  - `E:\biye\compiler\frontend_caffe_weights.py`
- Build script was also updated to stream large assembly concatenation instead of loading giant text bundles into memory:
  - `E:\biye\tools\build_direct_mlir_gsnn.ps1`

## Rebuild status

- `yolo_heads_direct_mlir_epsfix.demo.py.gnx` was assembled successfully
- `yolo_heads_direct_mlir_epsfix_rebuild.demo.py.gnx` was rebuilt end-to-end through the patched script
- The two payload GNX files are byte-identical

## Runtime / payload structure

Compared against:

- `E:\biye\build\yolo_heads_gnxonly_boardpass.demo.py.gnx`

For:

- `E:\biye\build\yolo_heads_epsfix_boardtarget.demo.py.gnx`

Result:

- sections `0..8`: identical to `boardpass`
- sections `10..11`: identical to `boardpass`
- only section `9` differs

This means the new candidate keeps the already-good board runtime shell and only swaps in the new payload.

## Head payload convergence

Target:

- `E:\biye\build\yolo_heads_gnxonly_boardpass.demo.py.gnx`

Previous own-payload line:

- `layer18-conv` weight: `62184 / 65536 = 0.94885254`
- `layer18-conv` bias: `1920 / 2048 = 0.93750000`
- `layer21-conv` weight: `3093630 / 3145728 = 0.98343849`
- `layer21-conv` bias: `3976 / 4096 = 0.97070312`

Epsfix line:

- `layer18-conv` weight: `65535 / 65536 = 0.99998474`
- `layer18-conv` bias: `2048 / 2048 = 1.00000000`
- `layer21-conv` weight: `3145691 / 3145728 = 0.99998824`
- `layer21-conv` bias: `4096 / 4096 = 1.00000000`

## Aggregate payload convergence

Across all 26 conv weight/bias parameter blocks versus `boardpass` exact target:

- previous teacherpack/ownpayload line:
  - `30242788 / 30374720 = 0.99565652`
  - exact parameter blocks: `8 / 26`

- epsfix line:
  - `30374447 / 30374720 = 0.99999101`
  - exact parameter blocks: `17 / 26`

## Current conclusion

- The strongest remaining payload mismatch has been reduced from a visible head-side numeric gap to a near-exact match.
- This makes `E:\biye\build\yolo_heads_epsfix_boardtarget.demo.py.gnx` the current best non-teacher handoff candidate.
- This does **not** prove board-side load time or box placement is fully solved, because no board run was performed here.
- But offline evidence now supports moving forward with this candidate before reopening CPU decode or output-coordinate hypotheses.
