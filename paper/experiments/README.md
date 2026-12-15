# Paper experiments and reproducibility notes

These scripts reproduce the quantitative claims in the 8-page course paper. They do not redistribute proprietary model weights or the archived GNX files.

## 1. Parameter comparison (headline BN-folding result)

```powershell
python experiments/recompute_parameter_comparison.py `
  --before <pre-epsilon-candidate.gnx> `
  --after <epsilon-1e-5-candidate.gnx> `
  --reference <archived-reference.gnx> `
  --out experiments/parameter_comparison.json
```

Expected result (with the archived 2026-04-20 pair):

```text
PARAMETER_COMPARE blocks=26 total=31029248 before=0.99574814 (8/26) after=0.99999120 (17/26) residual=273
```

The comparison covers the complete packed memory-symbol spans for 26 convolution weight/bias blocks. The archived hand-off note used a reduced logical-parameter view of 30,374,720 elements; that view is not directly reconstructible from the archived GNX files without the original slice definition, so the paper reports the reproducible full-symbol view.

## 2. Artifact summary

```powershell
python experiments/summarize_artifacts.py `
  --lowered-json <lowered.demo.json> `
  --asm <demo.s> `
  --params-dir <materialized-param-dir> `
  --gnx <demo.gnx> `
  --rebuild-gnx <rebuilt-demo.gnx> `
  --out experiments/artifact_summary.json
```

Expected result for the archived epsfix build: 22 lowered blocks, 26 materialized FP32 parameter files, 2 output heads, 45,635-byte lowered JSON, 110,298-byte GSNN ASM, 64,570,152-byte GNX, 12 sections.

## 3. BN variance descriptive statistics

```powershell
python experiments/recompute_bn_variance_stats.py `
  --before <pre-epsilon-candidate.gnx> `
  --after <epsilon-1e-5-candidate.gnx> `
  --reference <archived-reference.gnx> `
  --caffemodel <yolov3-tiny-car-v1.caffemodel> `
  --out experiments/bn_variance_correlation.json
```

Expected result: 11 BN-folded layers; Pearson r = -0.6735 between log10 minimum BN variance and pre-fix weight mismatch fraction; r = -0.0767 after the fix. The correlation is descriptive only.

## Boundary

The public repository contains source, tests, figures, paper sources, and these checkers. It does not contain the proprietary Caffe weights, the archived reference GNX, or the raw board serial log. Therefore the board relation values (0.999989 / 0.999864) and the 22/32 box counts remain archive-only observations rather than public-recomputed measurements.

## 4. Fixed 20-box display diagnostic

`fixed_box_grid.json` records the archived 20-box configuration used by the display-path diagnostic in Section 5.4: 5 columns x 4 rows of normalized boxes, width 0.12, height 0.10, plus the 20 individual box records and the source-file SHA-256. The values are traceable to the archived `fixed_boxes_20.txt` file (SHA-256 `cbe9792f3ff278f65b5052c19cdd28f40854a344da9c67c016b936c8cb510fa8`).

## 5. Structural evidence limits

The paper reports no precision, recall, mAP, or box accuracy because the two demo frames have no preserved ground-truth annotations. The board relation values and the 600 ms demo time are archive-only and lack a retained raw serial log or NPU/CPU/display breakdown. No cross-compiler or cross-model baseline is available. These limits cannot be repaired by rewriting numbers; they require new ground-truth annotations, raw board logs, or controlled measurements.