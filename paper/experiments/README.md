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
  --params-dir <materialized-param-dir> `
  --gnx <demo.gnx> `
  --rebuild-gnx <rebuilt-demo.gnx> `
  --out experiments/artifact_summary.json
```

Expected result for the archived epsfix build: 22 lowered blocks, 26 materialized FP32 parameter files, 2 output heads, 64,570,152-byte GNX, 12 sections.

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
