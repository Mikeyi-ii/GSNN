# GSNN: A Template-Aware MLIR-Fronted Compiler for Board Deployment of YOLOv3-tiny on a Custom NPU

This repository accompanies the course paper:

> **GSNN: A Template-Aware MLIR-Fronted Compiler for Board Deployment of YOLOv3-tiny on a Custom NPU**
> Wenhao Chen, Beijing University of Posts and Telecommunications

The compiled 8-page CVPR 2026-format paper is at [`paper/main.pdf`](paper/main.pdf). The LaTeX source, figures, fonts, audits, and evidence notes are under [`paper/`](paper/).

## What the project does

The compiler takes an ONNX-dialect MLIR network description, a Caffe caffemodel, and a deployment manifest, and builds a unified block IR. It then performs graph fusion and batch-normalization (BN) folding, tensor-layout and dual output-head planning, GSNN operator-template mapping, input/filter/post/output resource binding, and assembly/deployment artifact generation. The target model is a fixed YOLOv3-tiny car detector with two FP16 output heads:

- head 0: `1 x 18 x 8 x 8` (1,152 elements, 2,304 bytes)
- head 1: `1 x 18 x 16 x 16` (4,608 elements, 9,216 bytes)

The evaluated compiler path is the fixed-model MLIR-fronted Python pipeline. The repository also contains an experimental C++ `gsnn` MLIR dialect skeleton under `mlir/`; it is not part of the board-deployment results reported in the paper.

## Key results

| Result | Value |
|---|---|
| Lowered graph | 22 blocks: 13 conv, 7 pool, 1 upsample, 1 concat; 2 output heads |
| BN-folding match before epsilon fix | `30,897,316 / 31,029,248 = 0.99574814` (8/26 exact blocks) |
| BN-folding match after `epsilon = 1e-5` | `31,028,975 / 31,029,248 = 0.99999120` (17/26 exact blocks) |
| Residual after epsilon fix | 273 halfwords in 9 weight blocks; all 13 bias blocks exact |
| Deployment artifact | 64,570,152 bytes, 12 sections; independent rebuild is byte-identical |
| Output interface | 5,760 FP16 elements, 11,520 bytes across two heads |
| Archived board record | relation `0.999989` / `0.999864`; `22/32` boxes; `600 ms` per frame |

The BN comparison uses the complete packed memory-symbol spans for the 26 convolution weight/bias blocks. The board relation score is cosine similarity, not a bit-exact error count; the 600 ms value is a demo-reported per-frame time without a component breakdown. See `paper/experiments/` for the recomputed parameter, artifact, and BN-variance statistics.

## Reproducing the reported numbers

### Public compiler tests

```bash
python -m pytest tests -q -p no:cacheprovider
```

The curated public subset contains 40 tests covering weight folding, graph fusion, layout, MLIR export, memory-bundle construction, and engine contracts.

### Parameter comparison

The archived GNX files and the Caffe weights are not redistributed. With the three archived GNX files from the author archive, run:

```bash
python paper/experiments/recompute_parameter_comparison.py \
  --before <pre-epsilon-candidate.gnx> \
  --after <epsilon-1e-5-candidate.gnx> \
  --reference <archived-reference.gnx> \
  --out paper/experiments/parameter_comparison.json
```

The checked-in [`paper/experiments/parameter_comparison.json`](paper/experiments/parameter_comparison.json) records the computed result and input hashes. An earlier hand-off note used a reduced logical-parameter view of 30,374,720 elements; the paper uses the reproducible full-symbol view of 31,029,248 halfwords.

### Artifact summary and BN variance statistics

```bash
python paper/experiments/summarize_artifacts.py \
  --lowered-json <lowered.demo.json> \
  --asm <demo.s> \
  --params-dir <materialized-param-dir> \
  --gnx <demo.gnx> \
  --rebuild-gnx <rebuilt-demo.gnx> \
  --out paper/experiments/artifact_summary.json

python paper/experiments/recompute_bn_variance_stats.py \
  --before <pre-epsilon-candidate.gnx> \
  --after <epsilon-1e-5-candidate.gnx> \
  --reference <archived-reference.gnx> \
  --caffemodel <yolov3-tiny-car-v1.caffemodel> \
  --out paper/experiments/bn_variance_correlation.json
```

The board relation values, box counts, and 600 ms demo time are archive-only: the raw board serial log and reference head dump were not preserved separately, and the 600 ms value has no NPU/CPU/display breakdown. The 20-box display diagnostic configuration is recorded in [`paper/experiments/fixed_box_grid.json`](paper/experiments/fixed_box_grid.json).

## Build the paper

```bash
cd paper
tectonic --keep-logs main.tex
```

The paper uses XeTeX/Tectonic with `fontspec` and bundled TeX Gyre Termes/Heros/Cursor fonts; the official templates are copied unmodified, and pdfLaTeX is not supported by this font setup. Use Tectonic or XeLaTeX. The CVPR 2026 files (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) are byte-identical to the official author kit.

## Repository layout

```text
compiler/       Fixed-model compiler: frontend, block IR, fusion, BN folding, layout, lowering, resource binding, assembly emission
mlir/           Experimental C++/MLIR dialect, transforms, gsnn-as sources, tests, scripts, and legacy templates
tests/          Curated public compiler test subset
tools/          Public helper utilities
scripts/        Auxiliary scripts
deployment/     Small deployment metadata and the epsilon-fix report
paper/          8-page CVPR 2026-format paper: main.pdf, LaTeX source, figures, fonts, audits, evidence, and experiments
docs/           Repository/process documentation (including the ARIS-based construction workflow)
```

## Scope and honest boundary

- Evaluation covers one fixed YOLOv3-tiny car detector, one fixed input/demo setup, and one board/runtime configuration.
- No full-dataset mAP, precision, recall, box accuracy, controlled latency, throughput, or energy benchmark is reported. No cross-compiler or cross-model baseline is evaluated.
- The board deployment uses the GSNN runtime/loader interface; the paper focuses on the compiler-generated model payload (weights, tables, output heads, and metadata).
- The paper body intentionally contains no separate ARIS methodology section; ARIS was used as the construction and verification workflow. See `docs/ARIS_WORKFLOW.md`.

## License and notices

Project code is released under the MIT License (`LICENSE`). CVPR 2026 template files and TeX Gyre fonts retain their original terms; see `NOTICE.md` and `paper/NOTICE.md`.

No proprietary model artifacts, network payloads, activation residue, private RTL/VHDL, or credentials are included in this repository.
