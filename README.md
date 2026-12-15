# GSNN: A Template-Aware MLIR Compiler for Board-Validated YOLOv3-tiny Deployment on a Custom Neural Processor

This repository contains the code, paper, figures, and evidence for the course paper:

> **GSNN: A Template-Aware MLIR Compiler for Board-Validated YOLOv3-tiny Deployment on a Custom Neural Processor**  
> Wenhao Chen, Beijing University of Posts and Telecommunications

The compiled 8-page CVPR 2026-format paper is at [`paper/main.pdf`](paper/main.pdf). The LaTeX source, figures, fonts, and audit records are under [`paper/`](paper/).

## What the project does

The compiler takes an MLIR network description, a Caffe caffemodel, and a deployment manifest, and builds a unified block IR. It then performs graph fusion and batch-normalization (BN) folding, tensor-layout and dual output-head planning, GSNN operator-template mapping, input/filter/post/output resource binding, and assembly/deployment artifact generation. The target model is a fixed YOLOv3-tiny car detector with two FP16 output heads:

- head 0: `1 x 18 x 8 x 8` (2,304 bytes)
- head 1: `1 x 18 x 16 x 16` (9,216 bytes)

## Key results

| Result | Value |
|---|---|
| BN-folding element match, before epsilon fix | `0.99565652` (8/26 exact parameter blocks) |
| BN-folding element match, after `epsilon = 1e-5` | `0.99999101` (17/26 exact blocks) |
| Board head relation scores | `0.999989` / `0.999864` |
| Board demo log | `detection left: 22 boxes, 600 ms`; `detection right: 32 boxes, 600 ms` |

The board demo image is included at [`paper/figures/fig2_board_demo.png`](paper/figures/fig2_board_demo.png). The relation score is a correlation-like consistency measure, not a bit-exact error count; the 600 ms value is the demo-reported per-frame processing time, not a controlled latency benchmark.

## Repository layout

```text
compiler/       Python compiler modules: frontend parsing, block IR, fusion, BN folding, layout, lowering, resource binding, assembly emission
mlir/           C++/MLIR dialect, transforms, gsnn-as sources, tests, scripts, and legacy templates
tests/          Public compiler test subset
tools/          Curated public reproduction helpers
scripts/        Auxiliary scripts
deployment/     Small deployment metadata and the epsilon-fix report
paper/          8-page CVPR 2026-format paper: main.pdf, LaTeX source, figures, fonts, audits, evidence notes
docs/           Repository/process documentation (including the ARIS-based construction workflow)
```

## Build the paper

Use Tectonic from the `paper/` directory:

```bash
cd paper
tectonic --keep-logs main.tex
```

The official CVPR 2026 files (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) are copied unmodified. The paper uses final mode so the real author is shown. TeX Gyre Termes/Heros/Cursor fonts are bundled for reproducible XeTeX/Tectonic compilation without fallback.

## Run public compiler tests

```bash
python -m pytest tests -q -p no:cacheprovider
```

The repository includes a curated public test subset. See `paper/audits/` for the paper's deterministic claim checks, citation verification, and page audit.

## Scope and honest boundary

- Evaluation is for one fixed YOLOv3-tiny car detector, one fixed input/demo setup, and one board/runtime configuration.
- We report no full-dataset mAP, detection-accuracy benchmark, or controlled latency/throughput/energy comparison.
- The board deployment uses the GSNN runtime/loader interface; the paper focuses on the compiler-generated model payload (weights, tables, output heads, and metadata).
- The paper's 8-page body intentionally contains no separate ARIS methodology section; ARIS was used as the construction and verification workflow. See `docs/ARIS_WORKFLOW.md`.

## License and notices

Project code is released under the MIT License (`LICENSE`). CVPR 2026 template files and TeX Gyre fonts retain their original terms; see `NOTICE.md` and `paper/NOTICE.md`.

No teacher GNX, proprietary caffemodel weights, activation residue, private RTL/VHDL, or credentials are included in this repository.
