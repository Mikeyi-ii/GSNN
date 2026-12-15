# Paper Plan: GSNN Template-Aware MLIR-Fronted Compiler (8-page course paper)

## Paper identity

- **Title**: GSNN: A Template-Aware MLIR-Fronted Compiler for Board Deployment of YOLOv3-tiny on a Custom NPU
- **Author**: Wenhao Chen, Beijing University of Posts and Telecommunications
- **Template**: CVPR 2026 official author kit (review/final files copied unmodified; final mode used so the real author is shown)
- **Target length**: 8 pages including references
- **Scope**: one fixed YOLOv3-tiny car-detector model, one fixed demo setup, one custom NPU deployment flow
- **Workflow note**: ARIS is used behind the scenes for planning, figures, citation verification, claim checks, and page audits. Per the user's instruction, the paper body does not contain an ARIS statement.

## One-sentence contribution

We build a template-aware, MLIR-fronted compiler that turns an ONNX-dialect MLIR description and Caffe weights into a reproducible GSNN board-deployment artifact for YOLOv3-tiny, with an explicit BN-folding epsilon study, output-head interface alignment, and an auditable evidence boundary.

## Claims and evidence

| Claim | Paper claim | Evidence | Status |
|---|---|---|---|
| C1 | A deterministic frontend links an ONNX-dialect MLIR topology with Caffe weights through a unified block IR and lowers blocks to GSNN templates and four-resource plans. | Thesis Ch. 3; `compiler/` in repo; `paper/experiments/artifact_summary.json` | Verified from source and archived lowered JSON |
| C2 | BN folding with epsilon=1e-5 improves the complete packed memory-symbol match over 26 convolution weight/bias blocks from 30,897,316/31,029,248 = 0.99574814 (8/26 exact) to 31,028,975/31,029,248 = 0.99999120 (17/26 exact), leaving 273 halfwords across 9 weight blocks. | `paper/experiments/recompute_parameter_comparison.py`; `paper/experiments/parameter_comparison.json`; archived GNX pair | Recomputed from archived GNX pair |
| C3 | Tensor layout and output-head planning fix two FP16 heads (8x8x18 = 1,152 elements / 2,304 bytes; 16x16x18 = 4,608 elements / 9,216 bytes), DDR regions, and CPU read order. | Lowered JSON; compiler source; `paper/experiments/artifact_summary.json` | Verified |
| C4 | An archived board record reports head relation 0.999989 / 0.999864 and a dual-camera demo with 22/32 boxes at 600 ms per frame. | Thesis p. 49-50; embedded board demo image; `figure 2` | Archive-only; raw serial log/reference dump not retained |
| C5 | The evaluation is a fixed-model deployment study with explicit boundaries; no dataset-level mAP, controlled latency/energy result, or multi-model generalization is claimed. | Paper Sec. 5.1, 5.6, and Sec. 6 | Verified as boundary statement |

## Figure and table budget

- Fig. 1: GSNN template-aware compilation and board deployment pipeline (2-column).
- Fig. 2: Archived board demo photo (2-column): two camera streams, vehicle boxes, log `detection left: 22 boxes, 600 ms`, `detection right: 32 boxes, 600 ms`.
- Table 1: Positioning relative to representative compiler stacks (2-column).
- Table 2: BN-folding convergence over 26 parameter blocks (1-column).
- Table 3: Representative block-to-template mappings (1-column).
- Table 4: Compiler stages and generated artifacts (2-column).
- Table 5: Evidence summary with provenance status (2-column).

## Explicit non-claims

- No full-dataset mAP, precision, recall, or detection-accuracy benchmark.
- No controlled latency/throughput/energy claim; 600 ms is demo-reported without component breakdown.
- Relation is cosine similarity, not a bit-exact error count; raw board log is not retained.
- 17/26 exact parameter blocks do not imply full-network bit-exactness.
- The experimental C++ `gsnn` dialect skeleton is not used by the board path evaluated here.
- No detailed discussion of runtime-shell provenance in the paper body; the deployment is described through the GSNN runtime/loader interface.
- No ARIS statement inside the PDF body.

## Required final checks

- Official `cvpr.sty`, `preamble.tex`, and `ieeenat_fullname.bst` hash-match the CVPR 2026 author kit.
- `main.pdf` is 8 pages, letter, and compiles with `TECTONIC_RC=0`.
- All figures/tables are legible and no page has clipping/overflow.
- All cited keys exist in `references.bib`; all entries are used.
- No banned phrases in the PDF (`ARIS`, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, `NOT PROVIDED`).
- GitHub URL `https://github.com/Mikeyi-ii/GSNN` appears in the paper and is accessible after push.
