# Paper Plan: GSNN Template-Aware Compiler (8-page course paper)

## Paper identity

- **Title**: GSNN: A Template-Aware MLIR Compiler for Board-Validated YOLOv3-tiny Deployment on a Custom Neural Processor
- **Author**: Wenhao Chen, Beijing University of Posts and Telecommunications
- **Template**: CVPR 2026 official author kit (review/final files copied unmodified; final mode used so the real author is shown)
- **Target length**: 8 pages including references
- **Scope**: one fixed YOLOv3-tiny car-detector model, one fixed demo setup, one custom NPU deployment flow
- **Workflow note**: ARIS is used behind the scenes for planning, figures, citation verification, claim checks, and page audits. Per the user's instruction, the paper body does not contain an ARIS statement.

## One-sentence contribution

We build a template-aware MLIR compiler that turns an MLIR network description and Caffe weights into a board-validated GSNN deployment for YOLOv3-tiny, with an explicit BN-folding epsilon correction, output-head/DDR interface alignment, and a reproducible artifact path.

## Claims and evidence

| Claim | Paper claim | Evidence | Status |
|---|---|---|---|
| C1 | A dual-frontend compiler links MLIR topology with Caffe weights through a unified block IR and then performs template-aware lowering/resource binding for GSNN. | Thesis Ch. 3 (PDF pp. 29-44); compiler source; `compiler/` in repo | Verified in thesis and source |
| C2 | BN folding with epsilon=1e-5 improves 26 convolution weight/bias block match from 0.99565652 (8/26 exact) to 0.99999101 (17/26 exact). | `build/epsfix_candidate_report_20260420.md`; thesis pp. 34-35; `paper_board/figures/fig3_bn_convergence.pdf` | Verified from archived epsfix report |
| C3 | Tensor layout and output-head planning fix two FP16 heads (8x8x18 = 2,304 bytes; 16x16x18 = 9,216 bytes), DDR output order, and CPU post-processing contract. | Thesis pp. 37-38, 46-48; compiler source; board run note | Verified from thesis/source |
| C4 | Board deployment reports head relation 0.999989 / 0.999864 and drives a dual-camera demo with left 22 boxes and right 32 boxes at 600 ms per frame. | Thesis pp. 49-50; embedded board demo image `page50_img_286.png`; `figures/fig2_board_demo.png` | Thesis-reported; demo image verified |
| C5 | Scope is bounded: one fixed model/demo, existing GSNN templates/deployment interface, no full-dataset mAP or controlled latency/energy benchmark, no claim of a fully from-scratch runtime. | Paper Section 5.6 and Section 6; thesis Chapter 4-5 | Verified as boundary statement |

## Section plan (8 pages)

1. Abstract (~0.3 page)
2. Introduction (~0.8 page): edge NPU deployment gap; MLIR/Caffe/GSNN; contributions; GitHub URL.
3. Related Work (~0.5 page): compilers/MLIR/NPU stacks; tensor/data movement; detection/precision/validation.
4. System Overview and Deployment Contract (~0.9 page + Fig. 1): GSNN four resources, YOLOv3-tiny heads, DDR/CPU post-processing, deployment contract.
5. Compiler Design (~2.2 pages + Tables 1-3): frontend/block IR; fusion/BN folding; layout/head planning; template mapping/resource binding; assembly/deployment artifacts.
6. Evaluation (~2.0 pages + Figs. 2-3 + Table 4): setup; artifact integrity; BN convergence; CPU-GSNN interface; board results; failure analysis; scope.
7. Limitations (~0.35 page)
8. Conclusion (~0.35 page)
9. References (~0.8 page)

## Figure and table budget

- Fig. 1: GSNN template-aware compilation and board deployment pipeline (2-column).
- Fig. 2: BN-folding convergence bar chart (1-column).
- Fig. 3: Real board demo photo (2-column): two camera streams, vehicle boxes, log `detection left: 22 boxes, 600 ms`, `detection right: 32 boxes, 600 ms`.
- Table 1: BN-folding convergence (1-column).
- Table 2: Representative block-to-template mappings (1-column).
- Table 3: Compiler stages and generated artifacts (2-column).
- Table 4: Board failure analysis and final validation (2-column).

## Explicit non-claims

- No claim of full-dataset mAP or detection accuracy.
- No claim of controlled latency/throughput/energy benchmarking; 600 ms is demo-reported.
- No claim that relation is a bit-exact error count.
- No claim that the compiler builds a fully independent runtime from scratch.
- No detailed discussion of the runtime shell provenance in the paper body; the deployment is described through the GSNN runtime/loader interface.
- No ARIS statement inside the PDF body.

## Required final checks

- Official `cvpr.sty`, `preamble.tex`, and `ieeenat_fullname.bst` hash-match the CVPR 2026 author kit.
- `main.pdf` is 8 pages, letter, and compiles with `TECTONIC_RC=0`.
- All figures/tables are legible and no page has clipping/overflow.
- All cited keys exist in `references.bib`; all entries are used.
- No banned phrases in the PDF (`ARIS`, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, `NOT PROVIDED`).
- GitHub URL `https://github.com/Mikeyi-ii/GSNN` appears in the paper and is accessible after push.
