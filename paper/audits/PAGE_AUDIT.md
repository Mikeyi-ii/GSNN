# Page Audit — GSNN Course Paper (revised)

**Date**: 2026-12-15
**PDF**: `main.pdf`
**PDF SHA-256**: `aa6d35009c89558030ff31fa9476a0438133939fca2fdf727fbdba6ac9b23853`
**PDF size**: 3,050,966 bytes
**Pages**: 8
**Page size**: 612 x 792 pts (letter)
**Tectonic**: `TECTONIC_RC=0`
**LaTeX issue matches** (Overfull/Underfull/Font Warning/Missing character/undefined): `0`
**CJK characters in PDF text**: `0`

## Render and inspection

- Rendered all 8 pages at 150 dpi to `pages/page-1.png` ... `pages/page-8.png`.
- Page 1: revised title (`GSNN: A Template-Aware MLIR-Fronted Compiler for Board Deployment of YOLOv3-tiny on a Custom NPU`), author (`Wenhao Chen`, `Beijing University of Posts and Telecommunications`), abstract with explicit halfword definitions, and introduction start; no clipping.
- Page 2: introduction contributions, Related Work, System Overview, and GitHub footnote; readable and no overlap.
- Page 3: Table 1 (positioning), corrected Figure 1 (single elbow arrow from Layout + head plan to Template mapping), Section 4 start, and BN equations; no clipping.
- Page 4: BN-folding discussion, Table 2 template mappings, layout/head planning, template mapping, assembly stages, and Section 5 start; no overflow.
- Page 5: Table 3 artifacts, Table 4 BN convergence, compilation results (22 blocks, 26 parameter files, 64,570,152-byte GNX), residual analysis, and relation/interface discussion; readable and not clipped.
- Page 6: 20-box diagnostic numbers, cosine-similarity relation equation, board demo text, evidence boundary, Limitations, and Conclusion; no missing glyphs or overlap.
- Page 7: Figure 2 (board demo photo, legible 22/32 boxes and 600 ms logs), Table 5 evidence summary, and References [1]-[10]; no clipping.
- Page 8: References [11]-[22]; all entries complete, no unresolved references.
- No visible text overlap, clipping, broken figures, or table overflow. No standalone `ARIS`, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, or `NOT PROVIDED` token in the PDF.

## Template and content compliance

- Official template files (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) match the CVPR 2026 author kit hashes.
- Final mode (`\usepackage{cvpr}`) shows the real author and does not show review line numbers.
- The paper uses 22 verified references and closes every citation in `references.bib`.
- The earlier redundant BN bar chart is no longer included in the paper; the numeric evidence is in Table 4 and the reproducible JSON artifacts under `experiments/`.
