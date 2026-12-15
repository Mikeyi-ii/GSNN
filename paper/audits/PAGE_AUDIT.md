# Page Audit — GSNN Course Paper

**Date**: 2026-12-15  
**PDF**: `main.pdf`  
**PDF SHA-256**: `89265d37a0e89a6f54631bc8aa554ec35665e46bf7443d13776ac6ab3b06d788`  
**Pages**: 8  
**Page size**: 612 x 792 pts (letter)  
**Tectonic**: `TECTONIC_RC=0`  
**LaTeX issue matches** (Overfull/Underfull/Font Warning/Missing character/undefined): `0`

## Render and inspection

- Rendered all 8 pages at 150 dpi to `pages/page-1.png` ... `pages/page-8.png`.
- Contact sheet: `contact_sheet.png`.
- Page 1: title, real author (`Wenhao Chen`, `Beijing University of Posts and Telecommunications`), abstract, and introduction start; abstract is in the official CVPR environment.
- Page 2: introduction contributions, related work, and system overview.
- Page 3: Figure 1 (template-aware compilation pipeline); readable labels, no clipping.
- Page 4: Tables 1 and 2 (BN convergence and template mapping); fit within columns.
- Page 5: Table 3 (compiler stages/artifacts) and Figure 2 (BN convergence); readable and not clipped.
- Page 6: evaluation text and the start of the board results.
- Page 7: Figure 3 (board demo photo), Table 4 (failure analysis and final validation), and references start. The demo log in the photo is legible: `detection left: 22 boxes, 600 ms`, `detection right: 32 boxes, 600 ms`.
- Page 8: remaining references; no missing characters or unresolved citations.
- No visible text overlap, clipping, broken figures, or table overflow.

## Compliance checks

- Official template files (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) match the CVPR 2026 author kit hashes (`CLAIM_CHECK.json`).
- Final mode (`\usepackage{cvpr}`) used so the real author is shown.
- No standalone `ARIS` token, no `GITHUB_PUBLISH_BLOCKED`, no `teacher shell`, and no `NOT PROVIDED` in the PDF text.
- GitHub URL appears in the introduction footnote: `https://github.com/Mikeyi-ii/GSNN`.
