# Page Audit — GSNN Course Paper (review fixes applied)

**Date**: 2026-12-15
**PDF**: `main.pdf`
**PDF SHA-256**: `4700c7d2a5deb771259cdc692fab34e8f6bce20729e6b2814d05e102e23b0052`
**PDF size**: 3,050,880 bytes
**Pages**: 8
**Page size**: 612 x 792 pts (letter)
**Tectonic**: `TECTONIC_RC=0`
**LaTeX issue matches** (Overfull/Underfull/Font Warning/Missing character/undefined): `0`
**CJK characters in PDF text**: `0`

## Render and inspection

- Rendered all 8 pages at 150 dpi to `pages/page-1.png` ... `pages/page-8.png`.
- Page 1: title, author (`Wenhao Chen`, `Beijing University of Posts and Telecommunications`), abstract with `"Across 26 packed convolution weight/bias blocks..."`, and introduction start; no clipping.
- Page 2: introduction contributions, code link as a normal sentence at the end of Introduction (no footnote), Related Work, System Overview, and Section 4 start; readable and no overlap.
- Page 3: Table 1 (positioning), corrected Figure 1 (single elbow arrow), continuation of Section 4.1, and BN equations; no clipping.
- Page 4: BN-folding discussion, Table 2 template mappings, layout/head planning, template mapping, assembly stages, and Section 5 start; no overflow.
- Page 5: Table 3 artifacts, Table 4 BN convergence, compilation results (45,635-byte lowered JSON, 110,298-byte GSNN ASM, 64,570,152-byte GNX), residual analysis with layer1 corrected, and Section 5.4 start; readable and not clipped.
- Page 6: 20-box diagnostic with experiment-manifest note, cosine-similarity relation equation, board demo text, corrected `Section 5.3` citation, Limitations, Conclusion, and References start; no missing glyphs or overlap.
- Page 7: Figure 2 (board demo photo, legible 22/32 boxes and 600 ms logs), Table 5 evidence summary (including no-GT/no-mAP boundary), and References; no clipping.
- Page 8: remaining References; all entries complete and no unresolved references.
- No visible text overlap, clipping, broken figures, or table overflow. No standalone `ARIS`, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, or `NOT PROVIDED` token in the PDF.

## Template and content compliance

- Official template files (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) match the CVPR 2026 author kit hashes.
- Final mode (`\usepackage{cvpr}`) shows the real author and does not show review line numbers.
- The code URL appears once in the Introduction body text; no Code-and-paper-sources footnote remains in the PDF.
- Related Work now includes a positioning table; Evaluation now includes explicit artifact/evidence numbers and an evidence-provenance table.
- Revised claims: abstract uses `Across 26`; BN variance example uses layer1 (`14/1,536 = 0.91%`, minimum variance `0.043`); epsilon-impact reference points to `Section 5.3`; artifact JSON/ASM sizes and 20-box grid constants are backed by checked-in experiment files.
- The paper uses 22 verified references and closes every citation in `references.bib`.
- The earlier redundant BN bar chart is not used in the paper; numeric evidence is in Table 4 and the reproducible JSON artifacts under `experiments/`.
