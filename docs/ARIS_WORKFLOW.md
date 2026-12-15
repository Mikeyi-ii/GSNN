# ARIS Workflow Used for This Paper

This is a repository/process note, **not part of the paper PDF**.

The 8-page paper was constructed through the following ARIS-style research workflow:

1. **paper-plan**: `PAPER_PLAN.md` and `CLAIMS_EVIDENCE_MATRIX.md` define the 8-page structure, claims, figure/table budget, and explicit non-claims.
2. **paper-figure**: `tools/generate_board_figures.py` generates the architecture diagram and BN-convergence chart; the real board demo image is cropped from the author's thesis PDF page 50 and stored as `figures/fig2_board_demo.png`.
3. **paper-write / paper-compile**: LaTeX is written under the unmodified official CVPR 2026 template; Tectonic compiles `main.pdf` to 8 pages with `TECTONIC_RC=0` and zero overfull/undefined issues.
4. **citation-audit**: ARIS `verify_papers.py` verifies all 22 cited references (`CITATION_VERIFY.json`: PASS, 22/22 verified, 0 pending, hallucination rate 0.0).
5. **paper-claim-audit**: `audits/claim_check.py` performs 45 deterministic checks on the template hashes, PDF page count, numerical claims, citation closure, figures, and banned phrases (`CLAIM_CHECK.json`: PASS, 45/45).
6. **page audit**: `audits/PAGE_AUDIT.md` records visual inspection of all 8 rendered pages.

The paper PDF itself intentionally contains no ARIS methodology section; ARIS is a construction/verification workflow, not a paper contribution.
