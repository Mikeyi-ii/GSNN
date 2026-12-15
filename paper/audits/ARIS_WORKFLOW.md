# ARIS Workflow Used for This Paper

This is a repository/process note, **not part of the paper PDF**.

The 8-page paper was constructed through the following ARIS-style research workflow:

1. **paper-plan**: `PAPER_PLAN.md` and `CLAIMS_EVIDENCE_MATRIX.md` define the 8-page structure, claims, figure/table budget, and explicit non-claims.
2. **paper-figure**: `tools/generate_board_figures.py` generates the architecture diagram; the archived board demo image from the author's thesis PDF page 50 is stored as `figures/fig2_board_demo.png`. The redundant BN bar chart was removed and the BN evidence is reported in Table 4 with a reproducible parameter checker.
3. **paper-write / paper-compile**: LaTeX is written under the unmodified official CVPR 2026 template; Tectonic compiles `main.pdf` to 8 pages with `TECTONIC_RC=0` and zero overfull/undefined issues.
4. **citation-audit**: ARIS `verify_papers.py` verifies all 22 cited references (`CITATION_VERIFY.json`: PASS, 22/22 verified, 0 pending, hallucination rate 0.0).
5. **paper-claim-audit**: `audits/claim_check.py` performs 97 deterministic checks on the template hashes, PDF page count, numerical claims, stale values, citation closure, figures, and banned phrases (`CLAIM_CHECK.json`: PASS, 97/97).
6. **page audit**: `audits/PAGE_AUDIT.md` records visual inspection of all 8 rendered pages.
7. **parameter re-audit**: `experiments/recompute_parameter_comparison.py` re-derives the 26-block BN comparison from the archived GNX pair. The revision replaced the ambiguous 30,374,720-element note with the reproducible complete-symbol view of 31,029,248 halfwords.

The paper PDF itself intentionally contains no ARIS methodology section; ARIS is a construction/verification workflow, not a paper contribution.

8. **review-fix audit**: `audits/claim_check.py` now verifies the corrected layer1 variance example, the `Section 5.3` reference, the abstract `Across 26` phrasing, the 45,635-byte JSON and 110,298-byte ASM sizes in `artifact_summary.json`, the 20-box configuration in `experiments/fixed_box_grid.json`, and the removal of the old layer13 sentence.