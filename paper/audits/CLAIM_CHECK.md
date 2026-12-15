# Deterministic Claim Check

**Date**: 2026-12-15  
**Script**: `audits/claim_check.py`  
**Output**: `audits/CLAIM_CHECK.json`

```text
CLAIM_CHECK=PASS
CHECKS=86
FAILED=0
```

Checks include: official CVPR 2026 template hashes, 8-page letter PDF, author/institution/title/GitHub URL presence, revised numerical claims (31,029,248 halfwords; 0.99574814 → 0.99999120; 8/26 → 17/26; 273 residual halfwords; 0.999989/0.999864; 22/32 boxes; 600 ms), citation closure, citation verification PASS, required figures, stale-value rejection, and banned-phrase checks (`ARIS` standalone, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, `NOT PROVIDED`, and the colloquial/unsupported phrases removed in revision).
