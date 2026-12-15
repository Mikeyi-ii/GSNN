# Deterministic Claim Check

**Date**: 2026-12-15
**Script**: `audits/claim_check.py`
**Output**: `audits/CLAIM_CHECK.json`

```text
CLAIM_CHECK=PASS
CHECKS=97
FAILED=0
```

Checks include: official CVPR 2026 template hashes, 8-page letter PDF, author/institution/title/GitHub URL presence, revised numerical claims (31,029,248 halfwords; 0.99574814 -> 0.99999120; 8/26 -> 17/26; 273 residual halfwords; 0.999989/0.999864; 22/32 boxes; 600 ms; 45,635-byte JSON; 110,298-byte ASM; layer1 variance example; 20-box manifest), citation closure, citation verification PASS, required figures, stale-value rejection (including old layer13 sentence), and banned-phrase checks.
