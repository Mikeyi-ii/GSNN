# Deterministic Claim Check

**Date**: 2026-12-15  
**Script**: `audits/claim_check.py`  
**Output**: `audits/CLAIM_CHECK.json`

```text
CLAIM_CHECK=PASS
CHECKS=45
FAILED=0
```

Checks include: official template hashes, 8-page letter PDF, author/institution/GitHub URL presence, key numerical claims, citation closure, citation verification PASS, required figure files, and absence of banned tokens (`ARIS` standalone, `GITHUB_PUBLISH_BLOCKED`, `teacher shell`, `NOT PROVIDED`, TODO/TBD).
