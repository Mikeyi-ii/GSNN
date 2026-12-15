#!/usr/bin/env python3
"""Deterministic claim/template checks for the 8-page GSNN course paper."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from pypdf import PdfReader

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE
AUTHOR_KIT = Path(r"E:\biye\build\f007_gsnn_cvpr2026_20261214\cvpr2026_author_kit\author-kit-CVPR2026-v1-latex-")
checks = []

def h(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def add(name, ok, detail):
    checks.append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

tex = "\n".join(p.read_text(encoding="utf-8") for p in sorted((PAPER/"sec").glob("*.tex")))
pdf_text = (PAPER/"FINAL_PDF_TEXT.txt").read_text(encoding="utf-8") if (PAPER/"FINAL_PDF_TEXT.txt").is_file() else ""
pdf_norm = re.sub(r"\s+", " ", pdf_text)
pdf_compact = re.sub(r"\s+", "", pdf_text)

# Official CVPR 2026 style files must be byte-identical to the author kit.
official = {
    "cvpr.sty": "2602473285d1a7df2a445ac89b76e1afa0acab78e056f0369d19770245190153",
    "preamble.tex": "f666a85903f49929395951e7afb620e96d4e208334623f23135298b4d7f06228",
    "ieeenat_fullname.bst": "e38e6166bd7b1e6d23a1b79dcdb55c656e4fcdbe91bdf6b50d827e6b5d1aacfc",
}
for f, expected in official.items():
    p = PAPER/f
    add(f"template_{f}", p.is_file() and h(p) == expected, f"sha256={h(p) if p.is_file() else 'missing'}")

r = PdfReader(str(PAPER/"main.pdf"))
page_count = len(r.pages)
box = r.pages[0].mediabox
add("pdf_pages_8", page_count == 8, f"pages={page_count}")
add("pdf_letter", abs(float(box.width)-612) < 0.5 and abs(float(box.height)-792) < 0.5, f"box={box.width}x{box.height}")

for token in [
    "Wenhao Chen",
    "Beijing University of Posts and Telecommunications",
    "A Template-Aware MLIR-Fronted Compiler",
]:
    add(f"pdf_text_{token}", token.lower() in pdf_text.lower(), f"present={token.lower() in pdf_text.lower()}")

# Numerical claims in the revised paper.
required_source = [
    "0.99574814", "0.99999120", "30,897,316", "31,028,975", "31,029,248",
    "131,932", "273", "8/26", "17/26", "6/13", "13/13",
    "0.999989", "0.999864", "22/32", "600 ms", "2,304", "9,216",
    "5,760", "11,520", "64,570,152", "34,666,768", "22 blocks",
    "13 convolution", "cosine similarity", "45,635", "110,298", "layer1 has", "14/1", "20-box configuration",
]
for token in required_source:
    add(f"claim_source_{token}", token in tex, f"present_in_tex={token in tex}")

findings = {
    "0.99574814": "0.99574814" in pdf_norm,
    "0.99999120": "0.99999120" in pdf_norm,
    "0.999989": "0.999989" in pdf_norm,
    "0.999864": "0.999864" in pdf_norm,
    "600 ms": "600 ms" in pdf_norm,
    "22/32": "22/32" in pdf_norm,
    "5,760": "5,760" in pdf_norm,
    "11,520": "11,520" in pdf_norm,
    "cosine similarity": "cosine similarity" in pdf_norm,
    "45,635": "45,635" in pdf_norm,
    "110,298": "110,298" in pdf_norm,
    "layer1 has": "layer1 has" in pdf_norm,
    "20-box configuration": "20-box configuration" in pdf_norm,
    "Mikeyi-ii/GSNN": "https://github.com/Mikeyi-ii/GSNN" in pdf_compact,
}
for token, present in findings.items():
    add(f"claim_pdf_{token}", present, f"present_in_pdf={present}")

# The paper must not retain stale values from the earlier draft or banned phrases.
stale = ["0.99565652", "0.99999101", "30,374,720", "1,932", "4/13", "layer13 has"]
for token in stale:
    source_hit = bool(re.search(r"(?<![0-9.])" + re.escape(token) + r"(?![0-9.])", tex))
    pdf_hit = bool(re.search(r"(?<![0-9.])" + re.escape(token) + r"(?![0-9.])", pdf_norm))
    add(f"stale_source_{token}", not source_hit, f"source_contains={source_hit}")
    add(f"stale_pdf_{token}", not pdf_hit, f"pdf_contains={pdf_hit}")

banned = [
    "GITHUB_PUBLISH_BLOCKED", "teacher shell", "NOT PROVIDED", "TODO", "TBD",
    "cosmetic", "chaotic", "checkability", "offline host", "board-run artifact",
    "board-running deployment", "stable vehicle boxes", "Board-Validated",
]
for token in banned:
    add(f"banned_source_{token}", token.lower() not in tex.lower(), f"source_contains={token.lower() in tex.lower()}")
    add(f"banned_pdf_{token}", token.lower() not in pdf_norm.lower(), f"pdf_contains={token.lower() in pdf_norm.lower()}")
add("banned_source_ARIS", re.search(r"\bARIS\b", tex, re.I) is None, "standalone ARIS token absent")
add("banned_pdf_ARIS", re.search(r"\bARIS\b", pdf_norm, re.I) is None, "standalone ARIS token absent in PDF")

# Citation closure.
bib = (PAPER/"references.bib").read_text(encoding="utf-8")
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for g in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
    cited.update(k.strip() for k in g.split(",") if k.strip())
add("citations_missing", not (cited - bibkeys), f"missing={sorted(cited-bibkeys)}")
add("citations_uncited", not (bibkeys - cited), f"uncited={sorted(bibkeys-cited)}")
cit_in = json.loads((PAPER/"citation_input.json").read_text(encoding="utf-8"))
add("citation_input_covers_cited", {e["id"] for e in cit_in} == cited, f"input={len(cit_in)} cited={len(cited)}")
cit_verify = json.loads((PAPER/"CITATION_VERIFY.json").read_text(encoding="utf-8"))
add("citation_verify_pass", cit_verify.get("verdict") == "PASS" and cit_verify.get("pending_rate") == 0.0, f"verdict={cit_verify.get('verdict')} pending={cit_verify.get('pending_rate')}")

for f in ["fig1_architecture.pdf", "fig2_board_demo.png"]:
    add(f"figure_{f}", (PAPER/"figures"/f).is_file(), f"exists={(PAPER/'figures'/f).is_file()}")

report = {"schema_version":"gsnn.course_paper.claim_check.v2","checks_total":len(checks),"checks_failed":sum(c["status"]!="PASS" for c in checks),"verdict":"PASS" if all(c["status"]=="PASS" for c in checks) else "FAIL","checks":checks}
out = PAPER/"audits"/"CLAIM_CHECK.json"
out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(f"CLAIM_CHECK={report['verdict']} CHECKS={report['checks_total']} FAILED={report['checks_failed']} OUT={out}")
raise SystemExit(0 if report["verdict"]=="PASS" else 1)
