#!/usr/bin/env python3
"""Relate archived BN variance statistics to weight-block mismatch fractions."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from recompute_parameter_comparison import _parse_memory_symbols  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--caffemodel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from compiler.frontend_caffe_weights import load_caffe_layers

    _bs, _bl, before = _parse_memory_symbols(args.before)
    _as, _al, after = _parse_memory_symbols(args.after)
    _rs, _rl, reference = _parse_memory_symbols(args.reference)
    layers = load_caffe_layers(str(args.caffemodel))

    rows = []
    for address, before_sym in sorted(before.items()):
        if not (before_sym.name.startswith("G.layer") and before_sym.name.endswith("_weight")):
            continue
        layer_name = before_sym.name[len("G.") : -len("_conv_weight")]
        bn_name = f"{layer_name}-bn"
        if bn_name not in layers:
            continue
        variance = np.asarray(layers[bn_name].blobs[1].data, dtype=np.float64)
        if variance.size == 0:
            continue
        before_words = np.frombuffer(before_sym.data, dtype="<u2")
        after_words = np.frombuffer(after[address].data, dtype="<u2")
        ref_words = np.frombuffer(reference[address].data, dtype="<u2")
        count = min(len(before_words), len(after_words), len(ref_words))
        before_bad = int(np.count_nonzero(before_words[:count] != ref_words[:count]))
        after_bad = int(np.count_nonzero(after_words[:count] != ref_words[:count]))
        rows.append(
            {
                "layer": layer_name,
                "bn_layer": bn_name,
                "min_variance": float(variance.min()),
                "median_variance": float(np.median(variance)),
                "halfwords": count,
                "before_mismatches": before_bad,
                "before_mismatch_fraction": before_bad / count,
                "after_mismatches": after_bad,
                "after_mismatch_fraction": after_bad / count,
            }
        )

    log_min_var = np.log10([row["min_variance"] for row in rows])
    before_frac = np.asarray([row["before_mismatch_fraction"] for row in rows])
    after_frac = np.asarray([row["after_mismatch_fraction"] for row in rows])

    report = {
        "bn_folded_layer_count": len(rows),
        "before_pearson_log10_min_variance_vs_mismatch_fraction": float(np.corrcoef(log_min_var, before_frac)[0, 1]),
        "after_pearson_log10_min_variance_vs_mismatch_fraction": float(np.corrcoef(log_min_var, after_frac)[0, 1]),
        "before_highest_mismatch_fraction": max(rows, key=lambda row: row["before_mismatch_fraction"]),
        "after_highest_mismatch_fraction": max(rows, key=lambda row: row["after_mismatch_fraction"]),
        "layers": rows,
        "note": "Descriptive statistics over 11 BN-folded layers; correlation does not establish causality.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"BN_VARIANCE layers={len(rows)} "
        f"r_before={report['before_pearson_log10_min_variance_vs_mismatch_fraction']:.4f} "
        f"r_after={report['after_pearson_log10_min_variance_vs_mismatch_fraction']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
