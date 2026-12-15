# Evidence notes

- Primary design source: `2022210912+陈文豪+一种神经网络模型编译器设计与应用（普通版）.pdf` (61 pages), Chapters 3-5.
- Compiler design details: thesis Ch. 3, PDF pp. 29-44 (frontend, block IR, fusion/BN folding, layout, template mapping, resource binding, assembly/deployment artifacts).
- BN folding quantitative records: `epsfix_candidate_report_20260420.md` (public extract with runtime-section provenance omitted) and the reproducible full-symbol computation in `../experiments/parameter_comparison.json`.
- Board demo image: embedded image from thesis PDF p. 50 (xref 286, 3420x2565); cropped to the monitor content and saved as `../figures/fig2_board_demo.png`.
- Thesis p. 49 reports board relation approximately 0.999989 and 0.999864; the raw serial log containing those two values was not found separately in `E:\biye` during this freeze. The demo image is preserved; the relation values are attributed to the thesis/board-side run record.
- Board demo image log: `detection left: 22 boxes, 600 ms` and `detection right: 32 boxes, 600 ms`.
- No third-party reference GNX, proprietary caffemodel weights, activation residue, private RTL/VHDL, credentials, or large private logs are included in the paper/repository.

## 2026-12-15 revised parameter evidence

The earlier hand-off note (`epsfix_candidate_report_20260420.md`) reports 30,374,720 logical parameter elements (0.99565652 to 0.99999101, 8/26 to 17/26 exact blocks). That note did not state the span definition, and the total does not equal the complete packed memory-symbol total.

The revised paper therefore uses the reproducible full-symbol view:

- 26 convolution weight/bias memory symbols (13 convolution layers x 2 tensors)
- 31,029,248 FP16 halfwords in total
- before: 30,897,316 / 31,029,248 = 0.99574814, 8/26 exact blocks
- after: 31,028,975 / 31,029,248 = 0.99999120, 17/26 exact blocks
- residual: 273 halfwords in 9 weight blocks, all 13 bias blocks exact after correction

The recomputation is implemented by `../experiments/recompute_parameter_comparison.py` and recorded in `../experiments/parameter_comparison.json`. The comparison matches symbols by address because the archived reference uses different symbol names. The public repository does not redistribute the proprietary caffemodel or the three archived GNX artifacts.

## Relation metric

The GSNN simulation tooling (`GSNN-tools/bin/gsn-sim`) prints `relation` together with L2 norms and `xcross`. Binary inspection shows `relation = dot(e, d) / (||e||_2 ||d||_2)` after converting FP16 head values to double, skipping signed infinities, and adding 1e-90 to each squared norm. This is cosine similarity, not a bit-exact error count. The board values remain archive-only because the raw serial log and reference head dump were not retained.
