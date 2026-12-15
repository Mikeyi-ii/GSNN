# Evidence notes

- Primary design source: `2022210912+陈文豪+一种神经网络模型编译器设计与应用（普通版）.pdf` (61 pages), Chapters 3-5.
- Compiler design details: thesis Ch. 3, PDF pp. 29-44 (frontend, block IR, fusion/BN folding, layout, template mapping, resource binding, assembly/deployment artifacts).
- BN folding quantitative report: `E:\biye\build\epsfix_candidate_report_20260420.md` (copied here as `epsfix_candidate_report_20260420.md`).
- Board-related working record: `E:\biye\build\交付包\06_YOLO上版完整工作记录_20260428\YOLO上版完整工作记录_20260428.md`.
- Board demo image: embedded image from thesis PDF p. 50 (xref 286, 3420x2565); cropped to the monitor content and saved as `../figures/fig2_board_demo.png`.
- Thesis p. 49 reports board relation approximately 0.999989 and 0.999864; the raw serial log containing those two values was not found separately in `E:\biye` during this freeze. The demo image is preserved; the relation values are attributed to the thesis/board-side run record.
- Board demo image log: `detection left: 22 boxes, 600 ms` and `detection right: 32 boxes, 600 ms`.
- No teacher GNX, proprietary caffemodel weights, activation residue, private RTL/VHDL, credentials, or large private logs are included in the paper/repository.
