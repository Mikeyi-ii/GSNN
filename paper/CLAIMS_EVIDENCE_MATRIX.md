# Claims-Evidence Matrix

| ID | Claim in paper | Exact evidence | Status | Boundary |
|---|---|---|---|---|
| C1 | MLIR network structure + Caffe weights + deployment manifest are linked into a unified block IR and lowered to GSNN templates/resource plans. | Thesis Ch. 3, PDF pp. 29-44; compiler source `compiler/`; `PAPER_PLAN.md` | Verified from thesis/source | One fixed YOLOv3-tiny model; not general multi-frontend support |
| C2 | BN folding with epsilon=1e-5 improves element-wise match from 30,242,788/30,374,720 = 0.99565652 to 30,374,447/30,374,720 = 0.99999101, and exact blocks from 8/26 to 17/26. | `build/epsfix_candidate_report_20260420.md`; thesis pp. 34-35; Table 1 and Fig. 2 | Verified from archived report | Parameter-block match, not a claim of full-network bit-exactness |
| C3 | YOLOv3-tiny output heads are 1x18x8x8 (2,304 bytes FP16) and 1x18x16x16 (9,216 bytes FP16); the layout pass fixes DDR locations, order, and CPU post-processing contract. | Thesis pp. 37-38 and 46-48; `GSNN_YOLO_BOARD_RUN_NOTE.md`; Table 4 | Verified from thesis/source | Fixed model/board demo |
| C4 | Board deployment reports relation 0.999989 / 0.999864 and drives a dual-camera demo with 22/32 boxes at 600 ms per frame. | Thesis pp. 49-50; embedded image from thesis PDF page 50 (`page50_img_286.png`); `figures/fig2_board_demo.png` | Thesis-reported; demo image verified | Relation is correlation-like; 600 ms is demo-reported; not mAP or controlled latency |
| C5 | The evaluation is a fixed deployment study; full-dataset accuracy, multi-model generalization, and a fully from-scratch runtime remain future work. | Paper Sec. 5.6 and Sec. 6; thesis Ch. 4-5 | Verified as boundary | No overclaim to general CVPR benchmark performance |
