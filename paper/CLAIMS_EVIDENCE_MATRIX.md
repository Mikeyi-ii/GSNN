# Claims-Evidence Matrix

| ID | Claim in paper | Exact evidence | Status | Boundary |
|---|---|---|---|---|
| C1 | An ONNX-dialect MLIR topology, Caffe weights, and a deployment manifest are linked into a unified block IR and lowered to GSNN templates and four-resource plans. | Thesis Ch. 3; compiler source; `experiments/artifact_summary.json` | Verified from source and archived lowered JSON | One fixed YOLOv3-tiny model; not a general multi-frontend or MLIR-dialect implementation |
| C2 | BN folding with epsilon=1e-5 improves the complete packed memory-symbol match from 30,897,316/31,029,248 = 0.99574814 (8/26 exact) to 31,028,975/31,029,248 = 0.99999120 (17/26 exact), leaving 273 residual halfwords in 9 weight blocks. | `experiments/recompute_parameter_comparison.py`; `experiments/parameter_comparison.json`; archived GNX pair | Recomputed | Parameter-block match, not full-network bit-exactness |
| C3 | YOLOv3-tiny output heads are 1x18x8x8 (1,152 FP16 elements / 2,304 bytes) and 1x18x16x16 (4,608 FP16 elements / 9,216 bytes), with explicit DDR addresses and CPU read order. | Thesis pp. 37-38 and 46-48; compiler JSON; `experiments/artifact_summary.json` | Verified | Fixed model/deployment contract |
| C4 | An archived board record reports relation 0.999989 / 0.999864 and a dual-camera demo with 22/32 boxes at 600 ms per frame. | Thesis pp. 49-50; embedded board demo image; Figure 2 | Archive-only | Relation is cosine similarity; 600 ms is demo-reported; raw serial log/reference dump not retained |
| C5 | The evaluation is a fixed-model deployment study; no mAP, controlled latency/energy benchmark, or multi-model generalization is claimed. | Paper Sec. 5.1, 5.6, Sec. 6 | Verified as boundary | No overclaim beyond the archived evidence |
