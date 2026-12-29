# Custom Tool Detection using YOLO26n — Results & Comparison Report

## 1. Dataset Source, License & Audit
- **Dataset:** [`akameswa/tool-safety-dataset`](https://huggingface.co/datasets/akameswa/tool-safety-dataset) (MIT License)
- **Upstream Image Source:** [Roboflow Universe `object_detection_2-j9tgq`](https://universe.roboflow.com/objectdetection-w4liy/object_detection_2-j9tgq)
- **Audit Summary ([dataset_audit.md](dataset_audit.md)):**
  - Raw rows: `7,458` (`0` corrupted images; `12` dropped after excluding non-tool classes `Gun` and `Hand`).
  - Annotation cleanup: `1,518` slightly out-of-bounds `[x1, y1, x2, y2]` coordinates clamped to image dimensions; `0` degenerate boxes.
  - Leakage prevention: Removed `2` exact SHA-256 duplicates and `789` perceptual-hash (`128-bit dHash`, Hamming `<= 8`) near-duplicates **before** splitting.
  - Clean `70:20:10` stratified split: **4,657 train / 1,331 val / 667 test** (`6,655` unique images across **15 hand-tool classes**).
  - Observed class imbalance: `51.56x` max/min box ratio (`Screwdriver` 7,579 boxes vs. `Handsaw` 147 boxes).

## 2. Model & Local Training Configuration
- **Model:** Exclusively **YOLO26n** (`yolo26n.pt`, fused: `121` layers, `2,393,137` parameters, `5.4` GFLOPs).
- **Hardware:** Local PC — **NVIDIA GeForce RTX 4050 Laptop GPU** (`5764 MiB` usable CUDA VRAM) + **Intel Core i5-14450HX**.
- **Training Setup:** `640x640`, `batch=16`, `epochs=100` configured with `patience=20` early stopping, cosine LR (`lr0=0.01`), HSV/rotation/scale/flip/mosaic augmentations.
- **Run Note:** Training completed epochs **1–57** on the RTX 4050 (~36 s/epoch, ~2.54 GB VRAM) before being stopped to finalize deliverables; `best.pt` ([yolo26n_tools_best.pt](../weights/yolo26n_tools_best.pt)) achieved peak validation `mAP@50-95 = 0.7795` (`mAP@50 = 0.9857`) at epoch 53 and `mAP@50 = 0.9866` at epoch 57.

## 3. Held-Out Test Split Evaluation (667 Images, 2,389 Instances)
From [eval_metrics.json](eval_metrics.json):

| Metric | Score |
| :--- | ---: |
| **mAP@50** | **0.9846** |
| **mAP@50-95** | **0.7824** |
| **Precision** | **0.9798** |
| **Recall** | **0.9619** |

### Per-Class AP (Test Split)
| Class | AP@50 | AP@50-95 |
| :--- | ---: | ---: |
| `Adjustable spanner` | 0.9998 | 0.8015 |
| `Needle-nose pliers` | 1.0000 | 0.7921 |
| `Calipers` | 1.0000 | 0.8417 |
| `Gas wrench` | 0.9991 | 0.7881 |
| `Hammer` | 0.9960 | 0.8362 |
| `Pliers` | 0.9951 | 0.8449 |
| `Ratchet` | 0.9927 | 0.7438 |
| `Handsaw` | 0.9918 | 0.7811 |
| `Drill` | 0.9891 | 0.8345 |
| `Wrench` | 0.9821 | 0.6864 |
| `Cutting pliers` | 0.9790 | 0.7882 |
| `Screwdriver` | 0.9721 | 0.7098 |
| `Utility knife` | 0.9703 | 0.7761 |
| `Tape measure` | 0.9620 | 0.7457 |
| `Backsaw` | 0.9406 | 0.7664 |

### Artifacts & Error Analysis
- **Training/Validation Curves:** [training_curves.png](training_curves.png)
- **Confusion Matrices & Curves:** [confusion_matrix.svg](confusion_matrix.svg), [confusion_matrix_normalized.svg](confusion_matrix_normalized.svg), [BoxPR_curve.svg](BoxPR_curve.svg), [BoxF1_curve.svg](BoxF1_curve.svg)
- **Visualizations:** [correct_detections.jpg](correct_detections.jpg), [failure_cases.jpg](failure_cases.jpg)
- **Failure Modes Observed:**
  1. Dense clusters of small screwdrivers packed side-by-side (`conf=0.25` missed 1–2 overlapping small shafts).
  2. Tight IoU (`<0.5`) mismatch where rotated dataset ground-truth boxes were looser than the predicted tight box.
  3. Domain shift on real cluttered room webcam images ([real_camera_pliers.jpg](inference_tests/real_camera_pliers.jpg)): when small pliers occupy `<2%` of a cluttered floor/bed frame (`75x53 px`), the model missed the small pliers and produced a false-positive `Hammer` (`0.53`) on the background fabric—indicating that fine-tuning on ~50–100 local camera frames is recommended for distant tabletop/floor scenes.

## 4. Inference Stress Tests (Unseen Images & Video)
- **Multi-Condition Suite ([condition_stress_grid.jpg](inference_tests/condition_stress_grid.jpg)):**
  - Original unseen image: `Screwdriver` (`0.855`)
  - Rotated 45° (`0.85x` scale): `Screwdriver` (`0.758`)
  - Low lighting (`0.45x` brightness): `Screwdriver` (`0.837`)
  - Distant scale (`0.5x` padded): `Screwdriver` (`0.922`)
- **Video Inference (30-frame MP4, [annotated_test_clip.mp4](inference_tests/annotated_test_clip.mp4)):**
  - Pure OpenCV video decoding: `0.472 ms/frame`
  - YOLO26n GPU inference: `3.82 ms/frame` (`93` tool detections across 30 frames)

## 5. Deployment Export & Latency Benchmarks (`imgsz=640`, 100 runs, 10 warmup)
From [deployment_benchmarks.json](deployment_benchmarks.json):

| Runtime & Device | Image Decode (ms) | Preprocess (ms) | Model Inference (ms) | Inference p95 (ms) | Postprocess (ms) | Total Mean (ms) | Model FPS | End-to-End FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch GPU** (`RTX 4050`) | 1.036 | 0.318 | **3.054** | 3.277 | 0.412 | 3.784 | **327.43** | **264.27** |
| **ONNX Runtime CPU** (`i5-14450HX`) | 1.029 | 1.204 | **13.211** | 14.524 | 0.603 | 15.018 | **75.69** | **66.59** |
| **PyTorch CPU** (`i5-14450HX`) | 1.078 | 0.457 | **27.464** | 28.460 | 0.456 | 28.377 | **36.41** | **35.24** |
| **NCNN CPU** (`i5-14450HX`) | 1.002 | 0.546 | **36.137** | 50.343 | 0.731 | 37.415 | **27.67** | **26.73** |

- **Exported Models:** ONNX ([yolo26n_tools_best.onnx](../weights/yolo26n_tools_best.onnx), `9.3 MB`) and NCNN ([yolo26n_tools_best_ncnn_model](../weights/yolo26n_tools_best_ncnn_model), `9.3 MB`), with identical prediction parity verified on test inputs.
- **Raspberry Pi 5 Note:** Raspberry Pi 5 hardware was not attached to this x86_64 PC, so no Pi 5 benchmarks were fabricated. To measure actual Pi 5 CPU latency (where NCNN ARM64 NEON typically outperforms x86_64 NCNN), run:
  ```bash
  python3 scripts/export_and_benchmark.py --weights weights/yolo26n_tools_best.pt
  ```
