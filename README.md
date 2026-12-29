<img src="assets/icon.svg" width="64" height="64" alt="arm-train icon">

# arm-train

Autonomous **perception, grasp planning, visual servoing, and pick-and-place** stack for **Raspberry Pi 5 + Hiwonder xArm / ArmPi-FPV** robotic arms.

This repository combines **classical computer vision**, **custom deep-learning object detection (YOLO26n)**, **analytical inverse/forward kinematics**, **minimum-jerk trajectory planning**, **closed-loop visual servoing**, and **edge deployment engineering** into a modular, well-tested Python codebase—with full `dry_run` simulation support for hardware-free development.

---

## System Architecture

```mermaid
flowchart LR
    Cam["USB / MJPEG Camera"] --> Enhance["Dark-Frame Enhance\n(Gamma LUT + CLAHE)"]
    Enhance --> ML["YOLO26n Detector\n(PyTorch / ONNX / NCNN)"]
    Enhance --> CV["Classical OpenCV\n(LAB / Morph / Contours)"]
    ML --> Pose["Grasp & Axis Estimation\n(Cross-Section Waist / Lane Tracking)"]
    CV --> Pose
    Pose --> Gate["StabilityBuffer\n(Median Pos + Circular Axial Mean)"]
    Gate --> Calib["Homography Transform\n(Pixel <-> Robot mm)"]
    Calib --> IK["Analytical 5-DOF IK\n(Pitch Sweep + Reach Clamp)"]
    IK --> Traj["Trajectory Planner\n(Quintic S-Curve + Linear-Z)"]
    Traj --> Arm["Hiwonder Arm Controller\n(USB / Serial / HTTP / Dry-Run)"]
    ML --> Servo["Visual Servo Controller\n(Dynamic ID2 Roll + Hysteresis)"]
    Servo --> Worker["Async ArmWorker\n(Gen-ID Cancellation)"]
    Worker --> Arm
```

---

## Repository Structure

```text
arm-train/
├── src/arm_train/            # Core robotics, CV, kinematics & pick-and-place library
│   ├── config.py             # Typed dataclass configuration & JSON loader
│   ├── camera.py             # V4L2/OpenCV VideoCapture + optional undistortion
│   ├── detector.py           # OpenCV segmentation, contours, Hu moments & person detection
│   ├── grasp.py              # Cross-sectional parallel-jaw grasp waist optimizer
│   ├── calibration.py        # Chessboard intrinsics + planar homography (px <-> mm)
│   ├── kinematics.py         # Analytical 5-DOF IK/FK for xArm UNO / 1S
│   ├── armpi_fpv.py          # URDF-exact ArmPi-FPV IK, S-curve trajectories, gripper lane tracking & stall verify
│   ├── arm_control.py        # Hiwonder xArm driver (xarm_usb / xarm_serial / dry_run)
│   └── pipeline.py           # Multi-frame stability gating + integrated Stage 1–5 loop
├── pi_arm_vision/            # Dual-mode Pi 5 vision & closed-loop visual servoing app
│   ├── configs/              # Runtime config (arm_centering.json)
│   ├── src/pi_arm_vision/    # VisualServoController, ArmWorker, HttpArmClient, HTTP dashboard
│   ├── scripts/              # Pi 5 runner + laptop MJPEG camera offload server
│   └── tests/                # Unit tests for visual servoing & controller safety
├── yolo26n-tools/            # Custom YOLO26n ML training, evaluation & edge deployment pipeline
│   ├── configs/              # Training configs (15-class tools & Pliers-only)
│   ├── src/tools_det/        # Dataset prep, ABC integration, train, eval, export, ORT/NCNN, self-annotation
│   ├── scripts/              # End-to-end CLI scripts (prepare, train, eval, export, stream, self-annotate)
│   ├── notebooks/            # Training notebook
│   ├── reports/              # Metrics JSON, confusion matrices, PR/F1 curves & RESULTS_REPORT.md
│   └── tests/                # Dataset, streaming, self-annotation & pipeline tests
├── hand_control/             # Webcam hand-gesture teleoperation subproject (HSV + convexity defects)
├── config/                   # System JSON configs (default_config.json, armpi_fpv_pick.json)
├── scripts/                  # Stage-by-stage CLIs (stage1–5, run_pick_place.py, pick_plier.py)
├── docs/                     # Design plans & architecture review notes
├── tests/                    # Root unit & integration tests (kinematics, IK/FK, grasp, calibration, pipeline)
└── pi_check.sh               # On-device Pi 5 environment, device & offline test verification script
```

> **Note on large artifacts:** Trained weights (`*.pt`, `*.onnx`, `*_ncnn_model/`), datasets (`data/`), training runs (`runs/`), live capture videos (`*.mp4`, `*.jsonl`), and prebuilt ARM wheels (`pi_wheels/`) are excluded via `.gitignore` so the repository stays lightweight on GitHub.

---

## Computer Science, Robotics & Machine Learning Highlights

### 1. Analytical Inverse & Forward Kinematics (`src/arm_train/kinematics.py`, `src/arm_train/armpi_fpv.py`)
- **Closed-Form 5-DOF IK & FK (xArm UNO / 1S):** Exact geometric inverse kinematics converting Cartesian `(x, y, z)` targets, approach pitch, and tool grasp angle into joint angles `(base_yaw, shoulder, elbow, wrist_pitch, wrist_roll)` and validated Hiwonder bus-servo pulse units (`0–1000`).
- **URDF-Exact ArmPi-FPV Kinematics:** Uses the physical link lengths from Hiwonder's ArmPi-FPV URDF (`base = 64.605 mm`, `L1 = 100.480 mm`, `L2 = 94.714 mm`, `wrist_to_tip = 163.310 mm`) with joint pulse-to-degree maps (`1000 / 240°`) and soft joint limits.
- **Multi-Branch & Pitch-Sweep IK Solver:** Evaluates both **elbow-up** and **elbow-down** planar solutions as well as **normal/reversed base-yaw branches** across a configurable pitch range radiating outward from the target pitch, choosing the valid solution with minimum total servo pulse delta (`SearchKinematicsSolutionsNode` style).
- **Workspace Safety Clamping:** `clamp_target_within_reach` projects far targets onto the `175 mm` straight-down reach envelope so the solver never settles for shallow "skim" angles.

### 2. Trajectory Planning & Closed-Loop Hardware Control (`src/arm_train/armpi_fpv.py`)
- **Minimum-Jerk Quintic S-Curve Interpolation:** Smooths joint-space motion using the fifth-order polynomial:
  $$s(u) = 10u^3 - 15u^4 + 6u^5, \quad u \in [0, 1]$$
  with overlapping intermediate command durations (`1.35 * step_ms`) so LX-16A bus servos blend velocities without stopping between waypoints.
- **Cartesian Linear-Z Interpolation:** Chains IK waypoints along a straight vertical descent/lift path `(x, y, z_start -> z_end)` for collision-free grasping.
- **Stall-Based Grip Verification:** Uses LX-16A encoder readback (`verify_pliers_picked`) to distinguish holding a tool handle from closing empty on air or remaining stuck open.
- **Pick-and-Handover State Machine:** Coordinates tool pickup, safe carry retract, forward handover pose (`HANDOVER_POSE_PULSES`), and person-presence verification.

### 3. Machine Learning & Edge Deployment (`yolo26n-tools/`)
Strictly object-detection pipeline using **YOLO26n** (`121` fused layers, `2,393,137` parameters, `5.4` GFLOPs) trained locally on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`640x640`, cosine LR, HSV/rotation/scale/flip/mosaic augmentations).

- **Datasets (MIT License):**
  - [`akameswa/tool-safety-dataset`](https://huggingface.co/datasets/akameswa/tool-safety-dataset) — 15 hand-tool classes (`7,458` raw rows → `6,655` clean unique images after dropping non-tool classes, clamping out-of-bounds boxes, and deduplicating).
  - [`ABC-iRobotics/Hand_Tools`](https://huggingface.co/datasets/) — RGB hand-tools integrated for real-world `Pliers` generalization.
- **Data Hygiene & Leakage Prevention:**
  - Exact **SHA-256** deduplication + **128-bit perceptual dHash** near-duplicate removal (`Hamming <= 8`) **before** splitting.
  - Stratified **70 : 20 : 10** train / val / test split (`4,657 / 1,331 / 667` images for the 15-class dataset).
- **Held-Out Test Results:**

| Model | Classes | mAP@50 | mAP@50-95 | Precision | Recall | Report |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `yolo26n_tools_best` | 15 hand tools | **0.9846** | **0.7824** | 0.9798 | 0.9619 | [eval_metrics.json](yolo26n-tools/reports/eval_metrics.json) |
| `yolo26n_pliers_best` | `Pliers` (360° + blur + hard negatives) | **0.9856** | **0.6946** | 0.9814 | 0.9618 | [eval_metrics.json](yolo26n-tools/reports/pliers_only/eval_metrics.json) |
| `yolo26n_pliers_real_best` | `Pliers` (real-world fine-tuned) | **0.9830** | **0.7170** | 0.9664 | 0.9745 | [eval_metrics.json](yolo26n-tools/reports/pliers_real/eval_metrics.json) |

- **Deployment Export & Separated Latency Benchmarks (`imgsz=640`, 100 runs, 10 warmup):**

| Runtime & Device | Decode (ms) | Preprocess (ms) | Inference (ms) | p95 (ms) | Postprocess (ms) | Total (ms) | End-to-End FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch GPU** (`RTX 4050`) | 1.036 | 0.318 | **3.054** | 3.277 | 0.412 | 3.784 | **264.27** |
| **ONNX Runtime CPU** (`i5-14450HX`) | 1.029 | 1.204 | **13.211** | 14.524 | 0.603 | 15.018 | **66.59** |
| **PyTorch CPU** (`i5-14450HX`) | 1.078 | 0.457 | **27.464** | 28.460 | 0.456 | 28.377 | **35.24** |
| **NCNN CPU** (`i5-14450HX`) | 1.002 | 0.546 | **36.137** | 50.343 | 0.731 | 37.415 | **26.73** |

- **Self-Annotation & Active Fine-Tuning Pipeline (`self_annotate.py`):**
  Extracts sharp, temporally diverse frames from live camera video (Laplacian variance gating + bucket selection), generates pseudo-labels using **test-time augmentation (TTA)** with dark-frame fallback, writes a visual review manifest (`reports/pliers_self_annotated/`), and supports holdout-gated promotion to `.pt` / `.onnx` / NCNN.
- **Standalone Edge Inference (`ort_infer.py`):** Zero-Ultralytics runtime supporting **ONNX Runtime**, **NCNN**, and **OpenCV DNN** fallback, tuned for Pi 5 thermal/power constraints (`intra_op_num_threads=2`, spinning disabled, pre-allocated letterbox canvas).

### 4. Classical Computer Vision & Computational Geometry (`src/arm_train/`)
- **Segmentation:** Background subtraction in CIELAB space, automatic blackhat/tophat illumination normalization + Lab chroma distance, Otsu and Gaussian adaptive thresholding, elliptical morphological close/open cleanup.
- **Shape Analysis & Orientation:** External contours, convex hull, solidity, `minAreaRect`, central image moments (`μ₂₀, μ₀₂, μ₁₁`) for major-axis angle in `[-90°, 90°)`, and **Hu-moment template matching** (`cv2.matchShapes` `CONTOURS_MATCH_I3`).
- **Cross-Sectional Grasp Planning (`grasp.py`):** Sweeps perpendicular scanlines along the tool's major axis, segments contiguous foreground runs, validates widths against physical jaw limits (`mm`), and minimizes a composite cost combining connectivity penalty, centroid balance, and handle-width preference.
- **Camera Calibration & Planar Homography (`calibration.py`):** Chessboard intrinsic calibration with sub-pixel corner refinement (`cornerSubPix`) and bidirectional 2D projective homography (`cv2.findHomography` / optional **RANSAC**), plus local isotropic `mm/px` scale estimation and undirected axis-angle transformation.
- **Gripper-Tip Lane Tracking (`armpi_fpv.py`):** Projects expected jaw tip positions from live servo pulses (`ID1`, `ID2`) and visually locks onto dark rubber pads / bright pivot screws to align targets directly inside the physical gripper corridor.
- **Person Detection:** Uses COCO **YOLO26n ONNX** (`class 0 = person`) when weights are present, with automatic OpenCV Haar cascade fallback for hand-over safety checks.

### 5. Closed-Loop Visual Servoing & Systems Engineering (`pi_arm_vision/`)
- **Dynamic Roll Compensation:** Rotates normalized image-plane tracking error `(e_x, e_y)` by both static camera mount roll and live `ID 2` wrist-roll servo offset.
- **Hysteresis Deadband Control:** Prevents hunting/oscillation with separate enter (`±5%`) and exit (`±9%`) deadbands, target-jump rejection, proportional step clamping, rate limiting, and joint-limit guards.
- **Concurrent Architecture:**
  - Dedicated latest-frame MJPEG capture thread (`tools_det/stream.py`) eliminating stale HTTP buffer lag.
  - Background `ArmWorker` thread owning all blocking HTTP I/O off the detection loop, with **generation-based cancellation** and position settle tracking.
  - Zero-dependency `ThreadingHTTPServer` web dashboard (`/`, `/video_feed`, `/snapshot.jpg`, `/detections`, `/control/mode`, `/control/home`) with live toggle between `detect` and `center` modes.
- **Signal Filtering & Stability:**
  - `StabilityBuffer`: requires consecutive agreeing frames before commanding a pick, outputting the **median** Cartesian position and **circular mean** for 180°-symmetric axial angles (`0.5 * atan2(Σ sin 2θ, Σ cos 2θ)`).
  - `BoxSmoother`: IoU-matched rolling-mean temporal box smoothing.
  - `enhance_dark_frame`: fast strided luma check (`frame[::4, ::4].mean()`) skipping LAB/CLAHE/gamma LUT when frames are already well-lit.

### 6. Hand Gesture Teleoperation (`hand_control/`)
- Standalone webcam controller using HSV skin-color segmentation, morphological denoising, convex hull + convexity defects finger counting, and gesture-to-servo mapping (`dry-run` and live HTTP modes).

---

## Setup & Usage

### Install Root Package
```bash
python3 -m pip install -r requirements.txt
# Or editable install with dev tools:
python3 -m pip install -e ".[dev]"
```

### Stage-by-Stage Verification (Classical CV + xArm)
```bash
# Stage 1 & 2 — Segmentation, contours, orientation
python3 scripts/stage1_detect.py --device /dev/video2 --show

# Stage 3 — Geometric grasp estimation
python3 scripts/stage3_grasp.py --device /dev/video2 --show

# Stage 4 — Chessboard intrinsics & tabletop homography
python3 scripts/stage4_calibrate.py --device /dev/video2 --chessboard --cols 7 --rows 5 --square-mm 25
python3 scripts/stage4_calibrate.py --device /dev/video2

# Stage 5 — Arm motion & pick-and-place (dry-run first)
python3 scripts/stage5_pick_place.py --backend dry_run --pick-x 20 --pick-y 160 --angle 15

# Integrated pipeline (Stages 1–5)
python3 scripts/run_pick_place.py --device /dev/video2 --backend dry_run --show
```

### Subprojects
- **ML Training, Evaluation & Export:** See [yolo26n-tools/README.md](yolo26n-tools/README.md) and [RESULTS_REPORT.md](yolo26n-tools/reports/RESULTS_REPORT.md).
- **Pi 5 Dual-Mode Vision & Visual Servoing:** See [pi_arm_vision/README.md](pi_arm_vision/README.md).
- **Laptop Webcam Hand-Gesture Control:** See [hand_control/README.md](hand_control/README.md).
- **Architecture & Field Review Notes:** See [docs/architecture_review_notes.md](docs/architecture_review_notes.md).

---

## Automated Tests

```bash
# Core robotics, IK/FK, grasp, calibration, pipeline tests
pytest

# Pi 5 visual servoing & controller tests
pytest pi_arm_vision/tests

# YOLO26n dataset, streaming, self-annotation & pipeline tests
pytest yolo26n-tools/tests

# On-device Raspberry Pi 5 verification (imports, devices, armpi-web, offline tests)
./pi_check.sh
```
