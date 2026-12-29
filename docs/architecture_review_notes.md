# Request for Code & Architecture Suggestions (from Claude)

This document summarizes the current implementation, hardware constraints, recent optimizations, and open engineering questions for our **Raspberry Pi 5 + Hiwonder xArm Pliers Detection & Visual Centering** project (`arm-train`).

We would like your concrete review and suggestions on **code quality, Pi 5 CPU/power load reduction (without hurting detection performance), visual servoing stability, and our self-annotation fine-tuning pipeline**.

---

## 1. Hardware & Operational Scenario

- **Compute & Arm:** Raspberry Pi 5 (`arm@arm.local`, Python 3.13, 64-bit) controlling a 6-DOF Hiwonder xArm (`ID 1` gripper, `ID 2` wrist roll, `ID 3` wrist pitch, `ID 4` elbow, `ID 5` shoulder, `ID 6` base yaw; pulse range `0–1000`).
- **Camera Mount:** USB camera mounted on **servo ID 2** (wrist roll).
- **Existing Arm Service:** `armpi-web.service` runs on port `8080` (`lx_bridge/web_app.py`), owns the servo serial bus (`/dev/ttyAMA0`) and typically holds `/dev/video0`, exposing `GET /video_feed`, `GET /api/status`, `POST /api/move`, and `POST /api/home`.
- **Two Required Operating Modes:**
  1. **Detection Only (`--mode detect`):** Pi 5 + camera runs YOLO26n Pliers detection and streams annotated MJPEG + JSON telemetry on port `8090` with **zero servo movement**.
  2. **Arm Centering (`--mode center`):** Closed-loop visual servoing drives **ID 6 (pan)** and **ID 3 (tilt)** via `armpi-web` to center detected `Pliers` in the camera frame. Both modes can be toggled live from the browser UI (`/`).

### Observed Field Issues So Far
1. **Pi 5 Under-Voltage & Dropouts (`vcgencmd get_throttled -> 0x50000`):**
   - When running USB camera + 4-thread ONNX inference (`640x640`), the Pi 5 browned out / dropped off Wi-Fi.
   - Even when offloading USB camera power to a laptop (`laptop_cam_stream.py` streaming `/dev/video2` on `:8091` to the Pi over Wi-Fi), the Pi still reported `0x50000` (under-voltage occurred) on boot/load, so minimizing peak CPU spikes and spin-waiting on the Pi 5 is critical.
2. **Inference Speed vs. Control Rate:**
   - With `--threads 2` and ONNX Runtime CPUExecutionProvider at `imgsz=640`, Pi 5 inference currently runs around **153–195 ms (~5.1–6.5 FPS)**.
3. **Camera Contention:**
   - Because `armpi-web.service` often holds `/dev/video0`, `run_pi_vision.py` and `pi_stream_server.py` fall back to decoding the HTTP MJPEG stream at `http://127.0.0.1:8080/video_feed`.
4. **Fine-Tuning Pipeline Still In Progress:**
   - We built an automated pipeline (`record_self_annotate_finetune.py`) to record a 15s clip from the live camera, extract sharp diverse frames, self-annotate them with TTA + dark-frame fallback, fine-tune `yolo26n_pliers_real_best.pt`, and export ONNX + NCNN. The resulting weights have not yet been field-tested in closed-loop `--mode center` on the physical arm.

---

## 2. Current Code Structure & Key Files

### A. Dual-Mode Vision & Arm Centering (`pi_arm_vision/`)
- [`pi_arm_vision/configs/arm_centering.json`](pi_arm_vision/configs/arm_centering.json) — Default runtime config:
  - `imgsz: 640`, `threads: 2`, `max_fps: 6.0`, `conf: 0.25`, `smooth_window: 6`, `jpeg_quality: 75`
  - Centering: `pan_servo_id: 6`, `tilt_servo_id: 3`, `camera_mount_servo_id: 2`, `camera_roll_deg: 0.0`, `pan_sign: -1`, `tilt_sign: -1`, `kp_pan: 35.0`, `kp_tilt: 30.0`, `max_step: 25`, `deadband_x: 0.06`, `deadband_y: 0.06`, `move_duration_ms: 160`, `min_interval_s: 0.09`, `lost_timeout_s: 0.6`, `pan_limits: [100, 900]`, `tilt_limits: [150, 850]`.
- [`pi_arm_vision/src/pi_arm_vision/centering.py`](pi_arm_vision/src/pi_arm_vision/centering.py) — `VisualServoController`:
  - Picks target closest to previous target center (or highest confidence).
  - Computes normalized center error `(raw_ex, raw_ey)` in `[-1, 1]`, rotates by `camera_roll_deg`, checks deadband `0.06`.
  - Proportional-only step: `d_pan = clamp(round(pan_sign * kp_pan * ex), -max_step, max_step)` added to `current_positions[pan_id]`.
- [`pi_arm_vision/src/pi_arm_vision/arm_client.py`](pi_arm_vision/src/pi_arm_vision/arm_client.py) — `HttpArmClient`:
  - `get_positions()` calls `GET /api/status` (timeout `0.6s`).
  - `move_many()` loops sequentially over targets calling `POST /api/move` for each servo.
- [`pi_arm_vision/scripts/run_pi_vision.py`](pi_arm_vision/scripts/run_pi_vision.py) — Single main loop:
  - Captures frame -> `enhance_dark_frame()` -> `OnnxYoloDetector.predict()` -> `BoxSmoother.update()`.
  - Polls `arm.get_positions()` every `1.5s` when in `center` mode; sends `arm.move_many()` synchronously in the main loop when `commands` is non-empty.
  - Skips `draw_detections`, `draw_centering_hud`, and `cv2.imencode(".jpg", ...)` when `state.has_subscribers()` is `False` (refreshing snapshot every `1.0s`).
  - Sleeps `target_period - elapsed` to cap loop at `max_fps`.
- [`pi_arm_vision/src/pi_arm_vision/web.py`](pi_arm_vision/src/pi_arm_vision/web.py) — `ThreadingHTTPServer` serving `/`, `/video_feed` (MJPEG), `/snapshot.jpg`, `/detections`, `/control/mode`, `/control/home`.
- [`pi_arm_vision/scripts/laptop_cam_stream.py`](pi_arm_vision/scripts/laptop_cam_stream.py) — Helper MJPEG server on laptop (`/dev/video2` -> `:8091`) when Pi USB power is insufficient.

### B. Detection, ONNX Runtime & Self-Annotation (`yolo26n-tools/`)
- [`yolo26n-tools/src/tools_det/ort_infer.py`](yolo26n-tools/src/tools_det/ort_infer.py) — `OnnxYoloDetector`:
  - Uses `onnxruntime.InferenceSession` with `CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra_op_num_threads=2`, `inter_op_num_threads=1`, `session.intra_op.allow_spinning=0`, `session.inter_op.allow_spinning=0` (or `cv2.dnn` fallback).
  - Pre-allocates letterbox canvas (`self._canvas`), decodes `(1, 4+nc, N)` output, runs `cv2.dnn.NMSBoxes`.
- [`yolo26n-tools/src/tools_det/infer.py`](yolo26n-tools/src/tools_det/infer.py) — `BoxSmoother` & `enhance_dark_frame`:
  - `BoxSmoother`: IoU-matched rolling mean over `window_size=6`, `max_missed=2`, `iou_threshold=0.30`.
  - `enhance_dark_frame`: strided luma pre-check (`frame[::4, ::4].mean() >= 120.0` skips `BGR2Lab`), cached `_gamma_lut(0.65)` and `_get_clahe(2.5)`.
- [`yolo26n-tools/scripts/pi_stream_server.py`](yolo26n-tools/scripts/pi_stream_server.py) — Standalone detection-only Pi 5 server (`yolo26n-tools/src/tools_det/stream.py`).
- [`yolo26n-tools/src/tools_det/self_annotate.py`](yolo26n-tools/src/tools_det/self_annotate.py) & [`yolo26n-tools/scripts/record_self_annotate_finetune.py`](yolo26n-tools/scripts/record_self_annotate_finetune.py):
  - Records video clip -> `extract_diverse_frames` (temporal buckets, selects highest Laplacian variance >= 20.0, up to 45 frames) -> `self_annotate_frames` (Ultralytics `augment=True` TTA + dark-frame fallback at `conf=0.42`) -> `merge_webcam_samples(..., val_fraction=0.20, train_repeat=6)` -> fine-tunes 15 epochs -> overwrites `weights/yolo26n_pliers_real_best.pt` and exports `.onnx` + NCNN.
- **Weights present in `yolo26n-tools/weights/`:** `.pt`, `.onnx` (`~9.7 MB`), and `_ncnn_model/` directories for `yolo26n_tools_best`, `yolo26n_pliers_best`, and `yolo26n_pliers_real_best`.

### C. Kinematics & Pick-and-Place (`src/arm_train/`)
- Contains `arm_control.py`, `calibration.py`, `camera.py`, `config.py`, `detector.py`, `grasp.py`, `kinematics.py`, `pipeline.py` (35 unit tests pass locally and on Pi 5).

---

## 3. Specific Questions Where We Want Your Suggestions

### 1. Reducing Pi 5 CPU/Power Load Without Losing Detection Quality
- **ONNX vs. NCNN vs. Quantized INT8:** We already export `yolo26n_pliers_real_best_ncnn_model/`, yet `pi_stream_server.py` and `run_pi_vision.py` still run FP32 ONNX via `onnxruntime`. On Pi 5 (Cortex-A76), would switching to NCNN FP16/BF16 or INT8 ONNX noticeably reduce inference latency and current draw (`0x50000` under-voltage) without hurting `Pliers` recall?
- **Input Resolution & Adaptive Inference:** At `imgsz=640`, inference takes ~155–195 ms. Should we test `imgsz=416` or `320`, or use **motion/ROI gating** (e.g., run full-frame YOLO at 2 Hz when idle/detecting, and switch to higher rate or cropped ROI around the last box during active centering)?
- **Camera Decode Overhead:** When reading `http://127.0.0.1:8080/video_feed` (MJPEG from `armpi-web`), `cv2.VideoCapture` decodes every frame in the main loop. Can stale frames queue up inside OpenCV's HTTP MJPEG buffer, causing ~500 ms+ lag? Should we move frame grabbing to a dedicated latest-frame reader thread so inference always runs on the freshest frame?
- **Zero-Copy / Preprocessing Micro-Optimizations:** In `ort_infer.py`, `cv2.dnn.blobFromImage` allocates a new `(1, 3, 640, 640)` float32 array every frame, and `run_pi_vision.py` copies frames for HUD drawing. Are there cleaner buffer-reuse patterns worth adopting?

### 2. Visual Servoing & Centering Loop (`centering.py` + `run_pi_vision.py`)
- **Latency + Smoothing Oscillation Risk:**
  - `BoxSmoother(window_size=6)` averages the last 6 boxes. At ~5–6 FPS, a 6-frame mean adds ~0.5 seconds of phase lag to the target center! Combined with `160 ms` servo moves and `min_interval_s = 0.09`, will `BoxSmoother` cause the arm to overshoot and hunt around the center?
  - Should `centering.py` use the **raw (or short EMA / 2-frame) box** for servo control while keeping `window_size=6` only for HUD display?
- **Stale `cached_positions` & Asynchronous Arm Calls:**
  - Right now, `run_pi_vision.py` polls `arm.get_positions()` every `1.5s`, and `arm.move_many()` executes **synchronously** inside the inference loop (making up to 2 blocking HTTP calls of up to `0.6s` timeout each).
  - If `move_many` fails or lags, it stalls detection/streaming. Should servo commands run in a separate worker thread or use a single batched endpoint on `armpi-web`, and should `cached_positions` track **commanded positions** between polls?
- **Control Law Improvements:**
  - Currently it is pure proportional (`P`) control (`kp_pan=35`, `kp_tilt=30`, `max_step=25`). Would adding a derivative damping term (`D`), adaptive step scaling based on `infer_dt`, or hysteresis (enter deadband at `0.05`, exit at `0.09`) meaningfully improve stability?
- **ID 2 Mount Kinematics:**
  - Currently `camera_roll_deg` is a static config angle. What happens if `ID 2` (wrist roll) itself is moved away from `500` (neutral), or if `ID 3` (wrist pitch) hits `[150, 850]` limits? Should `VisualServoController` read `ID 2` from `current_positions` to dynamically compute `camera_roll_deg`, and optionally spill excess tilt into shoulder/elbow (`ID 5` / `ID 4`)?

### 3. Self-Annotation & Fine-Tuning Pipeline (`self_annotate.py` / `record_self_annotate_finetune.py`)
- **Confirmation Bias / Model Drift:**
  - `self_annotate_frames` runs the existing model with `augment=True` (`conf=0.42`) and immediately merges those pseudo-labels (`train_repeat=6`) back into the dataset, then overwrites `weights/yolo26n_pliers_real_best.pt` in place.
  - What safeguards should we add (e.g., keeping a versioned backup before overwriting, evaluating on a fixed human-labeled holdout set before promoting the new `.pt`/`.onnx`, deduplicating near-identical frames by SSIM/histogram in addition to Laplacian sharpness, or flagging low-margin boxes `[0.30, 0.50]` for quick human review)?
- **Domain Match (Laptop vs. Pi/Arm Camera):**
  - When recording from `http://10.14.23.126:8080/video_feed` vs `/dev/video2`, are there aspect-ratio, exposure, or MJPEG compression artifacts we should replicate during training augmentation?

### 4. Code Hygiene & Reliability
- Notice `pi_stream_server.py` (in `yolo26n-tools`) and `run_pi_vision.py` (in `pi_arm_vision`) duplicate `_open_camera_with_fallback`, `infer_hist` / HUD overlay, and MJPEG server boilerplate (`stream.py` vs `web.py`). Would you consolidate them or keep `yolo26n-tools` strictly decoupled from arm control?
- Any race conditions or edge cases you spot in `DualModeState` (`web.py`), `BoxSmoother` (`infer.py`), or `VisualServoController` (`centering.py`)?

---

## 4. What Would Help Us Most in Your Reply
Please prioritize:
1. **Top 3–5 concrete changes** ranked by impact on **(a) Pi 5 stability/CPU load** and **(b) smooth, non-oscillating arm centering**.
2. **Exact code-level diffs or patterns** for the highest-impact fixes (especially latest-frame capture threading, centering controller lag/state handling, and Pi 5 inference optimization).
3. Any **red flags** in the current architecture before we test live closed-loop `--mode center` on the physical Hiwonder xArm.
