# pi_arm_vision

Dual-mode **Raspberry Pi 5** camera + **YOLO26n** `Pliers` detection and closed-loop visual servoing controller for a **Hiwonder xArm** (`armpi-web` on port `8080`) with the camera mounted on wrist-roll servo **ID 2**.

## Modes (Switchable at Startup or Live in Browser)
1. **Detection Only (`--mode detect`):**
   - Runs YOLO26n ONNX inference (`yolo26n_pliers_real_best.onnx`) with dark-frame enhancement and temporal smoothing.
   - Streams annotated MJPEG + JSON telemetry on `http://<PI_IP>:8090/` with **zero servo movement**.
2. **Arm Centering (`--mode center`):**
   - Closed-loop visual servoing drives **Base Yaw (`ID 6`)** for pan and **Wrist Pitch (`ID 3`)** for tilt via `http://127.0.0.1:8080/api/move`.

## Control & Systems Architecture
- **Dynamic Roll Compensation (`centering.py`):** Rotates normalized image error `(e_x, e_y)` by static `camera_roll_deg` plus live `ID 2` wrist-roll offset, refusing commands if `ID 2` deviates past `max_id2_deviation`.
- **Hysteresis Deadband & Safety Guards:** Separate enter (`±5%`) / exit (`±9%`) deadbands prevent hunting; includes target-jump rejection, lost-target timeout, rate limiting, proportional step clamping, and joint limit guards.
- **Non-Blocking Concurrency (`arm_worker.py`):** Offloads all HTTP arm I/O to a background thread with **generation-based cancellation** and settle tracking so network jitter never stalls inference or streaming.
- **Zero-Dependency Dashboard (`web.py`):** `ThreadingHTTPServer` serving `/`, `/video_feed`, `/snapshot.jpg`, `/detections`, `/control/mode`, and `/control/home`.

## Usage

### Install & Test
```bash
pip install -e .
pytest tests
```

### Run
```bash
# Live runner (configured via configs/arm_centering.json)
python3 scripts/run_pi_vision.py --config configs/arm_centering.json --mode detect

# Optional: offload USB camera capture from laptop to Pi over Wi-Fi
python3 scripts/laptop_cam_stream.py --device /dev/video2 --port 8091

# Watch Pi stream from laptop
python3 ../yolo26n-tools/scripts/watch_pi_stream.py --url http://<PI_IP>:8090/video_feed
```
