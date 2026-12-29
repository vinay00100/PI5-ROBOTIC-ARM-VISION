#!/usr/bin/env python3
"""Dual-mode Raspberry Pi 5 Pliers detector + ID2-camera arm centering server."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
YOLO_ROOT = WORKSPACE_ROOT / "yolo26n-tools"
PYLIBS = YOLO_ROOT / "pylibs"
if PYLIBS.is_dir():
    sys.path.insert(0, str(PYLIBS))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(YOLO_ROOT / "src"))

from pi_arm_vision.arm_client import DryRunArmClient, HttpArmClient  # noqa: E402
from pi_arm_vision.arm_worker import ArmWorker  # noqa: E402
from pi_arm_vision.centering import (  # noqa: E402
    CenteringConfig,
    VisualServoController,
    draw_centering_hud,
)
from pi_arm_vision.web import DualModeState, create_dual_mode_server  # noqa: E402
from tools_det.infer import (  # noqa: E402
    BoxSmoother,
    draw_detections,
    enhance_dark_frame,
)
from tools_det.ort_infer import create_pi_detector  # noqa: E402
from tools_det.stream import LatestFrameReader  # noqa: E402


def load_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None or not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def build_centering_config(cfg: dict[str, Any], args: argparse.Namespace) -> CenteringConfig:
    c = dict(cfg.get("centering", {}))
    if args.pan_sign is not None:
        c["pan_sign"] = args.pan_sign
    if args.tilt_sign is not None:
        c["tilt_sign"] = args.tilt_sign
    if args.cam_roll_deg is not None:
        c["camera_roll_deg"] = args.cam_roll_deg
    if args.max_step is not None:
        c["max_step"] = args.max_step
    if "pan_limits" in c:
        c["pan_limits"] = tuple(c["pan_limits"])
    if "tilt_limits" in c:
        c["tilt_limits"] = tuple(c["tilt_limits"])
    return CenteringConfig(**c)


def _to_det_dicts(boxes: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "class_id": b.class_id,
            "class_name": b.class_name,
            "confidence": round(b.confidence, 4),
            "bbox": [round(v, 1) for v in b.xyxy],
        }
        for b in boxes
    ]


def main() -> int:
    cv2.setNumThreads(1)

    default_cfg = PROJECT_ROOT / "configs" / "arm_centering.json"
    default_weights = YOLO_ROOT / "weights" / "yolo26n_pliers_real_best.onnx"

    parser = argparse.ArgumentParser(
        description="Dual-mode Pi 5 YOLO26n Pliers detection & ID2-camera arm centering"
    )
    parser.add_argument("--config", type=Path, default=default_cfg)
    parser.add_argument("--mode", choices=("detect", "center"), default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--backend", choices=("auto", "onnx", "ncnn"), default="auto")
    parser.add_argument("--source", default=None)
    parser.add_argument("--fallback-url", default=None)
    parser.add_argument("--arm-url", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--control-token", default=os.environ.get("PI_VISION_TOKEN"))
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-fps", type=float, default=None, help="Override FPS for both modes")
    parser.add_argument("--detect-max-fps", type=float, default=None)
    parser.add_argument("--center-max-fps", type=float, default=None)
    parser.add_argument("--smooth-window", type=int, default=None)
    parser.add_argument("--jpeg-quality", type=int, default=None)
    parser.add_argument("--settle-s", type=float, default=None)
    parser.add_argument("--max-frame-age-s", type=float, default=None)
    parser.add_argument("--pan-sign", type=int, choices=(-1, 1), default=None)
    parser.add_argument("--tilt-sign", type=int, choices=(-1, 1), default=None)
    parser.add_argument("--cam-roll-deg", type=float, default=None)
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--no-enhance-dark", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Simulate arm moves in memory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mode = args.mode or cfg.get("mode", "detect")
    weights = args.weights or str(default_weights)
    source = args.source or str(cfg.get("source", "0"))
    fallback_url = args.fallback_url or cfg.get("fallback_url", "http://127.0.0.1:8080/video_feed")
    arm_url = args.arm_url or cfg.get("arm_url", "http://127.0.0.1:8080")
    host = args.host or cfg.get("host", "0.0.0.0")
    port = args.port or int(cfg.get("port", 8090))
    conf = args.conf if args.conf is not None else float(cfg.get("conf", 0.25))
    imgsz = args.imgsz or int(cfg.get("imgsz", 640))
    threads = args.threads or int(cfg.get("threads", 2))
    detect_fps = (
        args.max_fps
        if args.max_fps is not None
        else (
            args.detect_max_fps
            if args.detect_max_fps is not None
            else float(cfg.get("detect_max_fps", 2.0))
        )
    )
    center_fps = (
        args.max_fps
        if args.max_fps is not None
        else (
            args.center_max_fps
            if args.center_max_fps is not None
            else float(cfg.get("center_max_fps", cfg.get("max_fps", 6.0)))
        )
    )
    smooth_window = args.smooth_window or int(cfg.get("smooth_window", 6))
    jpeg_quality = args.jpeg_quality or int(cfg.get("jpeg_quality", 75))
    settle_s = args.settle_s if args.settle_s is not None else float(cfg.get("settle_s", 0.20))
    max_frame_age_s = (
        args.max_frame_age_s
        if args.max_frame_age_s is not None
        else float(cfg.get("max_frame_age_s", 0.50))
    )

    centering_cfg = build_centering_config(cfg, args)
    controller = VisualServoController(centering_cfg, mode=mode)
    arm = DryRunArmClient() if args.dry_run else HttpArmClient(base_url=arm_url)
    worker = ArmWorker(arm=arm, move_duration_ms=centering_cfg.move_duration_ms)
    worker.start()

    detector = create_pi_detector(
        weights_path=weights,
        backend=args.backend,
        class_names={0: "Pliers"},
        imgsz=imgsz,
        conf_thresh=conf,
        threads=threads,
    )

    state = DualModeState(mode=mode)
    smoother = BoxSmoother(
        window_size=smooth_window,
        max_missed=5,
        iou_threshold=0.28,
        min_hits=3,
        acquire_conf=max(conf, 0.42),
        deadzone_px=4.0,
        ema_alpha=0.28,
        max_area_frac=0.45,
    )
    ctrl_lock = threading.Lock()
    prev_mode = mode

    if mode == "center":
        worker.refresh_positions()

    def _on_mode_change(new_mode: str) -> None:
        if new_mode == "detect":
            worker.cancel()
        with ctrl_lock:
            controller.set_mode(new_mode)
            smoother.reset()
        if new_mode == "center":
            threading.Thread(target=worker.refresh_positions, daemon=True).start()

    def _on_home() -> None:
        state.set_mode("detect")
        with ctrl_lock:
            controller.set_mode("detect")
            smoother.reset()
        ok_home = worker.home_safe(duration_ms=1000)
        state.set_arm_status(ok_home, failed=not ok_home)

    server = create_dual_mode_server(
        state=state,
        host=host,
        port=port,
        on_mode_change=_on_mode_change,
        on_home=_on_home,
        control_token=args.control_token,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()

    if host == "0.0.0.0" and not args.control_token:
        print(
            "[WARNING] Bound to 0.0.0.0 without --control-token: /control/mode and /control/home "
            "are unauthenticated on this LAN. Keep port 8090 off untrusted networks.",
            flush=True,
        )
    print(
        f"[pi_arm_vision] mode={mode} | backend={detector.backend_name} | "
        f"stream=http://{host}:{port}/ | arm={arm_url}",
        flush=True,
    )

    reader = LatestFrameReader(source=source, fallback_url=fallback_url)
    reader.start()

    infer_hist: deque[float] = deque(maxlen=max(1, smooth_window * 2))
    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    last_seq = 0
    last_status_poll = 0.0
    last_jpg_ts = 0.0
    last_jpg_bytes = b""

    try:
        while True:
            t_loop = time.monotonic()
            item = reader.get(last_seq, timeout=1.0)
            if item is None:
                continue
            frame, last_seq, frame_stamp = item

            proc_frame, dark_boosted = (
                enhance_dark_frame(frame)
                if not args.no_enhance_dark
                else (frame, False)
            )
            raw_boxes, speed = detector.predict(proc_frame)
            raw_det_dicts = _to_det_dicts(raw_boxes)

            # Read worker state before mode so mode-switch cancel() races are impossible
            gen, worker_busy, worker_done_at, worker_failed, pos_valid, positions = (
                worker.snapshot()
            )
            active_mode = state.get_mode()

            if active_mode == "center" and (not pos_valid or worker_failed):
                if (time.monotonic() - last_status_poll) >= 1.5:
                    last_status_poll = time.monotonic()
                    if worker.refresh_positions():
                        gen, worker_busy, worker_done_at, worker_failed, pos_valid, positions = (
                            worker.snapshot()
                        )

            state.set_arm_status(worker.is_connected(), failed=worker_failed)

            now = time.monotonic()
            fresh = (now - frame_stamp) < max_frame_age_s
            settled = (not worker_busy) and (frame_stamp > worker_done_at + settle_s)
            allow_commands = (
                active_mode == "center"
                and fresh
                and settled
                and bool(raw_det_dicts)
                and pos_valid
                and not worker_failed
            )

            with ctrl_lock:
                if active_mode != prev_mode:
                    controller.set_mode(active_mode)
                    smoother.reset()
                    prev_mode = active_mode
                # HUD uses rolling-mean smoothing; servo control ALWAYS uses raw detections only
                hud_boxes = (
                    smoother.update(raw_boxes, frame_shape=proc_frame.shape[:2])
                    if smooth_window > 1
                    else raw_boxes
                )
                h, w = proc_frame.shape[:2]
                commands, tracking = controller.step(
                    raw_det_dicts,
                    (w, h),
                    positions,
                    now=now,
                    allow_commands=allow_commands,
                )

            if commands and allow_commands:
                worker.submit(commands, gen)

            inf_ms = float(speed["inference"])
            infer_hist.append(inf_ms)
            mean_inf = float(np.mean(infer_hist))
            mean_fps = 1000.0 / max(mean_inf, 0.1)

            need_jpg = (
                state.has_subscribers() or not last_jpg_bytes or (now - last_jpg_ts) >= 1.0
            )
            if need_jpg:
                vis = draw_detections(proc_frame, hud_boxes)
                vis = draw_centering_hud(
                    vis,
                    tracking,
                    deadband_x=centering_cfg.deadband_enter_x or centering_cfg.deadband_x,
                    deadband_y=centering_cfg.deadband_enter_y or centering_cfg.deadband_y,
                    positions=positions,
                )
                tag = "DARK-BOOST" if dark_boosted else "NORMAL"
                hud = f"Pi5 ({detector.backend_name}) | infer={mean_inf:.1f}ms ({mean_fps:.1f} FPS) | {tag}"
                cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                ok_jpg, buf = cv2.imencode(".jpg", vis, enc_params)
                if ok_jpg:
                    last_jpg_bytes = buf.tobytes()
                    last_jpg_ts = now

            if last_jpg_bytes:
                state.update(
                    jpeg_bytes=last_jpg_bytes,
                    detections=raw_det_dicts,
                    infer_ms=mean_inf,
                    fps=mean_fps,
                    tracking=tracking,
                )

            loop_fps = center_fps if active_mode == "center" else detect_fps
            target_period = (1.0 / loop_fps) if loop_fps > 0 else 0.0
            if target_period > 0.0:
                spare = target_period - (time.monotonic() - t_loop)
                if spare > 0.002:
                    time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        worker.cancel()
        worker.stop()
        reader.stop()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
