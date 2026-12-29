#!/usr/bin/env python3
"""Raspberry Pi 5 camera + YOLO26n Pliers detection + Wi-Fi MJPEG stream server."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYLIBS = ROOT / "pylibs"
if PYLIBS.is_dir():
    sys.path.insert(0, str(PYLIBS))
sys.path.insert(0, str(ROOT / "src"))

from tools_det.infer import (  # noqa: E402
    BoxSmoother,
    draw_detections,
    enhance_dark_frame,
)
from tools_det.ort_infer import create_pi_detector  # noqa: E402
from tools_det.stream import (  # noqa: E402
    LatestFrameReader,
    StreamState,
    create_stream_server,
)


def main() -> int:
    cv2.setNumThreads(1)

    parser = argparse.ArgumentParser(description="Pi 5 YOLO26n Pliers Wi-Fi stream server")
    parser.add_argument(
        "--weights",
        default=str(ROOT / "weights" / "yolo26n_pliers_real_best.onnx"),
        help="Path to ONNX file or NCNN directory",
    )
    parser.add_argument("--backend", choices=("auto", "onnx", "ncnn"), default="auto")
    parser.add_argument("--source", default="0", help="Camera index, /dev/videoN, or HTTP MJPEG URL")
    parser.add_argument(
        "--fallback-url",
        default="http://127.0.0.1:8080/video_feed",
        help="Fallback MJPEG stream if /dev/video0 is held by armpi-web.service",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-fps", type=float, default=2.0)
    parser.add_argument("--smooth-window", type=int, default=6)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--no-enhance-dark", action="store_true")
    args = parser.parse_args()

    detector = create_pi_detector(
        weights_path=args.weights,
        backend=args.backend,
        class_names={0: "Pliers"},
        imgsz=args.imgsz,
        conf_thresh=args.conf,
        threads=args.threads,
    )

    state = StreamState()
    server = create_stream_server(state=state, host=args.host, port=args.port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        f"Streaming YOLO26n ({detector.backend_name}) at http://{args.host}:{args.port}/video_feed",
        flush=True,
    )

    reader = LatestFrameReader(source=args.source, fallback_url=args.fallback_url)
    reader.start()

    smoother = BoxSmoother(
        window_size=args.smooth_window,
        max_missed=5,
        iou_threshold=0.28,
        min_hits=3,
        acquire_conf=max(args.conf, 0.42),
        deadzone_px=4.0,
        ema_alpha=0.28,
        max_area_frac=0.45,
    )
    infer_hist: deque[float] = deque(maxlen=max(1, args.smooth_window * 2))
    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)]
    last_seq = 0
    last_jpg_ts = 0.0
    last_jpg_bytes = b""
    target_period = (1.0 / args.max_fps) if args.max_fps > 0 else 0.0

    try:
        while True:
            t_loop = time.monotonic()
            item = reader.get(last_seq, timeout=1.0)
            if item is None:
                continue
            frame, last_seq, _ = item

            proc_frame, dark_boosted = (
                enhance_dark_frame(frame)
                if not args.no_enhance_dark
                else (frame, False)
            )
            raw_boxes, speed = detector.predict(proc_frame)
            smoothed = (
                smoother.update(raw_boxes, frame_shape=proc_frame.shape[:2])
                if args.smooth_window > 1
                else raw_boxes
            )

            inf_ms = float(speed["inference"])
            infer_hist.append(inf_ms)
            mean_inf = float(np.mean(infer_hist))
            mean_fps = 1000.0 / max(mean_inf, 0.1)

            now = time.monotonic()
            if state.has_subscribers() or not last_jpg_bytes or (now - last_jpg_ts) >= 1.0:
                vis = draw_detections(proc_frame, smoothed)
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
                    detections=[
                        {
                            "class": b.class_name,
                            "confidence": round(b.confidence, 4),
                            "xyxy": [round(v, 1) for v in b.xyxy],
                        }
                        for b in raw_boxes
                    ],
                    infer_ms=mean_inf,
                    fps=mean_fps,
                )

            if target_period > 0.0:
                spare = target_period - (time.monotonic() - t_loop)
                if spare > 0.002:
                    time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
