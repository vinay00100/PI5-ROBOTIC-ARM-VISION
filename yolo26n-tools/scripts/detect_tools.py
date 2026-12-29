#!/usr/bin/env python3
"""Simple inference script accepting an image, folder, video, or camera for tool detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.infer import predict_on_source


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect hand tools using trained YOLO26n")
    parser.add_argument(
        "--source",
        required=True,
        help="Image path, directory, video file (.mp4/.avi), or camera device (/dev/video2 or 0)",
    )
    parser.add_argument(
        "--weights",
        default="runs/yolo26n_tools/weights/best.pt",
        help="Path to YOLO26n .pt, .onnx, or _ncnn_model weights",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", default=None, help="0 for GPU or 'cpu'")
    parser.add_argument("--save", default=None, help="Output image/video/directory path")
    parser.add_argument("--show", action="store_true", help="Display annotated results")
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=6,
        help="Rolling mean window size for boxes, confidence, and latency HUD",
    )
    parser.add_argument(
        "--no-enhance-dark",
        action="store_true",
        help="Disable automatic OpenCV LAB gamma + CLAHE dark-frame enhancement",
    )
    args = parser.parse_args()

    device = (
        (int(args.device) if args.device.isdigit() else args.device)
        if args.device is not None
        else None
    )
    results = predict_on_source(
        weights_path=args.weights,
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=device,
        save_path=args.save,
        show=args.show,
        smooth_window=args.smooth_window,
        enhance_dark=not args.no_enhance_dark,
    )
    print(json.dumps(results[:10], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
