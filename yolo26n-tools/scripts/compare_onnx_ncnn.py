#!/usr/bin/env python3
"""Compare NCNN vs ONNX Runtime box parity and latency on saved frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tools_det.infer import _iou_xyxy  # noqa: E402
from tools_det.ort_infer import NcnnYoloDetector, OnnxYoloDetector  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check NCNN vs ONNX box parity and latency")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of test frames")
    parser.add_argument(
        "--onnx",
        type=Path,
        default=ROOT / "weights" / "yolo26n_pliers_real_best.onnx",
    )
    parser.add_argument(
        "--ncnn",
        type=Path,
        default=ROOT / "weights" / "yolo26n_pliers_real_best_ncnn_model",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    imgs = sorted(
        p for p in args.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[: args.limit]
    if not imgs:
        raise SystemExit(f"No images found in {args.images_dir}")

    onnx_det = OnnxYoloDetector(args.onnx, imgsz=args.imgsz, conf_thresh=args.conf, threads=args.threads)
    ncnn_det = NcnnYoloDetector(args.ncnn, imgsz=args.imgsz, conf_thresh=args.conf, threads=args.threads)

    ious: list[float] = []
    conf_diffs: list[float] = []
    onnx_ms: list[float] = []
    ncnn_ms: list[float] = []
    matched = 0
    onnx_total = 0
    ncnn_total = 0

    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        ob, ospeed = onnx_det.predict(im)
        nb, nspeed = ncnn_det.predict(im)
        onnx_ms.append(ospeed["inference"])
        ncnn_ms.append(nspeed["inference"])
        onnx_total += len(ob)
        ncnn_total += len(nb)

        for o in ob:
            if not nb:
                continue
            best_n = max(nb, key=lambda n: _iou_xyxy(o.xyxy, n.xyxy))
            iou = _iou_xyxy(o.xyxy, best_n.xyxy)
            ious.append(iou)
            conf_diffs.append(abs(o.confidence - best_n.confidence))
            if iou >= 0.75:
                matched += 1

    print(f"Frames checked: {len(onnx_ms)}")
    print(f"ONNX inference mean: {np.mean(onnx_ms):.2f} ms | detections={onnx_total}")
    print(f"NCNN inference mean: {np.mean(ncnn_ms):.2f} ms | detections={ncnn_total}")
    if ious:
        print(
            f"Box parity (IoU>=0.75): {matched}/{len(ious)} | "
            f"mean_IoU={np.mean(ious):.4f} | mean_conf_diff={np.mean(conf_diffs):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
