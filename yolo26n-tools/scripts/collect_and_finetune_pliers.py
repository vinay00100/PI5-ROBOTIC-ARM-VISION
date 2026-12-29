#!/usr/bin/env python3
"""Interactive webcam capture + drag-box labeling + rapid YOLO26n fine-tuning for Pliers."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.dataset import merge_webcam_samples
from tools_det.train import train_yolo26n


def _capture_frames(device: str | int, target_frames: int = 25) -> list[np.ndarray]:
    src = int(device) if str(device).isdigit() else device
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera: {device}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    win = "Step 1: Capture Pliers (SPACE=snap, a=auto-burst, f=finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    frames: list[np.ndarray] = []
    auto_burst = False
    last_snap = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            now = time.monotonic()
            if auto_burst and (now - last_snap) >= 0.45 and len(frames) < target_frames:
                frames.append(frame.copy())
                last_snap = now
                if len(frames) >= target_frames:
                    auto_burst = False

            vis = frame.copy()
            mode_txt = "AUTO-BURST ON" if auto_burst else "MANUAL"
            hud = f"Captured {len(frames)}/{target_frames} [{mode_txt}] | SPACE:snap  a:auto  f:done  q:quit"
            cv2.putText(vis, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3)
            cv2.putText(
                vis,
                hud,
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255) if auto_burst else (0, 255, 0),
                1,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed or key in (27, ord("q")):
                raise SystemExit("Capture cancelled by user.")
            if key == ord(" "):
                frames.append(frame.copy())
                last_snap = now
            elif key == ord("a"):
                auto_burst = not auto_burst
                last_snap = now - 0.35
            elif key == ord("f") and len(frames) > 0:
                break
            if len(frames) >= target_frames and not auto_burst:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return frames


def _label_frames(
    frames: list[np.ndarray],
) -> list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]]:
    win = "Step 2: Drag box around Pliers (SPACE/ENTER=next, n=no pliers, r=clear, u=back, q=finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    labeled: list[list[tuple[int, float, float, float, float]] | None] = [None] * len(frames)
    idx = 0
    drawing = False
    start_pt: tuple[int, int] | None = None
    cur_rect: tuple[int, int, int, int] | None = None  # x1, y1, x2, y2

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        nonlocal drawing, start_pt, cur_rect
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)
            cur_rect = (x, y, x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing and start_pt is not None:
            cur_rect = (start_pt[0], start_pt[1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and drawing and start_pt is not None:
            drawing = False
            cur_rect = (start_pt[0], start_pt[1], x, y)

    cv2.setMouseCallback(win, on_mouse)

    try:
        while 0 <= idx < len(frames):
            frame = frames[idx]
            h, w = frame.shape[:2]
            vis = frame.copy()

            if cur_rect is not None:
                x1, y1, x2, y2 = cur_rect
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            hud = f"Frame {idx + 1}/{len(frames)} | Drag box -> SPACE/ENTER:save  n:no-pliers  r:clear  u:undo"
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv2.imshow(win, vis)

            key = cv2.waitKey(15) & 0xFF
            try:
                closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed or key in (27, ord("q")):
                break
            if key == ord("r"):
                cur_rect = None
            elif key == ord("u") and idx > 0:
                idx -= 1
                cur_rect = None
            elif key == ord("n"):
                labeled[idx] = []
                cur_rect = None
                idx += 1
            elif key in (13, 32) and cur_rect is not None:
                x1, y1, x2, y2 = cur_rect
                ax1, ax2 = max(0, min(x1, x2)), min(w, max(x1, x2))
                ay1, ay2 = max(0, min(y1, y2)), min(h, max(y1, y2))
                if (ax2 - ax1) >= 8 and (ay2 - ay1) >= 8:
                    cx = ((ax1 + ax2) / 2.0) / float(w)
                    cy = ((ay1 + ay2) / 2.0) / float(h)
                    bw = (ax2 - ax1) / float(w)
                    bh = (ay2 - ay1) / float(h)
                    labeled[idx] = [(0, cx, cy, bw, bh)]
                    cur_rect = None
                    idx += 1
    finally:
        cv2.destroyAllWindows()

    return [
        (frames[i], boxes)
        for i, boxes in enumerate(labeled)
        if boxes is not None
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture & label real webcam pliers frames, merge, and fine-tune YOLO26n"
    )
    parser.add_argument("--config", default="configs/pliers_config.json")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--base-weights", default="weights/yolo26n_pliers_best.pt")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds_dir = Path(cfg["dataset"]["processed_dir"])
    if not (ds_dir / "data.yaml").is_file():
        raise SystemExit(
            f"Missing {ds_dir / 'data.yaml'}. Run `scripts/prepare_pliers_dataset.py` first."
        )

    captured = _capture_frames(args.device, target_frames=args.frames)
    labeled = _label_frames(captured)
    if len(labeled) < 4:
        raise SystemExit(f"Need at least 4 labeled frames to fine-tune, got {len(labeled)}")

    counts = merge_webcam_samples(
        labeled,
        dataset_dir=ds_dir,
        val_fraction=0.20,
        train_repeat=10,
        seed=int(cfg.get("seed", 42)),
    )
    print(f"Merged real webcam samples into {ds_dir}: {counts}")

    train_cfg = dict(cfg["train"])
    train_cfg["epochs"] = int(args.epochs)
    train_cfg["patience"] = max(5, int(args.epochs))
    train_cfg["name"] = "yolo26n_pliers_webcam"

    gpu_dev: str | int = 0 if torch.cuda.is_available() else "cpu"
    best_pt = train_yolo26n(
        data_yaml=ds_dir / "data.yaml",
        train_cfg=train_cfg,
        base_weights=args.base_weights,
        device=gpu_dev,
        seed=int(cfg.get("seed", 42)),
    )
    out_weights = Path("weights") / "yolo26n_pliers_webcam_best.pt"
    shutil.copy2(best_pt, out_weights)
    print(f"Fine-tuned weights saved to: {out_weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
