#!/usr/bin/env python3
"""Stage 3 CLI: Estimate safe grasp point, jaw opening width, and gripper angle."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.camera import CameraStream
from arm_train.calibration import HomographyTransform
from arm_train.config import load_config
from arm_train.detector import ToolDetector
from arm_train.grasp import GraspEstimator, draw_grasp_overlay


def _process_frame(
    frame,
    detector: ToolDetector,
    estimator: GraspEstimator,
    homography: HomographyTransform | None,
):
    mask = detector.segment(frame)
    detections = detector.detect_from_mask(mask)
    if not detections:
        vis = frame.copy()
        cv2.putText(vis, "No tool detected", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return vis, None
    det = detections[0]
    scale = homography.estimate_mm_per_pixel(det.center_px) if homography else None
    grasp = estimator.estimate(det, mask=mask, mm_per_pixel=scale)
    vis = draw_grasp_overlay(frame, det, grasp)
    return vis, grasp


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3: Geometric grasp estimation")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--save-overlay", default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config if Path(args.config).is_file() else None)
    if args.device is not None:
        cfg = type(cfg)(
            camera=type(cfg.camera)(
                device=args.device,
                width=cfg.camera.width,
                height=cfg.camera.height,
                fps=cfg.camera.fps,
                warmup_frames=cfg.camera.warmup_frames,
                calibration_file=cfg.camera.calibration_file,
            ),
            detector=cfg.detector,
            grasp=cfg.grasp,
            calibration=cfg.calibration,
            arm=cfg.arm,
            pipeline=cfg.pipeline,
        )

    detector = ToolDetector(cfg.detector)
    estimator = GraspEstimator(cfg.grasp, mm_per_pixel=cfg.calibration.mm_per_pixel_fallback)
    homography = (
        HomographyTransform.load(cfg.calibration.homography_file)
        if Path(cfg.calibration.homography_file).is_file()
        else None
    )

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.image}")
        vis, grasp = _process_frame(frame, detector, estimator, homography)
        print(grasp if grasp is not None else "No tool detected.")
        if args.save_overlay:
            cv2.imwrite(args.save_overlay, vis)
        if args.show:
            cv2.imshow("Stage 3: Grasp", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    with CameraStream(cfg.camera) as cam:
        if not args.show:
            frame = cam.read()
            vis, grasp = _process_frame(frame, detector, estimator, homography)
            print(grasp if grasp is not None else "No tool detected.")
            if args.save_overlay:
                cv2.imwrite(args.save_overlay, vis)
            return 0

        print("Press 'q' or ESC to quit.")
        while True:
            frame = cam.read()
            vis, _ = _process_frame(frame, detector, estimator, homography)
            cv2.imshow("Stage 3: Grasp", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                if args.save_overlay:
                    cv2.imwrite(args.save_overlay, vis)
                break
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
