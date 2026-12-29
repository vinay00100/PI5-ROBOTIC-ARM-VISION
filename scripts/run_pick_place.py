#!/usr/bin/env python3
"""Integrated Stage 1-5 Pick-and-Place runner for Raspberry Pi 5 + Hiwonder xArm UNO."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.arm_control import DryRunArmDriver, XArmController
from arm_train.calibration import HomographyTransform
from arm_train.camera import CameraStream
from arm_train.config import load_config
from arm_train.pipeline import PickAndPlacePipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Integrated OpenCV -> xArm UNO pick-and-place")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=["dry_run", "xarm_usb", "xarm_serial"], default=None)
    parser.add_argument("--port", default=None)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Execute pick automatically once stability check passes (otherwise confirm on CLI)",
    )
    parser.add_argument("--show", action="store_true", help="Show live preview window")
    parser.add_argument("--once", action="store_true", help="Exit after one stabilized pick")
    args = parser.parse_args()

    cfg = load_config(args.config if Path(args.config).is_file() else None)
    if args.device is not None:
        cfg = replace(cfg, camera=replace(cfg.camera, device=args.device))
    if args.backend is not None:
        cfg = replace(cfg, arm=replace(cfg.arm, backend=args.backend))
    if args.port is not None:
        cfg = replace(cfg, arm=replace(cfg.arm, port=args.port))

    homography_path = Path(cfg.calibration.homography_file)
    if not homography_path.is_file():
        raise SystemExit(
            f"Missing homography file at {homography_path}. "
            "Run `python3 scripts/stage4_calibrate.py` first."
        )

    homography = HomographyTransform.load(homography_path)
    arm = XArmController(cfg.arm)
    pipeline = PickAndPlacePipeline(config=cfg, homography=homography, arm=arm)

    try:
        with CameraStream(cfg.camera) as cam:
            while True:
                frame = cam.read()
                target = pipeline.analyze_frame(frame)
                stable = pipeline.stability.push(target)

                if args.show:
                    vis = pipeline.annotate(frame, target)
                    cv2.imshow("arm-train: Pick and Place", vis)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break

                if stable is None:
                    continue

                print(
                    f"Stabilized target: robot=({stable.robot_x_mm:+.1f}, {stable.robot_y_mm:+.1f}) mm "
                    f"angle={stable.robot_grasp_angle_deg:+.1f} deg width={stable.grasp.width_mm:.1f} mm"
                )
                proceed = args.auto
                if not args.auto:
                    reply = input("Execute pick-and-place? [y/N]: ").strip().lower()
                    proceed = reply in ("y", "yes")

                if proceed:
                    arm.pick_and_place(
                        pick_x_mm=stable.robot_x_mm,
                        pick_y_mm=stable.robot_y_mm,
                        grasp_angle_deg=stable.robot_grasp_angle_deg,
                    )
                    if isinstance(arm.driver, DryRunArmDriver):
                        print(f"Dry-run completed ({len(arm.driver.history)} servo commands).")
                        arm.driver.history.clear()
                    if args.once:
                        break
    finally:
        if args.show:
            cv2.destroyAllWindows()
        arm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
