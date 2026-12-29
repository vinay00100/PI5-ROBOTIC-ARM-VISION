#!/usr/bin/env python3
"""Stage 5 CLI: Independently test Hiwonder xArm UNO pick-and-place movements."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.arm_control import DryRunArmDriver, XArmController
from arm_train.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5: Hiwonder xArm UNO motion test")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument(
        "--backend",
        choices=["dry_run", "xarm_usb", "xarm_serial"],
        default=None,
        help="Override arm backend (defaults to config value)",
    )
    parser.add_argument("--port", default=None, help="Override port (USB or /dev/ttyUSB0)")
    parser.add_argument("--home-only", action="store_true", help="Only move arm to home pose")
    parser.add_argument("--pick-x", type=float, default=0.0, help="Target pick X (mm)")
    parser.add_argument("--pick-y", type=float, default=160.0, help="Target pick Y (mm)")
    parser.add_argument("--angle", type=float, default=0.0, help="Gripper jaw angle (deg)")
    args = parser.parse_args()

    cfg = load_config(args.config if Path(args.config).is_file() else None)
    arm_cfg = cfg.arm
    if args.backend is not None:
        arm_cfg = replace(arm_cfg, backend=args.backend)
    if args.port is not None:
        arm_cfg = replace(arm_cfg, port=args.port)

    arm = XArmController(arm_cfg)
    try:
        if args.home_only:
            pulses = arm.move_home()
            print(f"Moved home ({arm_cfg.backend}): pulses={pulses}")
        else:
            arm.pick_and_place(
                pick_x_mm=args.pick_x,
                pick_y_mm=args.pick_y,
                grasp_angle_deg=args.angle,
            )
            print(
                f"Pick-and-place completed ({arm_cfg.backend}) for "
                f"({args.pick_x:.1f}, {args.pick_y:.1f}) mm @ {args.angle:+.1f} deg"
            )

        if isinstance(arm.driver, DryRunArmDriver):
            for idx, rec in enumerate(arm.driver.history, start=1):
                print(f"  {idx:02d}. {rec.action:14s} dur={rec.duration_ms}ms servos={rec.servos}")
    finally:
        arm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
