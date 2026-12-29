#!/usr/bin/env python3
"""Stage 4 CLI: Camera intrinsics & planar homography calibration."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.calibration import (
    HomographyTransform,
    calibrate_camera_from_frames,
    fit_homography,
)
from arm_train.camera import CameraStream
from arm_train.config import load_config


def _parse_pairs(raw_pairs: list[str]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    img_pts: list[tuple[float, float]] = []
    rob_pts: list[tuple[float, float]] = []
    for item in raw_pairs:
        left, right = item.split("=", maxsplit=1)
        px_x, px_y = (float(v) for v in left.split(","))
        rx, ry = (float(v) for v in right.split(","))
        img_pts.append((px_x, px_y))
        rob_pts.append((rx, ry))
    return img_pts, rob_pts


def _interactive_homography(cam: CameraStream, out_path: Path) -> None:
    frame = cam.read(undistort=True)
    clicked: list[tuple[float, float]] = []
    robot_pts: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((float(x), float(y)))

    win = "Click >=4 calibration markers on table (press 'f' to finish)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = frame.copy()
        for idx, (px, py) in enumerate(clicked, start=1):
            cv2.circle(vis, (int(px), int(py)), 5, (0, 255, 0), -1)
            cv2.putText(vis, str(idx), (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("f") and len(clicked) >= 4:
            break
        if key in (27, ord("q")):
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled.")
    cv2.destroyAllWindows()

    for idx, (px, py) in enumerate(clicked, start=1):
        raw = input(f"Point #{idx} at pixel ({px:.0f}, {py:.0f}) -> enter robot X,Y in mm: ").strip()
        rx, ry = (float(v) for v in raw.split(","))
        robot_pts.append((rx, ry))

    h = fit_homography(clicked, robot_pts)
    h.save(out_path)
    print(
        f"Saved homography to {out_path} "
        f"(mean_err={h.mean_error_mm:.2f} mm, max_err={h.max_error_mm:.2f} mm)"
    )


def _capture_chessboard(
    cam: CameraStream, pattern: tuple[int, int], square_mm: float, out_npz: Path
) -> None:
    frames = []
    print("Press SPACE to capture a chessboard view (>=5 views recommended), 'c' to calibrate, 'q' to quit.")
    while True:
        frame = cam.read(undistort=False)
        vis = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if found:
            cv2.drawChessboardCorners(vis, pattern, corners, found)
        cv2.putText(
            vis,
            f"Captured: {len(frames)}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if found else (0, 0, 255),
            2,
        )
        cv2.imshow("Stage 4: Chessboard Calibration", vis)
        key = cv2.waitKey(20) & 0xFF
        if key == ord(" ") and found:
            frames.append(frame.copy())
        elif key == ord("c") and len(frames) >= 3:
            break
        elif key in (27, ord("q")):
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled.")
    cv2.destroyAllWindows()

    res = calibrate_camera_from_frames(
        frames, pattern_size=pattern, square_size_mm=square_mm, save_path=out_npz
    )
    print(f"Saved intrinsics to {out_npz} (rms={res.reprojection_error_px:.3f} px, frames={res.used_frames})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4: Camera & homography calibration")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Non-interactive pairs: px_x,px_y=rob_x_mm,rob_y_mm (at least 4)",
    )
    parser.add_argument(
        "--test-point",
        default=None,
        help="Verify saved homography on px_x,px_y",
    )
    parser.add_argument("--chessboard", action="store_true", help="Run interactive chessboard calibration")
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--square-mm", type=float, default=25.0)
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

    out_h = Path(cfg.calibration.homography_file)

    if args.test_point:
        h = HomographyTransform.load(out_h)
        px_x, px_y = (float(v) for v in args.test_point.split(","))
        rx, ry = h.pixel_to_robot(px_x, px_y)
        print(f"pixel ({px_x:.1f}, {px_y:.1f}) -> robot ({rx:.2f}, {ry:.2f}) mm")
        return 0

    if args.pairs:
        img_pts, rob_pts = _parse_pairs(args.pairs)
        h = fit_homography(img_pts, rob_pts)
        h.save(out_h)
        print(
            f"Saved homography to {out_h} "
            f"(mean_err={h.mean_error_mm:.3f} mm, max_err={h.max_error_mm:.3f} mm)"
        )
        return 0

    with CameraStream(cfg.camera) as cam:
        if args.chessboard:
            _capture_chessboard(
                cam,
                pattern=(args.cols, args.rows),
                square_mm=args.square_mm,
                out_npz=Path(cfg.camera.calibration_file),
            )
        else:
            _interactive_homography(cam, out_h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
