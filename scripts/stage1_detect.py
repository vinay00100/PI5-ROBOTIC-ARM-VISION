#!/usr/bin/env python3
"""Stage 1 & 2 CLI: Detect tools, convex hull, min-area rectangle, center, and angle."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.camera import CameraStream
from arm_train.config import load_config
from arm_train.detector import (
    ToolDetector,
    draw_detection_overlay,
    save_template_contour,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 & 2: OpenCV tool detection")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--device", default=None, help="Camera device override (e.g. /dev/video2)")
    parser.add_argument("--image", default=None, help="Static image path instead of live camera")
    parser.add_argument("--save-overlay", default=None, help="Save annotated frame to PNG")
    parser.add_argument("--save-mask", default=None, help="Save binary segmentation mask to PNG")
    parser.add_argument("--roi", default=None, help="Workspace ROI override as x,y,w,h")
    parser.add_argument("--show", action="store_true", help="Display OpenCV preview window")
    args = parser.parse_args()

    cfg = load_config(args.config if Path(args.config).is_file() else None)
    if args.roi is not None:
        rx, ry, rw, rh = (int(v) for v in args.roi.split(","))
        cfg = replace(cfg, detector=replace(cfg.detector, roi=(rx, ry, rw, rh)))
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

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.image}")
        mask = detector.segment(frame)
        detections = detector.detect_from_mask(mask)
        vis = draw_detection_overlay(frame, detections)
        for idx, det in enumerate(detections, start=1):
            print(
                f"[{idx}] center=({det.center_px[0]:.1f}, {det.center_px[1]:.1f})px "
                f"angle={det.orientation_deg:+.1f}deg size=({det.length_px:.1f}x{det.width_px:.1f})px "
                f"area={det.area_px:.0f}px^2 solidity={det.solidity:.2f}"
            )
        if not detections:
            print("No tool detected.")
        if args.save_overlay:
            cv2.imwrite(args.save_overlay, vis)
        if args.save_mask:
            cv2.imwrite(args.save_mask, mask)
        if args.show:
            cv2.imshow("Stage 1 & 2: Detection", vis)
            cv2.imshow("Mask", mask)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    with CameraStream(cfg.camera) as cam:
        if not args.show:
            frame = cam.read()
            mask = detector.segment(frame)
            detections = detector.detect_from_mask(mask)
            vis = draw_detection_overlay(frame, detections)
            for idx, det in enumerate(detections, start=1):
                print(
                    f"[{idx}] center=({det.center_px[0]:.1f}, {det.center_px[1]:.1f})px "
                    f"angle={det.orientation_deg:+.1f}deg "
                    f"size=({det.length_px:.1f}x{det.width_px:.1f})px area={det.area_px:.0f}"
                )
            if not detections:
                print("No tool detected.")
            if args.save_overlay:
                cv2.imwrite(args.save_overlay, vis)
            if args.save_mask:
                cv2.imwrite(args.save_mask, mask)
            return 0

        win_det = "Stage 1 & 2: Detection"
        win_mask = "Stage 1: Mask"
        modes = ["auto", "otsu", "adaptive"]
        bg_frame = None
        primary_only = True
        roi_picking = False
        roi_clicks: list[tuple[int, int]] = []

        def _persist_roi(new_roi: tuple[int, int, int, int] | None) -> None:
            cfg_path = Path(args.config)
            if not cfg_path.is_file():
                return
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            data.setdefault("detector", {})["roi"] = list(new_roi) if new_roi else None
            cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

        def on_mouse(event: int, x: int, y: int, *_: object) -> None:
            nonlocal roi_picking, detector
            if not roi_picking or event != cv2.EVENT_LBUTTONDOWN:
                return
            roi_clicks.append((x, y))
            if len(roi_clicks) == 2:
                (x0, y0), (x1, y1) = roi_clicks
                rx, ry = min(x0, x1), min(y0, y1)
                rw, rh = abs(x1 - x0), abs(y1 - y0)
                roi_clicks.clear()
                roi_picking = False
                if rw >= 20 and rh >= 20:
                    new_roi = (rx, ry, rw, rh)
                    _persist_roi(new_roi)
                    detector = ToolDetector(
                        replace(detector.config, roi=new_roi),
                        template_contour=detector.template_contour,
                    )

        cv2.namedWindow(win_det)
        cv2.setMouseCallback(win_det, on_mouse)
        print(
            "Live detection started on",
            cfg.camera.device,
            "- keys: 'r'=set/clear ROI, 'b'=capture/clear bg, 't'=lock/clear plier shape, 'm'=mode, 'a'=all/top-1, 'q'/ESC=quit.",
        )
        while True:
            frame = cam.read()
            mask = detector.segment(frame, background=bg_frame)
            detections = detector.detect_from_mask(mask)
            shown = detections[:1] if primary_only else detections
            vis = draw_detection_overlay(frame, shown)

            if detector.config.roi is not None:
                rx, ry, rw, rh = detector.config.roi
                cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 2)
            for px, py in roi_clicks:
                cv2.circle(vis, (px, py), 5, (255, 255, 0), -1)

            tags = [
                "bg=ON" if bg_frame is not None else f"mode={detector.config.threshold_mode}",
                "ROI" if detector.config.roi is not None else "full",
                "plier-shape=ON" if detector.template_contour is not None else "shape=ANY",
                "top-1" if primary_only else "all",
            ]
            tag_str = " ".join(tags)
            if roi_picking:
                status = f"ROI MODE: click {'first' if not roi_clicks else 'second'} corner on table"
            elif shown:
                status = f"Detected {len(shown)}/{len(detections)} [{tag_str}] | r:roi b:bg t:shape q:quit"
            else:
                status = f"No plier [{tag_str}] | r:roi b:bg t:shape m:mode q:quit"
            cv2.putText(vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3)
            cv2.putText(
                vis,
                status,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 255, 0) if shown else (0, 180, 255),
                1,
            )
            cv2.imshow(win_det, vis)
            cv2.imshow(win_mask, mask)
            key = cv2.waitKey(1) & 0xFF
            closed = (
                cv2.getWindowProperty(win_det, cv2.WND_PROP_VISIBLE) < 1
                or cv2.getWindowProperty(win_mask, cv2.WND_PROP_VISIBLE) < 1
            )
            if key == ord("r"):
                if detector.config.roi is not None:
                    _persist_roi(None)
                    detector = ToolDetector(
                        replace(detector.config, roi=None),
                        template_contour=detector.template_contour,
                    )
                    roi_picking = False
                    roi_clicks.clear()
                else:
                    roi_picking = not roi_picking
                    roi_clicks.clear()
            elif key == ord("b"):
                bg_frame = None if bg_frame is not None else frame.copy()
            elif key == ord("t"):
                if detector.template_contour is not None:
                    detector = ToolDetector(detector.config, template_contour=None)
                    tpl_path = Path(detector.config.template_file)
                    if tpl_path.is_file():
                        tpl_path.unlink()
                elif detections:
                    tpl = detections[0].contour
                    save_template_contour(tpl, detector.config.template_file)
                    detector = ToolDetector(detector.config, template_contour=tpl)
            elif key == ord("a"):
                primary_only = not primary_only
            elif key == ord("m"):
                next_mode = modes[(modes.index(detector.config.threshold_mode) + 1) % len(modes)]
                detector = ToolDetector(
                    replace(detector.config, threshold_mode=next_mode),
                    template_contour=detector.template_contour,
                )
            elif key in (27, ord("q")) or closed:
                if args.save_overlay:
                    cv2.imwrite(args.save_overlay, vis)
                if args.save_mask:
                    cv2.imwrite(args.save_mask, mask)
                break
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
