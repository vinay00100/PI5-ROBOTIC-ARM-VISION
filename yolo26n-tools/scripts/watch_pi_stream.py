#!/usr/bin/env python3
"""Laptop viewer for the Raspberry Pi 5 Wi-Fi MJPEG YOLO26n detection stream."""

from __future__ import annotations

import argparse

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch Pi 5 YOLO26n detection stream")
    parser.add_argument(
        "--url",
        required=True,
        help="Pi 5 stream URL (e.g. http://192.168.1.50:8080/video_feed)",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.url)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open stream: {args.url}")

    win_name = "Pi 5 YOLO26n Pliers Feed"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if key in (27, ord("q")) or closed:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
