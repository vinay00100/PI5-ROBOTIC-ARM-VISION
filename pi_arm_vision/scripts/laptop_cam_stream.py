#!/usr/bin/env python3
"""Lightweight HTTP MJPEG server to share the laptop's USB camera with the Pi 5 over Wi-Fi."""

from __future__ import annotations

import argparse
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class _FrameBuffer:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpg: bytes | None = None
        self._seq: int = 0

    def update(self, jpg: bytes) -> None:
        with self._cond:
            self._jpg = jpg
            self._seq += 1
            self._cond.notify_all()

    def latest(self) -> bytes | None:
        with self._cond:
            return self._jpg

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._jpg


def main() -> int:
    parser = argparse.ArgumentParser(description="Share laptop USB camera over HTTP MJPEG")
    parser.add_argument("--source", type=int, default=2, help="OpenCV camera index (default: 2)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open camera index {args.source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fb = _FrameBuffer()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/snapshot.jpg":
                jpg = fb.latest()
                if jpg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame yet")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/video_feed":
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        seq, jpg = fb.wait_next(last_seq, timeout=2.0)
                        if jpg is None or seq == last_seq:
                            continue
                        last_seq = seq
                        hdr = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(hdr + jpg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Server((args.host, args.port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Laptop camera stream at http://{args.host}:{args.port}/video_feed", flush=True)

    enc = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            ok_jpg, buf = cv2.imencode(".jpg", frame, enc)
            if ok_jpg:
                fb.update(buf.tobytes())
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
