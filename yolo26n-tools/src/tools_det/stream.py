"""Shared zero-dependency capture, latest-frame MJPEG reader, and HTTP streaming server."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

import cv2
import numpy as np

from tools_det.infer import resolve_video_source


class LatestMJPEG(threading.Thread):
    """Continuously drain an HTTP MJPEG stream and decode only frames requested by consumer."""

    def __init__(self, url: str, request_timeout: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.request_timeout = float(request_timeout)
        self.cond = threading.Condition()
        self.jpg: bytes | None = None
        self.seq: int = 0
        self.stamp: float = 0.0
        self._stop_event = threading.Event()

    def stop(self) -> None:
        with self.cond:
            self._stop_event.set()
            self.cond.notify_all()

    def _publish(self, jpg: bytes) -> None:
        with self.cond:
            if jpg != self.jpg:  # a repeated frame must not look fresh
                self.jpg = jpg
                self.stamp = time.monotonic()
                self.seq += 1
                self.cond.notify_all()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=self.request_timeout) as resp:
                    buf = bytearray()
                    while not self._stop_event.is_set():
                        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                        if not chunk:
                            break
                        buf += chunk
                        end = buf.rfind(b"\xff\xd9")
                        if end < 0:
                            if len(buf) > 4_000_000:
                                buf.clear()
                            continue
                        start = buf.rfind(b"\xff\xd8", 0, end)
                        if start >= 0:
                            self._publish(bytes(buf[start : end + 2]))
                        del buf[: end + 2]
            except Exception:
                pass
            if not self._stop_event.is_set():
                time.sleep(0.5)

    def get(self, last_seq: int, timeout: float = 1.0) -> tuple[np.ndarray, int, float] | None:
        with self.cond:
            ok = self.cond.wait_for(
                lambda: self.seq > last_seq or self._stop_event.is_set(), timeout=timeout
            )
            if not ok or self._stop_event.is_set() or self.seq <= last_seq or self.jpg is None:
                return None
            jpg, seq, stamp = self.jpg, self.seq, self.stamp
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return frame, seq, stamp


class LatestFrameReader(threading.Thread):
    """Unified threaded latest-frame reader for local cameras, videos, or HTTP MJPEG feeds."""

    def __init__(
        self,
        source: str | int,
        fallback_url: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        super().__init__(daemon=True)
        self.source = source
        self.fallback_url = fallback_url
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq: int = 0
        self._stamp: float = 0.0
        self._stop_event = threading.Event()
        self._http_reader: LatestMJPEG | None = None

        src = resolve_video_source(source)
        self._is_http = isinstance(src, str) and src.lower().startswith(("http://", "https://"))
        if self._is_http:
            self._http_reader = LatestMJPEG(str(src))

    def start(self) -> None:
        if self._http_reader is not None:
            self._http_reader.start()
        else:
            super().start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._http_reader is not None:
            self._http_reader.stop()
        with self._cond:
            self._cond.notify_all()

    def _publish_frame(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._stamp = time.monotonic()
            self._seq += 1
            self._cond.notify_all()

    def _open_local_capture(self) -> cv2.VideoCapture | None:
        src = resolve_video_source(self.source)
        cap = (
            cv2.VideoCapture(src, cv2.CAP_V4L2)
            if isinstance(src, int)
            else cv2.VideoCapture(str(src))
        )
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            return None
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        ok, frame = cap.read()
        if ok and frame is not None:
            self._publish_frame(frame)
            return cap
        cap.release()
        return None

    def _run_http_fallback(self, url: str) -> None:
        fb = LatestMJPEG(url)
        fb.start()
        last_seq = 0
        try:
            while not self._stop_event.is_set():
                item = fb.get(last_seq, timeout=0.8)
                if item is None:
                    # Periodically check if local camera came back
                    probe = self._open_local_capture()
                    if probe is not None:
                        probe.release()
                        return
                    continue
                frame, last_seq, stamp = item
                with self._cond:
                    self._frame = frame
                    self._stamp = stamp
                    self._seq += 1
                    self._cond.notify_all()
        finally:
            fb.stop()

    def run(self) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    cap = self._open_local_capture()
                    if cap is None:
                        if self.fallback_url:
                            self._run_http_fallback(self.fallback_url)
                        else:
                            time.sleep(0.5)
                        continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    time.sleep(0.2)
                    continue
                self._publish_frame(frame)
        finally:
            if cap is not None:
                cap.release()

    def get(self, last_seq: int, timeout: float = 1.0) -> tuple[np.ndarray, int, float] | None:
        if self._http_reader is not None:
            return self._http_reader.get(last_seq, timeout=timeout)
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._seq > last_seq or self._stop_event.is_set(), timeout=timeout
            )
            if not ok or self._stop_event.is_set() or self._seq <= last_seq or self._frame is None:
                return None
            return self._frame, self._seq, self._stamp


class StreamStateProtocol(Protocol):
    def add_subscriber(self) -> None: ...
    def remove_subscriber(self) -> None: ...
    def get_latest(self) -> tuple[int, bytes | None]: ...
    def wait_next(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]: ...
    def get_telemetry(self) -> dict[str, Any]: ...


class StreamState:
    """Thread-safe container holding the latest JPEG frame and detection telemetry."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg_bytes: bytes | None = None
        self._seq: int = 0
        self._detections: list[dict[str, Any]] = []
        self._infer_ms: float = 0.0
        self._fps: float = 0.0
        self._subscribers: int = 0

    def add_subscriber(self) -> None:
        with self._cond:
            self._subscribers += 1

    def remove_subscriber(self) -> None:
        with self._cond:
            self._subscribers = max(0, self._subscribers - 1)

    def has_subscribers(self) -> bool:
        with self._cond:
            return self._subscribers > 0

    def update(
        self,
        jpeg_bytes: bytes,
        detections: list[dict[str, Any]],
        infer_ms: float,
        fps: float,
    ) -> None:
        with self._cond:
            self._jpeg_bytes = jpeg_bytes
            self._detections = list(detections)
            self._infer_ms = float(infer_ms)
            self._fps = float(fps)
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> tuple[int, bytes | None]:
        with self._cond:
            return self._seq, self._jpeg_bytes

    def wait_next(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._jpeg_bytes

    def get_telemetry(self) -> dict[str, Any]:
        with self._cond:
            return {
                "seq": self._seq,
                "inference_ms": round(self._infer_ms, 2),
                "fps": round(self._fps, 2),
                "detections": list(self._detections),
            }


_INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Pi 5 YOLO26n Pliers Detection</title>
  <style>
    body { background: #111; color: #eee; font-family: sans-serif; text-align: center; margin: 24px; }
    img { max-width: 95vw; border: 2px solid #2a7; border-radius: 8px; }
  </style>
</head>
<body>
  <h2>Raspberry Pi 5 — YOLO26n Pliers Detection</h2>
  <img src="/video_feed" alt="Live detection stream">
</body>
</html>
"""


def create_mjpeg_http_server(
    state: StreamStateProtocol,
    host: str = "0.0.0.0",
    port: int = 8080,
    index_html: str = _INDEX_HTML,
    post_routes: dict[str, Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]] | None = None,
    control_token: str | None = None,
) -> ThreadingHTTPServer:
    """Shared multi-threaded HTTP MJPEG + JSON + optional POST routes server."""
    routes = dict(post_routes or {})

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                body = index_html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/detections":
                self._send_json(HTTPStatus.OK, state.get_telemetry())
                return

            if path == "/snapshot.jpg":
                _, jpg = state.get_latest()
                if jpg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame ready yet")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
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
                state.add_subscriber()
                try:
                    while True:
                        seq, jpg = state.wait_next(last_seq, timeout=2.0)
                        if jpg is None or seq == last_seq:
                            continue
                        last_seq = seq
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                finally:
                    state.remove_subscriber()

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            handler = routes.get(path)
            if handler is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            if control_token:
                auth = self.headers.get("Authorization", "")
                hdr = self.headers.get("X-Control-Token", "")
                if auth != f"Bearer {control_token}" and hdr != control_token:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            code, resp = handler(body)
            self._send_json(code, resp)

    class _ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableHTTPServer((host, port), _Handler)


def create_stream_server(
    state: StreamState, host: str = "0.0.0.0", port: int = 8080
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP MJPEG + JSON server bound to `host:port`."""
    return create_mjpeg_http_server(state=state, host=host, port=port)
