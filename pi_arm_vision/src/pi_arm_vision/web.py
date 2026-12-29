"""Dual-mode HTTP server for live Pliers detection + live arm-centering toggle."""

from __future__ import annotations

import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from typing import Any

from tools_det.stream import create_mjpeg_http_server


class DualModeState:
    """Thread-safe container for frames, detections, arm state, and active mode."""

    def __init__(self, mode: str = "detect") -> None:
        self._cond = threading.Condition()
        self._jpeg_bytes: bytes | None = None
        self._seq: int = 0
        self._detections: list[dict[str, Any]] = []
        self._infer_ms: float = 0.0
        self._fps: float = 0.0
        self._tracking: dict[str, Any] = {"mode": mode, "has_target": False, "centered": False}
        self._mode: str = mode
        self._arm_connected: bool = False
        self._arm_failed: bool = False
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

    def set_mode(self, mode: str) -> str:
        if mode not in ("detect", "center"):
            raise ValueError(f"Invalid mode: {mode}")
        with self._cond:
            self._mode = mode
            self._tracking["mode"] = mode
            return self._mode

    def get_mode(self) -> str:
        with self._cond:
            return self._mode

    def set_arm_status(self, connected: bool, failed: bool = False) -> None:
        with self._cond:
            self._arm_connected = bool(connected)
            self._arm_failed = bool(failed)

    def set_arm_connected(self, connected: bool) -> None:
        with self._cond:
            self._arm_connected = bool(connected)

    def update(
        self,
        jpeg_bytes: bytes,
        detections: list[dict[str, Any]],
        infer_ms: float,
        fps: float,
        tracking: dict[str, Any],
    ) -> None:
        with self._cond:
            self._jpeg_bytes = jpeg_bytes
            self._detections = list(detections)
            self._infer_ms = float(infer_ms)
            self._fps = float(fps)
            self._tracking = dict(tracking)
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
                "mode": self._mode,
                "arm_connected": self._arm_connected,
                "arm_failed": self._arm_failed,
                "inference_ms": round(self._infer_ms, 2),
                "fps": round(self._fps, 2),
                "detections": list(self._detections),
                "tracking": dict(self._tracking),
            }


_DASHBOARD_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Pi 5 Pliers Detection & Arm Centering</title>
  <style>
    body { background: #101318; color: #eef2f7; font-family: system-ui, sans-serif; text-align: center; margin: 20px; }
    .bar { display: flex; gap: 10px; justify-content: center; align-items: center; margin: 12px 0 18px; flex-wrap: wrap; }
    button { padding: 10px 16px; border-radius: 8px; border: 1px solid #394457; background: #1d2430; color: #fff; cursor: pointer; font-weight: 600; }
    button.active { background: #1a7f4c; border-color: #2ecc71; }
    button.warn { background: #2d3748; }
    .stat { font-family: monospace; color: #9ecbff; font-size: 14px; }
    img { max-width: 95vw; border: 2px solid #2b8a57; border-radius: 10px; }
  </style>
</head>
<body>
  <h2>Pi 5 YOLO26n Pliers — Dual Mode (Detect Only / Arm Centering)</h2>
  <div class="bar">
    <button id="btn-detect" onclick="setMode('detect')">Detection Only (Pi + Cam)</button>
    <button id="btn-center" onclick="setMode('center')">Center Using Arm (ID2 Cam)</button>
    <button class="warn" onclick="homeArm()">Home Arm</button>
    <span id="status" class="stat">Loading...</span>
  </div>
  <img src="/video_feed" alt="Live detection stream">
  <script>
    async function setMode(mode) {
      await fetch('/control/mode', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode})});
      refresh();
    }
    async function homeArm() {
      await fetch('/control/home', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
      refresh();
    }
    async function refresh() {
      try {
        const d = await (await fetch('/detections')).json();
        document.getElementById('btn-detect').className = d.mode === 'detect' ? 'active' : '';
        document.getElementById('btn-center').className = d.mode === 'center' ? 'active' : '';
        const t = d.tracking || {};
        const armLabel = d.arm_failed ? 'ERR' : (d.arm_connected ? 'ON' : 'OFF');
        document.getElementById('status').textContent =
          `mode=${d.mode} | fps=${d.fps} | infer=${d.inference_ms}ms | arm=${armLabel} | ex=${t.ex ?? 0} ey=${t.ey ?? 0} | centered=${!!t.centered}`;
      } catch (e) {}
    }
    setInterval(refresh, 400);
    refresh();
  </script>
</body>
</html>
"""


def create_dual_mode_server(
    state: DualModeState,
    host: str = "0.0.0.0",
    port: int = 8090,
    on_mode_change: Callable[[str], None] | None = None,
    on_home: Callable[[], None] | None = None,
    control_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a multi-threaded MJPEG + JSON + Arm-centering control HTTP server."""

    def _handle_mode(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mode = str(body.get("mode", "")).strip().lower()
        try:
            new_mode = state.set_mode(mode)
            if on_mode_change is not None:
                on_mode_change(new_mode)
            return HTTPStatus.OK, {"ok": True, "mode": new_mode}
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    def _handle_home(_: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if on_home is not None:
            on_home()
        return HTTPStatus.OK, {"ok": True, "mode": state.get_mode()}

    return create_mjpeg_http_server(
        state=state,
        host=host,
        port=port,
        index_html=_DASHBOARD_HTML,
        post_routes={
            "/control/mode": _handle_mode,
            "/control/home": _handle_home,
        },
        control_token=control_token,
    )
