"""Tests for the Raspberry Pi 5 HTTP MJPEG + JSON detection stream server."""

from __future__ import annotations

import json
import threading
import urllib.request

import cv2
import numpy as np

from tools_det.stream import StreamState, create_stream_server


def test_stream_server_serves_snapshot_and_json_detections() -> None:
    state = StreamState()
    img = np.full((120, 160, 3), (40, 120, 200), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    state.update(
        jpeg_bytes=enc.tobytes(),
        detections=[{"class": "Pliers", "confidence": 0.88, "xyxy": [10.0, 20.0, 80.0, 100.0]}],
        infer_ms=14.2,
        fps=70.4,
    )

    server = create_stream_server(state=state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/detections", timeout=3) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["inference_ms"] == 14.2
            assert payload["detections"][0]["class"] == "Pliers"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/snapshot.jpg", timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get_content_type() == "image/jpeg"
            raw = resp.read()
            decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None and decoded.shape == (120, 160, 3)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "/video_feed" in html
    finally:
        server.shutdown()
        server.server_close()
