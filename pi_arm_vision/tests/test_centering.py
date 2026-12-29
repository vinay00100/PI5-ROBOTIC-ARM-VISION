"""TDD suite for dual-mode Pi 5 detection + ID2-mounted camera arm centering."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from pi_arm_vision.arm_client import DryRunArmClient, HttpArmClient
from pi_arm_vision.arm_worker import ArmWorker
from pi_arm_vision.centering import CenteringConfig, VisualServoController
from pi_arm_vision.web import DualModeState, create_dual_mode_server
from tools_det.stream import LatestMJPEG


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> dict:
    return {
        "class_id": 0,
        "class_name": "Pliers",
        "confidence": conf,
        "bbox": [x1, y1, x2, y2],
    }


def test_detect_mode_emits_no_servo_commands() -> None:
    cfg = CenteringConfig()
    ctrl = VisualServoController(cfg, mode="detect")
    positions = {6: 500, 5: 500, 4: 500, 3: 500, 2: 500}

    moves, info = ctrl.step([_det(450, 300, 590, 420)], (640, 480), positions, now=1.0)

    assert moves == {}
    assert info["mode"] == "detect"
    assert info["has_target"] is True
    assert info["ex"] > 0.5
    assert info["ey"] > 0.2


def test_center_mode_computes_pan_and_tilt_moves_with_clamping() -> None:
    cfg = CenteringConfig(
        pan_servo_id=6,
        tilt_servo_id=3,
        pan_sign=-1,
        tilt_sign=-1,
        kp_pan=40.0,
        kp_tilt=40.0,
        max_step=25,
        deadband_enter_x=0.06,
        deadband_enter_y=0.06,
        deadband_exit_x=0.06,
        deadband_exit_y=0.06,
        min_interval_s=0.0,
    )
    ctrl = VisualServoController(cfg, mode="center")
    positions = {6: 500, 5: 500, 4: 500, 3: 500, 2: 500}

    # Box center at (520, 380) on 640x480 -> ex = +0.625, ey = +0.583
    moves, info = ctrl.step([_det(470, 340, 570, 420)], (640, 480), positions, now=1.0)

    assert moves[6] == 475
    assert moves[3] == 477
    assert info["centered"] is False


def test_center_mode_hysteresis_prevents_boundary_chatter() -> None:
    cfg = CenteringConfig(
        deadband_enter_x=0.05,
        deadband_enter_y=0.05,
        deadband_exit_x=0.09,
        deadband_exit_y=0.09,
        kp_pan=40.0,
        max_step=15,
        min_interval_s=0.0,
    )
    ctrl = VisualServoController(cfg, mode="center")
    positions = {6: 500, 3: 500, 2: 500}

    # Inside enter (0.025 <= 0.05): centered -> no move
    moves_in, info_in = ctrl.step([_det(278, 200, 378, 280)], (640, 480), positions, now=1.0)
    assert moves_in == {}
    assert info_in["centered"] is True

    # Drift to 0.075 (between 0.05 and 0.09): hysteresis keeps centered -> no move
    # cx = 344 -> ex = 24/320 = 0.075
    moves_mid, info_mid = ctrl.step([_det(294, 200, 394, 280)], (640, 480), positions, now=1.1)
    assert moves_mid == {}
    assert info_mid["centered"] is True

    # Drift outside exit (0.125 > 0.09): cx = 360 -> ex = 40/320 = 0.125 -> moves!
    moves_out, info_out = ctrl.step([_det(310, 200, 410, 280)], (640, 480), positions, now=1.2)
    assert 6 in moves_out
    assert info_out["centered"] is False


def test_center_mode_respects_limits_lost_hold_and_allow_commands_gate() -> None:
    cfg = CenteringConfig(
        pan_limits=(490, 510),
        tilt_limits=(490, 510),
        pan_sign=-1,
        tilt_sign=-1,
        kp_pan=40.0,
        kp_tilt=40.0,
        max_step=25,
        lost_timeout_s=0.5,
        min_interval_s=0.0,
    )
    ctrl = VisualServoController(cfg, mode="center")
    positions = {6: 495, 3: 495, 2: 500}

    # allow_commands=False (not settled) still reports error but emits zero moves
    moves_gate, info_gate = ctrl.step(
        [_det(500, 360, 600, 440)], (640, 480), positions, now=1.0, allow_commands=False
    )
    assert moves_gate == {}
    assert info_gate["ex"] > 0.5

    moves, _ = ctrl.step([_det(500, 360, 600, 440)], (640, 480), positions, now=1.1)
    assert moves[6] == 490
    assert moves[3] == 490

    _, info_lim = ctrl.step([_det(500, 360, 600, 440)], (640, 480), {6: 490, 3: 490, 2: 500}, now=1.2)
    assert info_lim["at_pan_limit"] is True
    assert info_lim["at_tilt_limit"] is True

    moves_lost, info_lost = ctrl.step([], (640, 480), {6: 490, 3: 490, 2: 500}, now=2.0)
    assert moves_lost == {}
    assert info_lost["has_target"] is False


def test_camera_roll_and_id2_deviation_safety() -> None:
    cfg = CenteringConfig(
        camera_roll_deg=0.0,
        dynamic_id2_roll=True,
        id2_neutral=500,
        id2_deg_per_pulse=0.24,
        max_id2_deviation=180,
        pan_sign=1,
        tilt_sign=1,
        kp_pan=50.0,
        kp_tilt=50.0,
        max_step=40,
        min_interval_s=0.0,
    )
    ctrl = VisualServoController(cfg, mode="center")

    # ID2 shifted +375 pulses -> exceeds max_id2_deviation=180 -> refuse to move
    moves_bad, info_bad = ctrl.step(
        [_det(430, 190, 530, 290)], (640, 480), {6: 500, 3: 500, 2: 875}, now=1.0
    )
    assert moves_bad == {}
    assert str(info_bad["refused_reason"]).startswith("id2_out_of_range")

    # ID2 at +150 pulses (36 deg): horizontal offset rotates partly into tilt
    moves_ok, info_ok = ctrl.step(
        [_det(430, 190, 530, 290)], (640, 480), {6: 500, 3: 500, 2: 650}, now=1.1
    )
    assert info_ok["refused_reason"] is None
    assert info_ok["roll_deg"] == pytest.approx(36.0, abs=0.1)
    assert 3 in moves_ok


def test_target_lock_and_max_jump_guard() -> None:
    cfg = CenteringConfig(min_interval_s=0.0, max_target_jump_px=80.0, pan_sign=-1, tilt_sign=-1)
    ctrl = VisualServoController(cfg, mode="center")
    positions = {6: 500, 3: 500, 2: 500}

    first = _det(100, 200, 180, 280, conf=0.90)  # center (140, 240)
    ctrl.step([first], (640, 480), positions, now=1.0)

    near_first = _det(110, 205, 190, 285, conf=0.60)  # center (150, 245)
    far_higher_conf = _det(500, 380, 600, 460, conf=0.95)  # center (550, 420)
    _, info = ctrl.step([far_higher_conf, near_first], (640, 480), positions, now=1.1)
    assert info["target_center"] == [150.0, 245.0]

    # If the tracked pair disappears and only the distant pair remains within lost_timeout, ignore it
    moves_jump, info_jump = ctrl.step([far_higher_conf], (640, 480), positions, now=1.2)
    assert moves_jump == {}
    assert info_jump["has_target"] is False


def test_arm_worker_generation_cancel_and_error_recovery() -> None:
    class _FlakyArm(DryRunArmClient):
        def __init__(self) -> None:
            super().__init__()
            self.fail_moves = False

        def move(self, servo_id: int, pos: int, duration_ms: int = 160) -> int:
            if self.fail_moves:
                raise RuntimeError("serial timeout")
            return super().move(servo_id, pos, duration_ms)

    arm = _FlakyArm()
    worker = ArmWorker(arm, move_duration_ms=10)
    worker.start()
    try:
        assert worker.refresh_positions() is True
        gen, _, _, failed, pos_ok, pos = worker.snapshot()
        assert not failed and pos_ok and pos[6] == 500

        # Cancel bumps generation -> stale submit is dropped
        worker.cancel()
        assert worker.submit({6: 620}, gen) is False

        # Valid submit moves arm
        gen2, _, _, _, _, _ = worker.snapshot()
        assert worker.submit({6: 540}, gen2) is True
        time.sleep(0.08)
        assert arm.get_positions()[6] == 540

        # Failure sets failed=True until refresh_positions() succeeds
        arm.fail_moves = True
        gen3, _, _, _, _, _ = worker.snapshot()
        worker.submit({6: 560}, gen3)
        time.sleep(0.06)
        _, _, _, failed_now, pos_ok_now, _ = worker.snapshot()
        assert failed_now is True and pos_ok_now is False

        arm.fail_moves = False
        assert worker.home_safe(duration_ms=10) is True
        _, _, _, failed_after, pos_ok_after, pos_after = worker.snapshot()
        assert failed_after is False and pos_ok_after is True and pos_after[6] == 500
    finally:
        worker.stop()


def test_latest_mjpeg_deduplicates_repeated_frames() -> None:
    img1 = np.full((60, 80, 3), 50, dtype=np.uint8)
    img2 = np.full((60, 80, 3), 180, dtype=np.uint8)
    _, j1 = cv2.imencode(".jpg", img1)
    _, j2 = cv2.imencode(".jpg", img2)
    b1, b2 = j1.tobytes(), j2.tobytes()

    reader = LatestMJPEG("http://127.0.0.1:0/unused")
    reader._publish(b1)
    assert reader.seq == 1
    reader._publish(b1)  # identical frame must NOT bump seq
    assert reader.seq == 1
    reader._publish(b2)
    assert reader.seq == 2
    out = reader.get(last_seq=1, timeout=0.5)
    assert out is not None and out[1] == 2


def test_http_arm_client_roundtrip() -> None:
    recorded_moves: list[dict] = []

    class _FakeArmHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            if self.path == "/api/status":
                payload = {
                    "connected": True,
                    "joints": [
                        {"id": 6, "pos": 512, "min": 0, "max": 1000, "home": 500},
                        {"id": 3, "pos": 480, "min": 0, "max": 1000, "home": 500},
                        {"id": 2, "pos": 500, "min": 0, "max": 1000, "home": 500},
                    ],
                }
                body = json.dumps(payload).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/move":
                recorded_moves.append(data)
                body = json.dumps({"ok": True, "id": data["id"], "pos": data["pos"]}).encode()
            elif self.path == "/api/home":
                recorded_moves.append({"home": True})
                body = json.dumps({"ok": True}).encode()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeArmHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = HttpArmClient(f"http://127.0.0.1:{srv.server_address[1]}")
        positions = client.get_positions()
        assert positions[6] == 512
        assert positions[3] == 480
        client.move(6, 530, duration_ms=150)
        client.home(duration_ms=800)
        assert recorded_moves[0] == {"id": 6, "pos": 530, "duration_ms": 150}
        assert recorded_moves[1] == {"home": True}
    finally:
        srv.shutdown()
        srv.server_close()


def test_dual_mode_server_switches_and_enforces_optional_token() -> None:
    state = DualModeState(mode="detect")
    state.update(
        b"\xff\xd8\xff\xd9",
        [_det(100, 100, 200, 200)],
        18.5,
        12.0,
        {"mode": "detect", "centered": False, "ex": -0.5, "ey": -0.4},
    )
    home_calls: list[bool] = []
    srv = create_dual_mode_server(
        state,
        host="127.0.0.1",
        port=0,
        on_home=lambda: home_calls.append(True),
        control_token="secret123",
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Missing token rejected
        unauth_req = urllib.request.Request(
            f"{base}/control/mode",
            data=json.dumps({"mode": "center"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(unauth_req, timeout=2.0)
        assert exc_info.value.code == 401

        req = urllib.request.Request(
            f"{base}/control/mode",
            data=json.dumps({"mode": "center"}).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret123",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            res = json.loads(resp.read().decode())
        assert res["mode"] == "center"
        assert state.get_mode() == "center"

        req_home = urllib.request.Request(
            f"{base}/control/home",
            data=b"{}",
            headers={"X-Control-Token": "secret123"},
            method="POST",
        )
        with urllib.request.urlopen(req_home, timeout=2.0) as resp:
            home_res = json.loads(resp.read().decode())
        assert home_res["ok"] is True
        assert home_calls == [True]
    finally:
        srv.shutdown()
        srv.server_close()
