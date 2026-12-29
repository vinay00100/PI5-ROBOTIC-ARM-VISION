"""Closed-loop visual servoing controller for centering pliers with ID2-mounted camera."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass
class CenteringConfig:
    """Tuning parameters for ID2-mounted camera visual centering on Hiwonder xArm."""

    pan_servo_id: int = 6          # Base yaw (left/right)
    tilt_servo_id: int = 3         # Wrist pitch (up/down)
    camera_mount_servo_id: int = 2 # Wrist roll where camera is mounted
    camera_roll_deg: float = 0.0   # Base static camera mount roll on ID 2
    dynamic_id2_roll: bool = True  # Add (id2_pos - id2_neutral) * id2_deg_per_pulse
    id2_neutral: int = 500
    id2_deg_per_pulse: float = 0.24
    id2_roll_sign: int = 1
    max_id2_deviation: int | None = 180  # Refuse centering if ID 2 rolled too far from neutral
    pan_sign: int = -1
    tilt_sign: int = -1
    kp_pan: float = 35.0
    kp_tilt: float = 30.0
    max_step: int = 8              # Conservative default for safe live first runs
    deadband_x: float = 0.06       # Legacy symmetric fallback if enter/exit omitted
    deadband_y: float = 0.06
    deadband_enter_x: float | None = 0.05  # Stop moving once within +-5%
    deadband_enter_y: float | None = 0.05
    deadband_exit_x: float | None = 0.09   # Start moving once outside +-9%
    deadband_exit_y: float | None = 0.09
    move_duration_ms: int = 160
    min_interval_s: float = 0.09
    lost_timeout_s: float = 0.6
    max_target_jump_px: float = 160.0
    pan_limits: tuple[int, int] = (100, 900)
    tilt_limits: tuple[int, int] = (150, 850)
    target_class: str = "Pliers"


class VisualServoController:
    """Computes safe, rate-limited pan/tilt servo commands from raw Pliers bounding boxes."""

    def __init__(self, config: CenteringConfig | None = None, mode: str = "detect") -> None:
        if mode not in ("detect", "center"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.config = config or CenteringConfig()
        self.mode = mode
        self._last_target_center: tuple[float, float] | None = None
        self._last_seen_ts: float = 0.0
        self._last_cmd_ts: float = 0.0
        self._in_deadband: bool = False

    def reset(self) -> None:
        """Clear target lock and hysteresis state (call on mode transitions)."""
        self._last_target_center = None
        self._last_seen_ts = 0.0
        self._last_cmd_ts = 0.0
        self._in_deadband = False

    def set_mode(self, mode: str) -> str:
        if mode not in ("detect", "center"):
            raise ValueError(f"Unsupported mode: {mode}")
        if mode != self.mode:
            self.mode = mode
            self.reset()
        return self.mode

    def _effective_deadband(self) -> tuple[float, float, float, float]:
        enter_x = (
            self.config.deadband_x
            if self.config.deadband_enter_x is None
            else self.config.deadband_enter_x
        )
        enter_y = (
            self.config.deadband_y
            if self.config.deadband_enter_y is None
            else self.config.deadband_enter_y
        )
        exit_x = (
            self.config.deadband_x
            if self.config.deadband_exit_x is None
            else self.config.deadband_exit_x
        )
        exit_y = (
            self.config.deadband_y
            if self.config.deadband_exit_y is None
            else self.config.deadband_exit_y
        )
        return (
            float(enter_x),
            float(enter_y),
            max(float(enter_x), float(exit_x)),
            max(float(enter_y), float(exit_y)),
        )

    def _effective_roll_deg(self, current_positions: dict[int, int]) -> tuple[float, str | None]:
        base = float(self.config.camera_roll_deg)
        id2_id = self.config.camera_mount_servo_id
        if id2_id not in current_positions:
            return base, None

        id2_pos = int(current_positions[id2_id])
        dev = id2_pos - int(self.config.id2_neutral)
        if self.config.max_id2_deviation is not None and abs(dev) > int(
            self.config.max_id2_deviation
        ):
            return base, f"id2_out_of_range({id2_pos})"

        if self.config.dynamic_id2_roll:
            return base + (
                int(self.config.id2_roll_sign) * dev * float(self.config.id2_deg_per_pulse)
            ), None
        return base, None

    def _select_target(self, detections: list[dict[str, Any]]) -> dict[str, Any] | None:
        candidates = [
            d
            for d in detections
            if not self.config.target_class
            or str(d.get("class_name", "")).lower() == self.config.target_class.lower()
        ]
        if not candidates:
            return None

        if self._last_target_center is not None:
            lx, ly = self._last_target_center
            best = min(
                candidates,
                key=lambda d: math.hypot(
                    ((d["bbox"][0] + d["bbox"][2]) * 0.5) - lx,
                    ((d["bbox"][1] + d["bbox"][3]) * 0.5) - ly,
                ),
            )
            bx = (best["bbox"][0] + best["bbox"][2]) * 0.5
            by = (best["bbox"][1] + best["bbox"][3]) * 0.5
            dist = math.hypot(bx - lx, by - ly)
            if self.config.max_target_jump_px > 0 and dist > self.config.max_target_jump_px:
                return None
            return best

        return max(candidates, key=lambda d: float(d.get("confidence", 0.0)))

    def step(
        self,
        detections: list[dict[str, Any]],
        frame_size: tuple[int, int],
        current_positions: dict[int, int],
        now: float | None = None,
        allow_commands: bool = True,
    ) -> tuple[dict[int, int], dict[str, Any]]:
        now_ts = time.monotonic() if now is None else float(now)
        w, h = int(frame_size[0]), int(frame_size[1])
        target = self._select_target(detections)

        if target is None:
            if (now_ts - self._last_seen_ts) > self.config.lost_timeout_s:
                self._last_target_center = None
                self._in_deadband = False
            return {}, {
                "mode": self.mode,
                "has_target": False,
                "centered": False,
                "ex": 0.0,
                "ey": 0.0,
                "target_center": None,
                "pan_servo_id": self.config.pan_servo_id,
                "tilt_servo_id": self.config.tilt_servo_id,
                "camera_mount_servo_id": self.config.camera_mount_servo_id,
                "at_pan_limit": False,
                "at_tilt_limit": False,
                "refused_reason": None,
                "commands": {},
            }

        x1, y1, x2, y2 = target["bbox"]
        cx = (float(x1) + float(x2)) * 0.5
        cy = (float(y1) + float(y2)) * 0.5
        self._last_target_center = (cx, cy)
        self._last_seen_ts = now_ts

        raw_ex = (cx - w * 0.5) / max(w * 0.5, 1.0)
        raw_ey = (cy - h * 0.5) / max(h * 0.5, 1.0)

        roll_deg, refused_reason = self._effective_roll_deg(current_positions)
        theta = math.radians(roll_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        ex = raw_ex * cos_t - raw_ey * sin_t
        ey = raw_ex * sin_t + raw_ey * cos_t

        enter_x, enter_y, exit_x, exit_y = self._effective_deadband()
        if self._in_deadband:
            if abs(ex) > exit_x or abs(ey) > exit_y:
                self._in_deadband = False
        else:
            if abs(ex) <= enter_x and abs(ey) <= enter_y:
                self._in_deadband = True

        centered = self._in_deadband
        commands: dict[int, int] = {}

        pan_id = self.config.pan_servo_id
        tilt_id = self.config.tilt_servo_id
        cur_pan = int(current_positions.get(pan_id, 500))
        cur_tilt = int(current_positions.get(tilt_id, 500))
        at_pan_limit = cur_pan <= self.config.pan_limits[0] or cur_pan >= self.config.pan_limits[1]
        at_tilt_limit = cur_tilt <= self.config.tilt_limits[0] or cur_tilt >= self.config.tilt_limits[1]

        if (
            self.mode == "center"
            and allow_commands
            and refused_reason is None
            and not centered
            and (now_ts - self._last_cmd_ts) >= self.config.min_interval_s
        ):
            if abs(ex) > enter_x:
                d_pan = int(round(self.config.pan_sign * self.config.kp_pan * ex))
                d_pan = _clamp(d_pan, -self.config.max_step, self.config.max_step)
                new_pan = _clamp(cur_pan + d_pan, *self.config.pan_limits)
                if new_pan != cur_pan:
                    commands[pan_id] = new_pan

            if abs(ey) > enter_y:
                d_tilt = int(round(self.config.tilt_sign * self.config.kp_tilt * ey))
                d_tilt = _clamp(d_tilt, -self.config.max_step, self.config.max_step)
                new_tilt = _clamp(cur_tilt + d_tilt, *self.config.tilt_limits)
                if new_tilt != cur_tilt:
                    commands[tilt_id] = new_tilt

            if commands:
                self._last_cmd_ts = now_ts

        return commands, {
            "mode": self.mode,
            "has_target": True,
            "centered": centered,
            "ex": round(ex, 4),
            "ey": round(ey, 4),
            "roll_deg": round(roll_deg, 2),
            "target_center": [round(cx, 1), round(cy, 1)],
            "pan_servo_id": pan_id,
            "tilt_servo_id": tilt_id,
            "camera_mount_servo_id": self.config.camera_mount_servo_id,
            "at_pan_limit": at_pan_limit,
            "at_tilt_limit": at_tilt_limit,
            "refused_reason": refused_reason,
            "commands": commands,
        }


def draw_centering_hud(
    frame: np.ndarray,
    tracking: dict[str, Any],
    deadband_x: float = 0.05,
    deadband_y: float = 0.05,
    positions: dict[int, int] | None = None,
) -> np.ndarray:
    """Draw crosshair, deadband box, centering vector, and mode status on a frame."""
    h, w = frame.shape[:2]
    cx0, cy0 = w // 2, h // 2
    dx, dy = int(deadband_x * w * 0.5), int(deadband_y * h * 0.5)

    centered = bool(tracking.get("centered", False))
    box_color = (0, 220, 90) if centered else (0, 200, 255)
    cv2.rectangle(frame, (cx0 - dx, cy0 - dy), (cx0 + dx, cy0 + dy), box_color, 1)
    cv2.line(frame, (cx0 - 12, cy0), (cx0 + 12, cy0), box_color, 1)
    cv2.line(frame, (cx0, cy0 - 12), (cx0, cy0 + 12), box_color, 1)

    tc = tracking.get("target_center")
    if tc is not None:
        tx, ty = int(round(tc[0])), int(round(tc[1]))
        cv2.circle(frame, (tx, ty), 5, (0, 255, 255), -1)
        cv2.line(frame, (tx, ty), (cx0, cy0), box_color, 2)

    mode = str(tracking.get("mode", "detect")).upper()
    if mode == "CENTER":
        refused = tracking.get("refused_reason")
        if refused:
            label = f"MODE: ARM CENTER PAUSED ({refused})"
            color = (0, 120, 255)
        elif tracking.get("at_tilt_limit") or tracking.get("at_pan_limit"):
            label = "MODE: ARM CENTER | AT SERVO LIMIT"
            color = (0, 165, 255)
        else:
            label = f"MODE: ARM CENTER (ID2 CAM) | CENTERED={centered}"
            color = (0, 230, 120) if centered else (40, 200, 255)
    else:
        label = "MODE: DETECT ONLY (PI + CAM)"
        color = (220, 220, 220)
    cv2.putText(frame, label, (10, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    if positions:
        p6 = positions.get(6, "-")
        p3 = positions.get(3, "-")
        p2 = positions.get(2, "-")
        err = f"ex={tracking.get('ex', 0.0):+.2f} ey={tracking.get('ey', 0.0):+.2f}"
        cv2.putText(
            frame,
            f"ID6:{p6} ID3:{p3} ID2:{p2} | {err}",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
        )
    return frame
