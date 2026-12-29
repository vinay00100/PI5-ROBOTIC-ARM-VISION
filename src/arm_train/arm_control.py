"""Stage 5: Hiwonder xArm UNO hardware driver and pick-and-place controller."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from arm_train.config import ArmConfig
from arm_train.kinematics import (
    angles_to_servo_pulses,
    inverse_kinematics,
)


@dataclass(frozen=True)
class ArmCommandRecord:
    """Logged command for dry-run verification and telemetry."""

    action: str
    servos: list[tuple[int, int]]
    duration_ms: int
    pose_mm: tuple[float, float, float] | None = None


class ArmDriver(Protocol):
    """Hardware abstraction over Hiwonder xArm SDK, serial bus, or dry-run simulator."""

    def set_positions(
        self,
        servos: Sequence[tuple[int, int]],
        duration_ms: int,
        action: str = "move",
        pose_mm: tuple[float, float, float] | None = None,
    ) -> None:
        ...

    def close(self) -> None:
        ...


def build_hiwonder_move_packet(
    servos: Sequence[tuple[int, int]],
    duration_ms: int,
) -> bytes:
    """Build a Hiwonder xArm controller CMD_SERVO_MOVE (0x03) serial packet."""
    count = len(servos)
    if count == 0:
        raise ValueError("At least one servo position is required")
    duration = max(20, min(30000, int(duration_ms)))
    packet = bytearray(
        [
            0x55,
            0x55,
            count * 3 + 5,
            0x03,
            count,
            duration & 0xFF,
            (duration >> 8) & 0xFF,
        ]
    )
    for servo_id, pos in servos:
        clamped = max(0, min(1000, int(pos)))
        packet.extend([int(servo_id), clamped & 0xFF, (clamped >> 8) & 0xFF])
    return bytes(packet)


@dataclass
class DryRunArmDriver:
    """In-memory mock driver that records every command without moving hardware."""

    history: list[ArmCommandRecord] = field(default_factory=list)
    servo_state: dict[int, int] = field(default_factory=dict)

    def set_positions(
        self,
        servos: Sequence[tuple[int, int]],
        duration_ms: int,
        action: str = "move",
        pose_mm: tuple[float, float, float] | None = None,
    ) -> None:
        pairs = [(int(sid), int(pos)) for sid, pos in servos]
        for sid, pos in pairs:
            self.servo_state[sid] = pos
        self.history.append(
            ArmCommandRecord(
                action=action,
                servos=pairs,
                duration_ms=int(duration_ms),
                pose_mm=pose_mm,
            )
        )

    def close(self) -> None:
        return None


class HiwonderSDKDriver:
    """Hiwonder xArm UNO driver via `xarm.Controller` (USB HID or serial)."""

    def __init__(self, port: str = "USB") -> None:
        try:
            import xarm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Hiwonder `xarm` Python package is not installed. "
                "Install it with `pip install xarm` or use backend='dry_run' / 'xarm_serial'."
            ) from exc
        self._controller = xarm.Controller(port)

    def set_positions(
        self,
        servos: Sequence[tuple[int, int]],
        duration_ms: int,
        action: str = "move",
        pose_mm: tuple[float, float, float] | None = None,
    ) -> None:
        pairs = [(int(sid), int(pos)) for sid, pos in servos]
        self._controller.setPosition(pairs, duration=int(duration_ms), wait=True)

    def close(self) -> None:
        return None


class HiwonderSerialDriver:
    """Direct UART/USB-serial Hiwonder controller driver using pyserial."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200) -> None:
        import serial

        self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=1.0)
        time.sleep(0.2)

    def set_positions(
        self,
        servos: Sequence[tuple[int, int]],
        duration_ms: int,
        action: str = "move",
        pose_mm: tuple[float, float, float] | None = None,
    ) -> None:
        packet = build_hiwonder_move_packet(servos, duration_ms=duration_ms)
        self._serial.write(packet)
        self._serial.flush()

    def close(self) -> None:
        if self._serial.is_open:
            self._serial.close()


def create_arm_driver(config: ArmConfig) -> ArmDriver:
    """Instantiate the configured arm communication backend."""
    backend = config.backend.lower()
    if backend == "dry_run":
        return DryRunArmDriver()
    if backend == "xarm_usb":
        return HiwonderSDKDriver(port=config.port or "USB")
    if backend == "xarm_serial":
        return HiwonderSerialDriver(port=config.port, baudrate=config.baudrate)
    raise ValueError(f"Unsupported arm backend: {config.backend}")


class XArmController:
    """High-level Cartesian pick-and-place controller for the Hiwonder xArm UNO."""

    def __init__(self, config: ArmConfig | None = None, driver: ArmDriver | None = None) -> None:
        self.config = config or ArmConfig()
        self.driver = driver or create_arm_driver(self.config)

    def _wait_motion(self, duration_ms: int) -> None:
        if isinstance(self.driver, DryRunArmDriver):
            return
        time.sleep(duration_ms / 1000.0 + self.config.settle_delay_s)

    def move_to_pose(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        grasp_angle_deg: float = 0.0,
        duration_ms: int | None = None,
        action: str = "move_to_pose",
    ) -> dict[int, int]:
        """Solve IK, validate servo limits, and move the arm to (x, y, z) in mm."""
        joints = inverse_kinematics(
            x_mm,
            y_mm,
            z_mm,
            grasp_angle_deg=grasp_angle_deg,
            links=self.config.link_lengths_mm,
        )
        pulses = angles_to_servo_pulses(joints, self.config.servo_calibration)
        dur = duration_ms if duration_ms is not None else self.config.move_duration_ms
        ordered = sorted(pulses.items())
        self.driver.set_positions(
            ordered,
            duration_ms=dur,
            action=action,
            pose_mm=(float(x_mm), float(y_mm), float(z_mm)),
        )
        self._wait_motion(dur)
        return pulses

    def open_gripper(self, duration_ms: int = 500) -> None:
        self.driver.set_positions(
            [(1, self.config.gripper_open_pos)],
            duration_ms=duration_ms,
            action="open_gripper",
        )
        self._wait_motion(duration_ms)

    def close_gripper(self, duration_ms: int = 600) -> None:
        self.driver.set_positions(
            [(1, self.config.gripper_closed_pos)],
            duration_ms=duration_ms,
            action="close_gripper",
        )
        self._wait_motion(duration_ms)

    def move_home(self) -> dict[int, int]:
        hx, hy, hz = self.config.home_pose_mm
        return self.move_to_pose(hx, hy, hz, grasp_angle_deg=0.0, action="home")

    def pick_and_place(
        self,
        pick_x_mm: float,
        pick_y_mm: float,
        grasp_angle_deg: float,
        place_pose_mm: tuple[float, float, float] | None = None,
    ) -> None:
        """Execute a complete pick-and-place sequence for one tool on the tabletop."""
        px, py, pz = place_pose_mm or self.config.place_pose_mm
        approach_z = self.config.approach_height_mm
        pick_z = self.config.pick_z_mm
        lift_z = self.config.lift_z_mm

        # Validate every waypoint up front before moving hardware
        hx, hy, hz = self.config.home_pose_mm
        for wx, wy, wz, wang in (
            (hx, hy, hz, 0.0),
            (pick_x_mm, pick_y_mm, approach_z, grasp_angle_deg),
            (pick_x_mm, pick_y_mm, pick_z, grasp_angle_deg),
            (pick_x_mm, pick_y_mm, lift_z, grasp_angle_deg),
            (px, py, approach_z, 0.0),
            (px, py, pz, 0.0),
        ):
            joints = inverse_kinematics(
                wx, wy, wz, wang, links=self.config.link_lengths_mm
            )
            angles_to_servo_pulses(joints, self.config.servo_calibration)

        self.move_home()
        self.open_gripper()
        self.move_to_pose(pick_x_mm, pick_y_mm, approach_z, grasp_angle_deg, action="approach_pick")
        self.move_to_pose(pick_x_mm, pick_y_mm, pick_z, grasp_angle_deg, action="move_to_pick")
        self.close_gripper()
        self.move_to_pose(pick_x_mm, pick_y_mm, lift_z, grasp_angle_deg, action="lift")
        self.move_to_pose(px, py, approach_z, 0.0, action="approach_place")
        self.move_to_pose(px, py, pz, 0.0, action="move_to_place")
        self.open_gripper()
        self.move_to_pose(px, py, approach_z, 0.0, action="retract_place")
        self.move_home()

    def close(self) -> None:
        self.driver.close()
