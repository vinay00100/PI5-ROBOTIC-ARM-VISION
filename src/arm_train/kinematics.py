"""Analytical kinematics and servo pulse conversion for Hiwonder xArm UNO / 1S."""

from __future__ import annotations

import math
from dataclasses import dataclass

from arm_train.config import LinkLengthsConfig, ServoCalibration
from arm_train.detector import normalize_axis_angle


class ReachabilityError(ValueError):
    """Raised when a Cartesian target or joint angle exceeds arm limits."""


@dataclass(frozen=True)
class JointAngles:
    """Joint angles in degrees for the 5-DOF arm (excluding gripper)."""

    base_yaw_deg: float
    shoulder_deg: float
    elbow_deg: float
    wrist_pitch_deg: float
    wrist_roll_deg: float


def inverse_kinematics(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    grasp_angle_deg: float = 0.0,
    approach_pitch_deg: float = -90.0,
    links: LinkLengthsConfig | None = None,
) -> JointAngles:
    """Solve elbow-up analytical IK for a target (x, y, z) in mm.

    Coordinate frame:
      +Y: forward from arm base, +X: right, +Z: up from tabletop.
      approach_pitch_deg=-90 points the gripper straight down (-Z).
    """
    cfg = links or LinkLengthsConfig()
    l0 = cfg.base_height
    l1 = cfg.upper_arm
    l2 = cfg.forearm
    l3 = cfg.wrist_to_tip

    r_target = math.hypot(x_mm, y_mm)
    base_yaw_deg = math.degrees(math.atan2(x_mm, y_mm))

    # Angle of wrist-to-tip measured from +Z toward +r (90 - pitch -> 180 deg for -90 pitch)
    tip_angle_from_up_rad = math.radians(90.0 - approach_pitch_deg)
    r_wrist = r_target - l3 * math.sin(tip_angle_from_up_rad)
    z_wrist = z_mm - l3 * math.cos(tip_angle_from_up_rad)

    dz = z_wrist - l0
    d = math.hypot(r_wrist, dz)
    if d < abs(l1 - l2) + 1e-6 or d > (l1 + l2) - 1e-6:
        raise ReachabilityError(
            f"Target ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm is outside reach "
            f"(wrist distance d={d:.1f} mm, valid [{abs(l1 - l2):.1f}, {l1 + l2:.1f}] mm)"
        )

    cos_shoulder_offset = max(
        -1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d))
    )
    cos_elbow_inner = max(
        -1.0, min(1.0, (l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2))
    )

    alpha = math.atan2(dz, r_wrist)
    beta = math.acos(cos_shoulder_offset)
    # Shoulder angle measured from +Z (vertical up) forward toward +r (elbow-up solution)
    theta1_rad = (math.pi / 2.0) - (alpha + beta)
    # Elbow bend measured forward/downward relative to upper arm
    theta2_rad = math.pi - math.acos(cos_elbow_inner)
    # Wrist pitch relative to forearm so end-effector points along tip_angle_from_up_rad
    theta3_rad = tip_angle_from_up_rad - (theta1_rad + theta2_rad)

    wrist_roll_deg = normalize_axis_angle(grasp_angle_deg - base_yaw_deg)

    return JointAngles(
        base_yaw_deg=base_yaw_deg,
        shoulder_deg=math.degrees(theta1_rad),
        elbow_deg=math.degrees(theta2_rad),
        wrist_pitch_deg=math.degrees(theta3_rad),
        wrist_roll_deg=wrist_roll_deg,
    )


def forward_kinematics(
    joints: JointAngles,
    links: LinkLengthsConfig | None = None,
) -> tuple[float, float, float]:
    """Compute end-effector (x_mm, y_mm, z_mm) from joint angles."""
    cfg = links or LinkLengthsConfig()
    t1 = math.radians(joints.shoulder_deg)
    t12 = t1 + math.radians(joints.elbow_deg)
    t123 = t12 + math.radians(joints.wrist_pitch_deg)

    r = (
        cfg.upper_arm * math.sin(t1)
        + cfg.forearm * math.sin(t12)
        + cfg.wrist_to_tip * math.sin(t123)
    )
    z = (
        cfg.base_height
        + cfg.upper_arm * math.cos(t1)
        + cfg.forearm * math.cos(t12)
        + cfg.wrist_to_tip * math.cos(t123)
    )
    yaw = math.radians(joints.base_yaw_deg)
    x = r * math.sin(yaw)
    y = r * math.cos(yaw)
    return (x, y, z)


def angles_to_servo_pulses(
    joints: JointAngles,
    calibration: dict[int, ServoCalibration],
) -> dict[int, int]:
    """Convert JointAngles (deg) into validated Hiwonder bus-servo pulse units (0-1000)."""
    joint_map = {
        6: joints.base_yaw_deg,
        5: joints.shoulder_deg,
        4: joints.elbow_deg,
        3: joints.wrist_pitch_deg,
        2: joints.wrist_roll_deg,
    }
    pulses: dict[int, int] = {}
    for servo_id, angle_deg in joint_map.items():
        cal = calibration[servo_id]
        raw = int(round(cal.center + angle_deg * cal.scale))
        if raw < cal.min_pos or raw > cal.max_pos:
            raise ReachabilityError(
                f"Servo {servo_id} pulse {raw} (from {angle_deg:.1f} deg) "
                f"exceeds limits [{cal.min_pos}, {cal.max_pos}]"
            )
        pulses[servo_id] = raw
    return pulses
