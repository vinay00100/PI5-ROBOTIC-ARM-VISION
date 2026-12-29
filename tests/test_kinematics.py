"""Tests for Hiwonder xArm UNO analytical kinematics and servo pulse mapping."""

from __future__ import annotations

import pytest

from arm_train.config import ArmConfig, LinkLengthsConfig
from arm_train.kinematics import (
    ReachabilityError,
    angles_to_servo_pulses,
    forward_kinematics,
    inverse_kinematics,
)


@pytest.mark.parametrize(
    "target",
    [
        (0.0, 150.0, 20.0, 0.0),
        (60.0, 160.0, 30.0, 35.0),
        (-75.0, 140.0, 15.0, -50.0),
        (90.0, 120.0, 90.0, 80.0),
    ],
)
def test_inverse_and_forward_kinematics_roundtrip(
    target: tuple[float, float, float, float],
) -> None:
    links = LinkLengthsConfig()
    x, y, z, grasp_angle = target

    joints = inverse_kinematics(x, y, z, grasp_angle_deg=grasp_angle, links=links)
    fx, fy, fz = forward_kinematics(joints, links=links)

    assert fx == pytest.approx(x, abs=1e-4)
    assert fy == pytest.approx(y, abs=1e-4)
    assert fz == pytest.approx(z, abs=1e-4)


def test_inverse_kinematics_rejects_unreachable_target() -> None:
    links = LinkLengthsConfig()
    with pytest.raises(ReachabilityError):
        inverse_kinematics(0.0, 500.0, 20.0, links=links)


def test_angles_to_servo_pulses_clamps_and_validates() -> None:
    cfg = ArmConfig()
    joints = inverse_kinematics(40.0, 160.0, 25.0, grasp_angle_deg=25.0, links=cfg.link_lengths_mm)
    pulses = angles_to_servo_pulses(joints, cfg.servo_calibration)

    assert set(pulses.keys()) == {2, 3, 4, 5, 6}
    for sid, pulse in pulses.items():
        cal = cfg.servo_calibration[sid]
        assert cal.min_pos <= pulse <= cal.max_pos


def test_wrist_roll_compensates_base_yaw_within_90_deg() -> None:
    joints = inverse_kinematics(80.0, 80.0, 20.0, grasp_angle_deg=45.0)
    # base yaw is +45 deg, desired grasp angle is +45 deg -> wrist roll should be ~0 deg
    assert joints.base_yaw_deg == pytest.approx(45.0, abs=1e-4)
    assert joints.wrist_roll_deg == pytest.approx(0.0, abs=1e-4)
