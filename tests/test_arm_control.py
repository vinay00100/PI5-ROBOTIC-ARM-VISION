"""Tests for Stage 5: Hiwonder xArm control sequence and safety checks."""

from __future__ import annotations

import pytest

from arm_train.arm_control import DryRunArmDriver, XArmController
from arm_train.config import ArmConfig


def test_pick_and_place_executes_ordered_motion_sequence() -> None:
    cfg = ArmConfig(backend="dry_run", settle_delay_s=0.0, move_duration_ms=250)
    driver = DryRunArmDriver()
    arm = XArmController(cfg, driver=driver)

    arm.pick_and_place(pick_x_mm=30.0, pick_y_mm=155.0, grasp_angle_deg=20.0)

    actions = [cmd.action for cmd in driver.history]
    # Must open gripper before descending, close after descending, lift before moving to place
    assert actions[0] == "home"
    open_indices = [i for i, a in enumerate(actions) if a == "open_gripper"]
    close_indices = [i for i, a in enumerate(actions) if a == "close_gripper"]
    assert len(open_indices) >= 2
    assert len(close_indices) == 1

    close_idx = close_indices[0]
    assert open_indices[0] < close_idx < open_indices[1]
    assert actions[close_idx - 1] == "move_to_pick"
    assert actions[close_idx + 1] == "lift"
    assert actions[-1] == "home"


def test_move_to_pose_validates_reachability_before_sending_servos() -> None:
    cfg = ArmConfig(backend="dry_run", settle_delay_s=0.0)
    driver = DryRunArmDriver()
    arm = XArmController(cfg, driver=driver)

    with pytest.raises(Exception):
        arm.move_to_pose(0.0, 999.0, 10.0, grasp_angle_deg=0.0)

    assert driver.history == []


def test_hiwonder_serial_packet_builder_checksum() -> None:
    from arm_train.arm_control import build_hiwonder_move_packet

    packet = build_hiwonder_move_packet([(6, 500), (5, 500)], duration_ms=1000)
    # Frame: 0x55 0x55 <len> <cmd=0x03> <count=2> <t_lo> <t_hi> (<id> <p_lo> <p_hi>)*2
    assert packet[:2] == b"\x55\x55"
    assert packet[2] == 2 * 3 + 5  # count*3 + 5
    assert packet[3] == 0x03
    assert packet[4] == 2
