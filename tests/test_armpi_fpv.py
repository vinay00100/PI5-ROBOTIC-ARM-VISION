"""TDD tests for Hiwonder ArmPi-FPV exact dimensions, IK, motion planning, and pick-only trajectory."""

from __future__ import annotations

import math

import pytest

from arm_train.armpi_fpv import (
    BASE_HEIGHT_MM,
    CAMERA_OFFSET_FROM_WRIST_MM,
    LINK1_MM,
    LINK2_MM,
    LINK3_MM,
    TOOL_LINK_MM,
    WRIST_TO_TIP_MM,
    ArmPiFPVPickPlanner,
    GraspCandidate,
    GripperLaneSpec,
    PickConfig,
    calibrate_zero_reference_lane,
    compute_matched_roll_from_zero_lane,
    compute_parallax_hover_px,
    deg_to_pulse,
    detect_foreground_handle_box,
    detect_foreground_joint_box,
    detect_plier_handles,
    detect_plier_joint,
    estimate_plier_pose_in_bbox,
    forward_kinematics_mm,
    interpolate_linear_z_trajectory,
    interpolate_scurve_joint_steps,
    lane_centering_step_mm,
    pulse_to_deg,
    read_hardware_positions,
    search_kinematics_solutions,
    select_master_grasp,
    smooth_axis_angles_deg,
    track_gripper_tips_and_lane,
    verify_pliers_picked,
    wait_for_servo_settle,
)
from arm_train.kinematics import ReachabilityError


def test_exact_urdf_dimensions_and_transform_pulse_mapping() -> None:
    assert BASE_HEIGHT_MM == pytest.approx(64.605, abs=1e-3)
    assert LINK1_MM == pytest.approx(100.48, abs=1e-3)
    assert LINK2_MM == pytest.approx(94.714, abs=1e-3)
    assert LINK3_MM == pytest.approx(50.71, abs=1e-3)
    assert TOOL_LINK_MM == pytest.approx(112.60, abs=1e-3)
    assert WRIST_TO_TIP_MM == pytest.approx(163.31, abs=1e-3)
    assert CAMERA_OFFSET_FROM_WRIST_MM == pytest.approx((0.0, -42.169, 46.483), abs=1e-3)

    # Transform.py maps: 500 -> 0 deg for Base/Elbow/Roll, 500 -> -90 deg for Shoulder/Pitch
    assert pulse_to_deg(6, 500) == pytest.approx(0.0)
    assert pulse_to_deg(5, 500) == pytest.approx(-90.0)
    assert pulse_to_deg(4, 500) == pytest.approx(0.0)
    assert pulse_to_deg(3, 500) == pytest.approx(-90.0)
    assert pulse_to_deg(2, 500) == pytest.approx(0.0)

    for sid in (6, 5, 4, 3, 2):
        deg = pulse_to_deg(sid, 620)
        assert deg_to_pulse(sid, deg) == 620


@pytest.mark.parametrize(
    ("x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg"),
    [
        (0.0, 145.0, 20.0, -90.0, 0.0),
        (55.0, 155.0, 15.0, -85.0, 25.0),
        (-60.0, 140.0, 35.0, -75.0, -30.0),
        (0.0, 210.0, 10.0, -60.0, 15.0),
    ],
)
def test_ik_and_fk_roundtrip_matches_urdf_geometry(
    x_mm: float, y_mm: float, z_mm: float, pitch_deg: float, roll_deg: float
) -> None:
    sol = search_kinematics_solutions(
        x_mm,
        y_mm,
        z_mm,
        target_pitch_deg=pitch_deg,
        pitch_range=(pitch_deg - 20.0, pitch_deg + 20.0),
        roll_deg=roll_deg,
    )
    fk = forward_kinematics_mm(sol.pulses)
    assert fk["x"] == pytest.approx(x_mm, abs=1.0)
    assert fk["y"] == pytest.approx(y_mm, abs=1.0)
    assert fk["z"] == pytest.approx(z_mm, abs=1.0)
    assert fk["pitch"] == pytest.approx(sol.pitch_deg, abs=1.0)
    assert math.isfinite(fk["roll"])


def test_pitch_range_search_finds_closest_reachable_pitch_when_vertical_unreacheable() -> None:
    # Far forward (y=245mm, z=15mm) cannot be reached straight down (-90),
    # so Hiwonder pitch_range search finds a shallower valid pitch cleanly.
    sol = search_kinematics_solutions(
        0.0,
        245.0,
        15.0,
        target_pitch_deg=-90.0,
        pitch_range=(-110.0, -20.0),
        roll_deg=0.0,
    )
    fk = forward_kinematics_mm(sol.pulses)
    assert fk["y"] == pytest.approx(245.0, abs=1.2)
    assert fk["z"] == pytest.approx(15.0, abs=1.2)
    assert sol.pitch_deg > -90.0


def test_pick_planner_prevalidates_waypoints_and_builds_pick_only_steps() -> None:
    planner = ArmPiFPVPickPlanner(PickConfig(servo_trim={6: 5, 1: 0}))
    plan = planner.build_pick_plan(
        x_mm=20.0,
        y_mm=165.0,
        z_mm=15.0,
        grasp_angle_deg=25.0,
        current_pulses={6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 350},
    )

    actions = [step.name for step in plan.steps]
    assert actions == [
        "open_and_aim_base",
        "approach_above",
        "descend_to_grasp",
        "align_wrist_roll",
        "pre_close_gripper",
        "close_gripper",
        "lift_plier",
        "carry_retract",
    ]
    # Verify per-servo trim applied and gripper closed safely within [300, 640]
    assert plan.steps[-3].targets[1] <= 640
    assert plan.steps[-1].targets == {2: 500, 3: 80, 4: 825, 5: 625}
    assert any(6 in step.targets for step in plan.steps[:2])

    with pytest.raises(ReachabilityError):
        planner.build_pick_plan(x_mm=0.0, y_mm=600.0, z_mm=10.0)


def test_inverted_servo_direction_flips_pulses_and_preserves_fk_ik_roundtrip() -> None:
    dirs = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    # Base +yaw (+24 deg) with inverted ID6 -> 400 (instead of 600)
    assert deg_to_pulse(6, 24.0, direction=-1) == 400
    assert pulse_to_deg(6, 400, direction=-1) == pytest.approx(24.0)

    # Carry pose {2: 500, 3: 80, 4: 825, 5: 625, 6: 500} with ID3 inverted looks forward-down (-58.8 deg)
    carry_fk = forward_kinematics_mm({6: 500, 5: 625, 4: 825, 3: 80, 2: 500}, servo_direction=dirs)
    assert carry_fk["pitch"] == pytest.approx(-58.8, abs=0.5)

    sol = search_kinematics_solutions(
        17.0,
        172.0,
        15.0,
        target_pitch_deg=-84.0,
        pitch_range=(-110.0, -30.0),
        roll_deg=0.0,
        servo_direction=dirs,
    )
    assert sol.pulses[6] < 500  # +X right turns ID6 < 500 when inverted
    assert sol.pulses[3] < 500  # downward pitch bends ID3 < 500 when inverted
    fk = forward_kinematics_mm(sol.pulses, servo_direction=dirs)
    assert fk["x"] == pytest.approx(17.0, abs=1.0)
    assert fk["y"] == pytest.approx(172.0, abs=1.0)
    assert fk["z"] == pytest.approx(15.0, abs=1.0)


@pytest.mark.parametrize(
    ("img_major_deg", "expected_roll_deg"),
    [
        (-90.0, 0.0),
        (-55.0, 35.0),
        (50.0, -40.0),
    ],
)
def test_estimate_plier_pose_in_bbox_extracts_orientation_and_center(
    img_major_deg: float, expected_roll_deg: float
) -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    cx, cy = 320.0, 260.0
    rad = math.radians(img_major_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux

    # Synthetic Bosch-like pliers: two dark handles + silver steel head against white tabletop
    pts_left = np.array(
        [
            [cx - 85 * ux - 22 * vx, cy - 85 * uy - 22 * vy],
            [cx + 15 * ux - 12 * vx, cy + 15 * uy - 12 * vy],
        ],
        dtype=np.int32,
    )
    pts_right = np.array(
        [
            [cx - 85 * ux + 22 * vx, cy - 85 * uy + 22 * vy],
            [cx + 15 * ux + 12 * vx, cy + 15 * uy + 12 * vy],
        ],
        dtype=np.int32,
    )
    pts_head = np.array(
        [
            [cx + 15 * ux, cy + 15 * uy],
            [cx + 95 * ux, cy + 95 * uy],
        ],
        dtype=np.int32,
    )
    cv2.line(frame, tuple(pts_left[0]), tuple(pts_left[1]), (25, 25, 25), 18)
    cv2.line(frame, tuple(pts_right[0]), tuple(pts_right[1]), (25, 25, 25), 18)
    cv2.line(frame, tuple(pts_head[0]), tuple(pts_head[1]), (145, 145, 150), 26)

    bbox = (170.0, 110.0, 470.0, 410.0)
    pose = estimate_plier_pose_in_bbox(frame, bbox)
    assert pose is not None
    assert pose.grasp_px[0] == pytest.approx(cx, abs=25.0)
    assert pose.grasp_px[1] == pytest.approx(cy, abs=25.0)
    assert pose.roll_deg == pytest.approx(expected_roll_deg, abs=10.0)


def test_estimate_plier_pose_in_bbox_ignores_dark_offtable_corner() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Pitch-black off-table floor corner covering top-left of bbox
    cv2.fillPoly(frame, [np.array([[0, 0], [320, 0], [120, 340], [0, 340]], dtype=np.int32)], (8, 8, 8))

    cx, cy = 320.0, 265.0
    rad = math.radians(-50.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    cv2.line(frame, (int(cx - 85 * ux - 18 * vx), int(cy - 85 * uy - 18 * vy)), (int(cx + 15 * ux - 10 * vx), int(cy + 15 * uy - 10 * vy)), (22, 24, 22), 16)
    cv2.line(frame, (int(cx - 85 * ux + 18 * vx), int(cy - 85 * uy + 18 * vy)), (int(cx + 15 * ux + 10 * vx), int(cy + 15 * uy + 10 * vy)), (22, 24, 22), 16)
    cv2.line(frame, (int(cx + 15 * ux), int(cy + 15 * uy)), (int(cx + 95 * ux), int(cy + 95 * uy)), (150, 150, 155), 24)

    pose = estimate_plier_pose_in_bbox(frame, (140.0, 140.0, 480.0, 440.0))
    assert pose is not None
    assert pose.roll_deg == pytest.approx(40.0, abs=15.0)


def test_lane_centering_step_mm_guides_pliers_into_gripper_tips_lane() -> None:
    lane = GripperLaneSpec(left_tip_x=140.0, right_tip_x=500.0, tips_y=455.0, target_x=320.0, target_y=395.0)

    # Inside tolerance -> no motion, centered=True
    dx, dy, centered = lane_centering_step_mm((328.0, 386.0), lane, tol_px=18.0)
    assert (dx, dy, centered) == (0.0, 0.0, True)

    # Pliers upper-right of lane target -> move +X (right) and +Y (forward), clamped
    dx, dy, centered = lane_centering_step_mm((440.0, 220.0), lane, gain_mm_per_px=0.28, max_step_mm=24.0)
    assert centered is False
    assert dx == pytest.approx(24.0)
    assert dy == pytest.approx(24.0)

    # Moderate left/below offset -> proportional -X and -Y
    dx2, dy2, centered2 = lane_centering_step_mm((290.0, 425.0), lane, gain_mm_per_px=0.25, max_step_mm=24.0, tol_px=18.0)
    assert centered2 is False
    assert dx2 == pytest.approx(-7.5)
    assert dy2 == pytest.approx(-7.5)


def test_track_gripper_tips_and_lane_tracks_opening_closing_and_rotation() -> None:
    import cv2
    import numpy as np

    blank = np.full((480, 640, 3), 235, dtype=np.uint8)
    lane_open = track_gripper_tips_and_lane(blank, id1_pulse=300, id2_pulse=500)
    lane_mid = track_gripper_tips_and_lane(blank, id1_pulse=540, id2_pulse=500)
    lane_closed = track_gripper_tips_and_lane(blank, id1_pulse=620, id2_pulse=500)

    assert lane_open.lane_width_px > lane_mid.lane_width_px > lane_closed.lane_width_px
    assert lane_open.forward_unit == pytest.approx((0.0, -1.0), abs=0.05)
    assert lane_open.lane_axis_deg == pytest.approx(-90.0, abs=3.0)

    # Synthetic visible dark jaw pads with bright pivot screws slightly shifted -> visual lock pulls tips
    vis_frame = blank.copy()
    cv2.circle(vis_frame, (162, 444), 22, (20, 20, 20), -1)
    cv2.circle(vis_frame, (162, 444), 5, (220, 220, 220), -1)
    cv2.circle(vis_frame, (430, 442), 22, (20, 20, 20), -1)
    cv2.circle(vis_frame, (430, 442), 5, (220, 220, 220), -1)
    lane_vis = track_gripper_tips_and_lane(vis_frame, id1_pulse=300, id2_pulse=500)
    assert lane_vis.visual_lock_left is True
    assert lane_vis.visual_lock_right is True
    assert lane_vis.left_tip_px[0] < 170.0
    assert lane_vis.right_tip_px[0] > 425.0

    # Rotating ID2 clockwise (+125 pulses = +30 deg) tilts forward lane clockwise (-90 -> -60 deg)
    lane_rot = track_gripper_tips_and_lane(blank, id1_pulse=300, id2_pulse=625)
    assert lane_rot.lane_axis_deg == pytest.approx(-60.0, abs=4.0)
    assert lane_rot.forward_unit[0] > 0.35
    assert lane_rot.forward_unit[1] < -0.75

    # TrackedGripperLane works seamlessly with lane_centering_step_mm
    dx, dy, centered = lane_centering_step_mm((lane_rot.target_px[0] + 40.0, lane_rot.target_px[1] - 30.0), lane_rot)
    assert centered is False
    assert dx > 0.0
    assert dy > 0.0


def test_calibrate_zero_reference_lane_labels_tips_and_matches_plier_orientation() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Synthetic ID2=500, ID1=300 zero-reference open jaw pads slightly offset from defaults
    cv2.circle(frame, (158, 448), 22, (20, 20, 20), -1)
    cv2.circle(frame, (158, 448), 5, (225, 225, 225), -1)
    cv2.circle(frame, (434, 440), 22, (20, 20, 20), -1)
    cv2.circle(frame, (434, 440), 5, (225, 225, 225), -1)

    from arm_train.detector import normalize_axis_angle

    spec = calibrate_zero_reference_lane(frame, base_spec=GripperLaneSpec(hover_forward_px=56.0))
    assert spec.left_tip_x == pytest.approx(158.0, abs=4.0)
    assert spec.right_tip_x == pytest.approx(434.0, abs=4.0)
    assert spec.target_x == pytest.approx(296.0, abs=4.0)
    assert normalize_axis_angle(spec.zero_axis_deg + 90.0) == pytest.approx(-1.66, abs=2.0)

    # Matching pliers tilted to -50 deg against this calibrated zero reference lane
    roll = compute_matched_roll_from_zero_lane(-50.0, spec)
    assert roll == pytest.approx(41.66, abs=2.0)

    # Verify zero_axis_deg wraps cleanly without flipping left/right tips
    lane = track_gripper_tips_and_lane(None, id1_pulse=300, id2_pulse=500, lane_spec=spec)
    assert lane.left_tip_px[0] < lane.right_tip_px[0]


def test_detect_plier_handles_picks_closest_handle_with_side_hysteresis() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Draw pliers with distinct silver head at top (y=100..190) and two separated dark handles below (y=190..390)
    cv2.line(frame, (320, 100), (320, 195), (150, 150, 155), 32)
    cv2.line(frame, (310, 195), (275, 385), (22, 22, 22), 20)  # Left handle (~290, 290)
    cv2.line(frame, (330, 195), (365, 385), (22, 22, 22), 20)  # Right handle (~350, 290)

    bbox = (230.0, 90.0, 410.0, 400.0)
    # Closer to right handle (380, 400) -> selects right handle
    res_right = detect_plier_handles(frame, bbox, target_px=(380.0, 400.0))
    assert res_right is not None
    assert len(res_right.handles) == 2
    assert res_right.selected.center_px[0] > 320.0

    # Closer to left handle (250, 400) -> selects left handle
    res_left = detect_plier_handles(frame, bbox, target_px=(250.0, 400.0))
    assert res_left is not None
    assert res_left.selected.center_px[0] < 320.0

    # Slight jitter near midpoint (322, 400) with preferred_side locked to left keeps left handle
    res_hold = detect_plier_handles(
        frame, bbox, target_px=(325.0, 400.0), preferred_side=res_left.selected.side
    )
    assert res_hold is not None
    assert res_hold.selected.side == res_left.selected.side


def test_detect_plier_handles_detects_bright_orange_handles_over_dark_jaws() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Dark steel jaws at top (y=100..190) and bright red/orange handles below (y=190..390)
    cv2.line(frame, (320, 100), (320, 190), (25, 25, 28), 32)
    cv2.line(frame, (310, 190), (265, 385), (45, 75, 245), 22)
    cv2.line(frame, (330, 190), (375, 385), (45, 75, 245), 22)

    res = detect_plier_handles(frame, (220.0, 90.0, 420.0, 400.0), target_px=(296.0, 412.0))
    assert res is not None
    assert len(res.handles) == 2
    assert res.selected.center_px[1] > 210.0  # must select the orange handles, not the dark jaws

    # Wide-flared horizontal orange cutters (matches real ~310px-tall flared handle geometry)
    wide = np.full((480, 640, 3), 235, dtype=np.uint8)
    cv2.line(wide, (470, 225), (565, 215), (25, 25, 28), 32)  # dark jaws on right
    cv2.line(wide, (470, 225), (195, 160), (45, 75, 245), 22)  # wide upper orange handle
    cv2.line(wide, (470, 245), (200, 430), (45, 75, 245), 22)  # wide lower orange handle
    res_wide = detect_plier_handles(wide, (145.0, 145.0, 580.0, 445.0), target_px=(296.0, 414.0))
    assert res_wide is not None
    assert res_wide.selected.center_px[0] < 440.0  # must select orange handle, not dark jaws on right!


def test_interpolate_linear_z_trajectory_keeps_vertical_path_and_smooth_pitch() -> None:
    dirs = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    start_sol = search_kinematics_solutions(
        25.0,
        185.0,
        52.0,
        target_pitch_deg=-88.0,
        pitch_range=(-110.0, -25.0),
        roll_deg=10.0,
        servo_direction=dirs,
    )
    waypoints = interpolate_linear_z_trajectory(
        x_mm=25.0,
        y_mm=185.0,
        z_start_mm=52.0,
        z_end_mm=2.0,
        num_steps=4,
        target_pitch_deg=start_sol.pitch_deg,
        pitch_range=(-110.0, -25.0),
        roll_deg=10.0,
        current_pulses=start_sol.pulses,
        servo_direction=dirs,
    )
    assert len(waypoints) == 4
    zs = []
    prev_pitch = start_sol.pitch_deg
    for wp in waypoints:
        fk = forward_kinematics_mm(wp.pulses, servo_direction=dirs)
        assert fk["x"] == pytest.approx(25.0, abs=1.2)
        assert fk["y"] == pytest.approx(185.0, abs=1.2)
        zs.append(fk["z"])
        assert abs(wp.pitch_deg - prev_pitch) <= 12.0
        prev_pitch = wp.pitch_deg
    assert zs[0] > zs[1] > zs[2] > zs[3]
    assert zs[-1] == pytest.approx(2.0, abs=1.2)


def test_lane_centering_step_mm_rotates_by_base_yaw() -> None:
    lane = GripperLaneSpec(left_tip_x=172.0, right_tip_x=420.0, tips_y=446.0, target_x=296.0, target_y=390.0)
    # Purely rightward image offset (+100 px) when arm is yawed +35 deg right (+X/+Y quadrant):
    # camera +x points along (+cos(35), -sin(35)) in robot base frame -> +dx and -dy.
    dx, dy, centered = lane_centering_step_mm(
        (396.0, 390.0), lane, gain_mm_per_px=0.25, max_step_mm=30.0, yaw_deg=35.0
    )
    assert centered is False
    assert dx == pytest.approx(25.0 * math.cos(math.radians(35.0)), abs=0.2)
    assert dy == pytest.approx(-25.0 * math.sin(math.radians(35.0)), abs=0.2)


def test_track_gripper_tips_and_lane_uses_tracked_midpoint_on_partial_visual_lock() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Only left jaw pad is shifted (+16 px right); right jaw pad absent -> partial visual lock
    cv2.circle(frame, (188, 446), 22, (20, 20, 20), -1)
    cv2.circle(frame, (188, 446), 5, (225, 225, 225), -1)

    spec = GripperLaneSpec(left_tip_x=172.0, right_tip_x=420.0, tips_y=446.0, hover_forward_px=56.0)
    lane = track_gripper_tips_and_lane(frame, id1_pulse=300, id2_pulse=500, lane_spec=spec)
    assert lane.visual_lock_left is True
    assert lane.visual_lock_right is False
    assert lane.target_x == pytest.approx(lane.midpoint_px[0], abs=0.2)
    assert lane.target_y == pytest.approx(lane.midpoint_px[1] - 56.0, abs=0.2)


def test_wait_for_servo_settle_polls_until_within_tolerance() -> None:
    class _LaggingClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_positions(self) -> dict[int, int]:
            self.calls += 1
            if self.calls < 3:
                return {1: 420, 5: 350}
            return {1: 612, 5: 274}

    client = _LaggingClient()
    settled, pos = wait_for_servo_settle(
        client, targets={1: 620, 5: 271}, timeout_s=0.3, poll_interval_s=0.01, tol_pulse=15
    )
    assert settled is True
    assert client.calls == 3
    assert pos[1] == 612


def test_interpolate_scurve_joint_steps_has_bell_velocity_and_exact_endpoints() -> None:
    steps = interpolate_scurve_joint_steps(
        start_pulses={6: 500, 5: 625, 4: 825, 3: 80},
        target_pulses={6: 460, 5: 325, 4: 545, 3: 140},
        total_duration_ms=1000,
        step_ms=160,
    )
    assert len(steps) >= 5
    # Endpoints match target exactly
    assert steps[-1][0] == {6: 460, 5: 325, 4: 545, 3: 140}
    # Minimum-jerk velocity profile on ID 5: first & last step deltas smaller than middle step delta
    deltas = [
        abs(steps[i][0][5] - (625 if i == 0 else steps[i - 1][0][5]))
        for i in range(len(steps))
    ]
    assert max(deltas) > deltas[0]
    assert max(deltas) > deltas[-1]
    assert sum(d for _, _, d in steps) == pytest.approx(1.0, abs=0.05)


def test_verify_pliers_picked_distinguishes_holding_vs_empty_vs_open() -> None:
    ok_hold, reason_hold = verify_pliers_picked(569, closed_pulse=620, open_pulse=300)
    assert ok_hold is True
    assert "holding" in reason_hold

    ok_empty, reason_empty = verify_pliers_picked(620, closed_pulse=620, open_pulse=300)
    assert ok_empty is False
    assert "empty" in reason_empty

    ok_open, reason_open = verify_pliers_picked(305, closed_pulse=620, open_pulse=300)
    assert ok_open is False
    assert "open" in reason_open

    ok_none, _ = verify_pliers_picked(None, closed_pulse=620, open_pulse=300)
    assert ok_none is False


def test_detect_foreground_handle_box_finds_cropped_orange_handle_and_ignores_wires() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Thin colorful wire on right edge (should be erased by 7x7 morphological open)
    cv2.line(frame, (555, 360), (620, 460), (40, 80, 240), 2)
    # Cropped thick orange handle near bottom middle (y=380..480)
    cv2.line(frame, (295, 478), (370, 395), (45, 75, 245), 28)

    box = detect_foreground_handle_box(frame)
    assert box is not None
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    assert 260.0 <= cx <= 400.0
    assert cy >= 370.0


def test_read_hardware_positions_prefers_read_all_over_cached_status() -> None:
    class _CachedStatusClient:
        def get_positions(self) -> dict[int, int]:
            return {1: 640}  # cached target, not real encoder

        def read_all(self) -> dict[int, int]:
            return {1: 572}  # real stalled servo encoder

    assert read_hardware_positions(_CachedStatusClient()) == {1: 572}

    class _DryLikeClient:
        def get_positions(self) -> dict[int, int]:
            return {1: 580}

    assert read_hardware_positions(_DryLikeClient()) == {1: 580}


def test_smooth_axis_angles_deg_handles_180_wraparound() -> None:
    # -88 and +88 are only 4 deg apart mod 180 -> axial mean should be +/-90 (normalized to -90)
    assert abs(abs(smooth_axis_angles_deg([-88.0, 88.0])) - 90.0) < 1e-6
    assert smooth_axis_angles_deg([-45.0, -47.0, -46.0]) == pytest.approx(-46.0, abs=0.05)


def test_detect_plier_joint_finds_narrowest_pivot_and_orientation() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Wide jaws on top (y=110..195), narrow joint at y=205, flared orange handles below (y=215..385)
    cv2.line(frame, (305, 110), (315, 195), (45, 45, 48), 24)
    cv2.line(frame, (335, 110), (325, 195), (45, 45, 48), 24)
    cv2.circle(frame, (320, 205), 11, (45, 45, 48), -1)  # narrowest joint at (320, 205)
    cv2.line(frame, (315, 212), (265, 385), (45, 75, 245), 22)
    cv2.line(frame, (325, 212), (375, 385), (45, 75, 245), 22)

    pose = detect_plier_joint(frame, (230.0, 95.0, 410.0, 400.0))
    assert pose is not None
    # Should target the narrow joint (~320, 205) rather than the wide outer handles (~320, 330)
    assert 295.0 <= pose.grasp_px[0] <= 345.0
    assert 175.0 <= pose.grasp_px[1] <= 245.0
    # Vertical pliers -> roll_deg near 0 deg (jaws straddle horizontally across the narrow joint)
    assert abs(pose.roll_deg) <= 15.0


def test_detect_plier_joint_targets_pivot_not_red_handle_on_tilted_and_horizontal_shears() -> None:
    import cv2
    import numpy as np

    # 1) Tilted shears (-68 deg): dark blades at top, narrow pivot at (355, 225), wide red handles below
    tilted = np.full((480, 640, 3), 210, dtype=np.uint8)
    # Dark steel blades + pivot + collar shanks
    cv2.line(tilted, (320, 155), (355, 225), (25, 25, 28), 26)
    cv2.line(tilted, (365, 145), (355, 225), (25, 25, 28), 26)
    cv2.line(tilted, (355, 225), (345, 275), (25, 25, 28), 24)
    cv2.line(tilted, (355, 225), (390, 265), (25, 25, 28), 24)
    # Flared bright red handles below collars (y=265..465) + faint handle shadow
    cv2.line(tilted, (345, 275), (265, 465), (40, 45, 240), 26)
    cv2.line(tilted, (390, 265), (505, 465), (40, 45, 240), 26)
    cv2.line(tilted, (405, 320), (495, 460), (95, 95, 98), 8)  # handle shadow must not lure pivot

    pose_tilted = detect_plier_joint(tilted, (240.0, 130.0, 530.0, 475.0))
    assert pose_tilted is not None
    assert 325.0 <= pose_tilted.grasp_px[0] <= 385.0
    assert 195.0 <= pose_tilted.grasp_px[1] <= 265.0
    assert abs(pose_tilted.roll_deg) <= 25.0  # jaws close across body (~horizontal), not lengthwise

    # Clipped YOLO-like bbox starting right above collars (y=245..475) -> still targets dark collar junction
    pose_clipped = detect_plier_joint(tilted, (240.0, 245.0, 530.0, 475.0))
    assert pose_clipped is not None
    assert 330.0 <= pose_clipped.grasp_px[0] <= 400.0
    assert 245.0 <= pose_clipped.grasp_px[1] <= 290.0

    # 2) Horizontal shears (0 deg): dark blades on left, pivot at (225, 200), wide red handles on right
    horiz = np.full((480, 640, 3), 200, dtype=np.uint8)
    cv2.line(horiz, (140, 175), (225, 200), (22, 22, 25), 24)
    cv2.line(horiz, (140, 225), (225, 200), (22, 22, 25), 24)
    cv2.line(horiz, (225, 200), (285, 178), (22, 22, 25), 22)
    cv2.line(horiz, (225, 200), (275, 232), (22, 22, 25), 22)
    cv2.line(horiz, (285, 178), (520, 145), (40, 45, 240), 26)
    cv2.line(horiz, (275, 232), (500, 365), (40, 45, 240), 26)

    pose_horiz = detect_plier_joint(horiz, (125.0, 125.0, 540.0, 385.0))
    assert pose_horiz is not None
    assert 195.0 <= pose_horiz.grasp_px[0] <= 265.0
    assert 175.0 <= pose_horiz.grasp_px[1] <= 225.0
    # Horizontal shears -> roll_deg near +/-90 deg (jaws close vertically across horizontal body)
    assert abs(abs(pose_horiz.roll_deg) - 90.0) <= 20.0


def test_detect_foreground_joint_box_includes_dark_pivot_and_rejects_wires() -> None:
    import cv2
    import numpy as np

    # Close-up horizontal hover: dark steel pivot at x=85..145 connected to red handle x=140..510
    frame = np.full((480, 640, 3), 200, dtype=np.uint8)
    # Edge noise outside guard margins (must be ignored)
    cv2.rectangle(frame, (0, 0), (639, 30), (20, 20, 20), -1)
    cv2.rectangle(frame, (0, 0), (64, 479), (20, 20, 20), -1)
    cv2.rectangle(frame, (595, 0), (639, 479), (20, 20, 20), -1)
    # Thin wires (2px) must be rejected
    cv2.line(frame, (510, 370), (575, 450), (35, 70, 240), 2)
    cv2.line(frame, (480, 390), (560, 455), (20, 20, 20), 2)
    # Bottom gripper pads must not distort tool box
    cv2.circle(frame, (135, 448), 22, (20, 20, 20), -1)
    cv2.circle(frame, (465, 448), 22, (20, 20, 20), -1)
    # Dark steel pivot + jaws on left + red handle extending right
    cv2.line(frame, (85, 375), (145, 370), (25, 25, 28), 28)
    cv2.line(frame, (95, 345), (125, 375), (25, 25, 28), 22)
    cv2.line(frame, (140, 370), (510, 295), (40, 45, 240), 28)

    box = detect_foreground_joint_box(frame)
    assert box is not None
    x1, y1, x2, y2 = box
    # Must keep dark steel pivot (x ~ 85..145) inside box instead of cropping onto red handle (x >= 140)
    assert x1 <= 95.0
    assert x2 >= 495.0
    assert y1 >= 260.0
    assert y2 <= 445.0

    # Also returns None when only thin wires / small specks exist
    wires_only = np.full((480, 640, 3), 215, dtype=np.uint8)
    cv2.line(wires_only, (200, 200), (450, 300), (40, 75, 240), 2)
    cv2.line(wires_only, (210, 230), (460, 330), (20, 20, 20), 2)
    assert detect_foreground_joint_box(wires_only) is None


def test_detect_foreground_joint_box_and_joint_ignore_gripper_tips() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    # Robot's own black gripper fingers protruding up to y=395 at L=(154,424) and R=(438,424)
    cv2.circle(frame, (154, 435), 34, (18, 18, 20), -1)
    cv2.circle(frame, (438, 435), 34, (18, 18, 20), -1)
    # Real tool: dark pivot at (255, 240) + red handle below/right passing near R finger
    cv2.line(frame, (215, 195), (255, 240), (24, 24, 26), 24)
    cv2.line(frame, (285, 190), (255, 240), (24, 24, 26), 24)
    cv2.line(frame, (255, 240), (290, 285), (24, 24, 26), 24)
    cv2.line(frame, (290, 285), (520, 445), (40, 45, 240), 26)

    tips = ((154.0, 424.0), (438.0, 424.0))
    box = detect_foreground_joint_box(frame, ignore_points=tips)
    assert box is not None
    pose = detect_plier_joint(frame, box, ignore_points=tips)
    assert pose is not None
    # Pivot must be near (255, 240..285), never locked onto R=(438, 424)
    assert pose.grasp_px[0] <= 330.0
    assert pose.grasp_px[1] <= 320.0


def test_select_master_grasp_rejects_hollow_v_gap_and_picks_solid_pivot_neck() -> None:
    import cv2
    import numpy as np

    # Open V-shears: two dark shanks diverge upward/downward leaving an empty white V-notch
    # right at the bbox midpoint ~(320, 265), plus solid pivot cross-throat at (320, 195).
    frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    # Solid steel jaws + cross-throat pivot at (320, 195)
    cv2.line(frame, (302, 135), (320, 195), (25, 25, 28), 24)
    cv2.line(frame, (338, 135), (320, 195), (25, 25, 28), 24)
    cv2.circle(frame, (320, 195), 15, (25, 25, 28), -1)
    # Diverging collar shanks leaving a wide hollow white V-notch around (320, 265)
    cv2.line(frame, (315, 205), (270, 275), (25, 25, 28), 24)
    cv2.line(frame, (325, 205), (370, 275), (25, 25, 28), 24)
    # Flared red handles
    cv2.line(frame, (270, 275), (225, 415), (40, 45, 240), 26)
    cv2.line(frame, (370, 275), (415, 415), (40, 45, 240), 26)
    # Thin 2px distracting wire (must not be picked)
    cv2.line(frame, (250, 160), (390, 230), (35, 70, 240), 2)

    cand = GraspCandidate(
        center_px=(320.0, 195.0),
        axis_deg=-90.0,
        roll_deg=0.0,
        thickness_px=30.0,
        solid_fill=0.92,
        cg_dist_px=10.0,
        reach_score=1.0,
        total_score=5.0,
    )
    assert cand.solid_fill >= 0.72

    pose = select_master_grasp(frame, (205.0, 120.0, 435.0, 430.0))
    assert pose is not None
    gx, gy = int(round(pose.grasp_px[0])), int(round(pose.grasp_px[1]))
    # Must land on solid tool material (not white background table in the V-notch)
    patch = frame[max(0, gy - 3) : gy + 4, max(0, gx - 3) : gx + 4]
    hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    is_solid_tool = (float(gray_p.mean()) < 120.0) or (float(hsv_p[:, :, 1].mean()) > 100.0)
    assert is_solid_tool, f"Landed in hollow gap at {pose.grasp_px}, gray={gray_p.mean():.1f}"
    # Local spine around pivot/neck is near vertical (-90) -> roll_deg near 0 deg
    assert abs(pose.roll_deg) <= 15.0


def test_select_master_grasp_prefers_in_reach_neck_over_out_of_reach_tip() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 215, dtype=np.uint8)
    # Vertical tool: dark pivot at y=155, dark collar at y=225, sturdy red neck at y=280..360
    cv2.line(frame, (305, 115), (320, 160), (24, 24, 26), 22)
    cv2.line(frame, (335, 115), (320, 160), (24, 24, 26), 22)
    cv2.circle(frame, (320, 160), 14, (24, 24, 26), -1)
    cv2.line(frame, (320, 160), (320, 240), (24, 24, 26), 28)
    cv2.line(frame, (320, 240), (320, 370), (40, 45, 240), 28)

    def _mock_pixel_to_robot(px: float, py: float) -> tuple[float, float]:
        # Map top pivot (py=160) to y=248 mm (out of reach > 230 mm),
        # and sturdy collar/neck (py=265) to y=185 mm (inside preferred 215 mm).
        y_mm = 248.0 - (py - 160.0) * (63.0 / 105.0)
        x_mm = (px - 320.0) * 0.45
        return (x_mm, y_mm)

    pose = select_master_grasp(
        frame,
        (260.0, 100.0, 380.0, 390.0),
        pixel_to_robot_fn=_mock_pixel_to_robot,
        preferred_max_radius_mm=215.0,
    )
    assert pose is not None
    rx, ry = _mock_pixel_to_robot(*pose.grasp_px)
    assert math.hypot(rx, ry) <= 215.0, f"Picked out-of-reach point ({rx:.1f}, {ry:.1f}) at {pose.grasp_px}"


def test_select_master_grasp_local_tangent_resists_flared_handle_pca_swing() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 215, dtype=np.uint8)
    # Straight vertical steel pivot + collar (x=280, y=140..275 -> true axis=-90, roll=0)
    cv2.line(frame, (280, 140), (280, 275), (24, 24, 26), 28)
    # Long strongly asymmetric curved/flared handle shooting off diagonally to (485, 430)
    # which swings whole-bbox PCA away from vertical!
    cv2.line(frame, (280, 275), (485, 430), (40, 45, 240), 26)
    cv2.line(frame, (272, 275), (255, 370), (40, 45, 240), 24)

    pose = select_master_grasp(frame, (220.0, 125.0, 510.0, 445.0))
    assert pose is not None
    # Should pick on the vertical steel pivot/collar and use local +-35px tangent -> roll near 0 deg
    assert pose.grasp_px[1] <= 290.0
    assert abs(pose.roll_deg) <= 15.0


def test_select_master_grasp_rejects_giant_dark_blob_and_wide_splayed_base() -> None:
    import cv2
    import numpy as np

    frame = np.full((480, 640, 3), 215, dtype=np.uint8)
    # Giant dark off-table chair/shadow blob (160x160 px) near top-left of bbox
    cv2.rectangle(frame, (40, 20), (200, 180), (15, 15, 18), -1)
    # Real pliers inside same loose bbox: red handle from (210, 175) to (350, 285), steel pivot at (365, 295)
    cv2.line(frame, (210, 175), (350, 285), (40, 45, 240), 26)
    cv2.line(frame, (350, 285), (415, 330), (24, 24, 26), 28)

    pose = select_master_grasp(frame, (40.0, 20.0, 440.0, 360.0))
    assert pose is not None
    # Must NEVER pick inside the giant dark chair blob (x <= 200, y <= 180)
    assert not (pose.grasp_px[0] <= 200.0 and pose.grasp_px[1] <= 180.0), (
        f"Picked giant dark background blob at {pose.grasp_px}"
    )


def test_compute_parallax_hover_px_compensates_shallow_pitch_and_low_z() -> None:
    ref = compute_parallax_hover_px(-75.0, 83.0, base_hover_px=32.0)
    assert ref == pytest.approx(32.0, abs=2.5)

    # Lowering z_mm (83 -> 24 mm) increases hover_forward_px smoothly within [24.0, 88.0]
    mid_z = compute_parallax_hover_px(-75.0, 50.0, base_hover_px=32.0)
    low_z = compute_parallax_hover_px(-75.0, 24.0, base_hover_px=32.0)
    assert ref < mid_z < low_z
    assert 24.0 <= low_z <= 88.0

    # Shallower pitch (-88 -> -75 -> -65 deg) increases hover_forward_px smoothly within [24.0, 88.0]
    steep = compute_parallax_hover_px(-88.0, 83.0, base_hover_px=32.0)
    shallow = compute_parallax_hover_px(-65.0, 83.0, base_hover_px=32.0)
    assert steep < ref < shallow
    assert 24.0 <= steep <= 88.0
    assert 24.0 <= shallow <= 88.0

    # Extreme values stay safely clamped inside [24.0, 88.0]
    assert 24.0 <= compute_parallax_hover_px(-90.0, 180.0, base_hover_px=32.0) <= 88.0
    assert 24.0 <= compute_parallax_hover_px(-45.0, 10.0, base_hover_px=32.0) <= 88.0


def test_verify_pliers_picked_rejects_marginal_edge_grazes_at_default_margin() -> None:
    # run_04=623 and run_05=624 at closed=640 were edge grazes that must fail cleanly (623 >= 614)
    ok_graze4, reason4 = verify_pliers_picked(623, closed_pulse=640, open_pulse=300)
    assert ok_graze4 is False
    assert "closed_empty" in reason4

    ok_graze5, reason5 = verify_pliers_picked(624, closed_pulse=640, open_pulse=300)
    assert ok_graze5 is False
    assert "closed_empty" in reason5

    # Solid pivot/handle holds (518..586) pass cleanly
    ok_543, _ = verify_pliers_picked(543, closed_pulse=640, open_pulse=300)
    ok_586, _ = verify_pliers_picked(586, closed_pulse=640, open_pulse=300)
    assert ok_543 is True
    assert ok_586 is True


def test_local_spine_axis_falls_back_on_round_isotropic_junction() -> None:
    import numpy as np
    from arm_train.armpi_fpv import _local_spine_axis_deg

    # Slightly horizontally elongated pivot/shoulder disk (lam1/lam2 ~ 1.49 < 2.2)
    yy, xx = np.ogrid[:90, :90]
    disk = ((xx - 45) / 22.0) ** 2 + ((yy - 45) / 18.0) ** 2 <= 1.0
    # Must fall back to whole-pliers vertical axis (-88.0), NOT flip horizontal (0.0)!
    assert _local_spine_axis_deg(disk, 45, 45, radius_px=35, fallback_axis_deg=-88.0) == -88.0

    # Elongated vertical handle strip (lam1/lam2 >> 2.2) must still use local tangent (~ ±90 deg)
    bar = np.zeros((90, 90), dtype=bool)
    bar[10:80, 40:50] = True
    ang = _local_spine_axis_deg(bar, 45, 45, radius_px=35, fallback_axis_deg=0.0)
    assert abs(abs(ang) - 90.0) < 5.0

