"""Tests for hand-over pose reachability and reach-clamping helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arm_train.armpi_fpv import (
    HANDOVER_POSE_PULSES,
    MAX_STRAIGHT_DOWN_REACH_MM,
    clamp_target_within_reach,
    compute_handover_reach_error,
    forward_kinematics_mm,
    verify_grasp_grip,
)


def test_clamp_target_within_reach_preserves_direction() -> None:
    # hypot(100, 200) ≈ 223.6 > 175 mm -> must clamp to radius exactly 175,
    # keeping the same atan2 direction.
    cx, cy = clamp_target_within_reach(
        100.0, 200.0, max_radius_mm=MAX_STRAIGHT_DOWN_REACH_MM
    )
    assert math.hypot(cx, cy) == pytest.approx(175.0, abs=1e-6)
    assert math.atan2(cy, cx) == pytest.approx(math.atan2(200.0, 100.0), abs=1e-6)


def test_clamp_target_within_reach_noop_when_inside() -> None:
    # hypot(50, 100) ≈ 111.8 mm < default 175 mm limit -> returned unchanged.
    assert clamp_target_within_reach(50.0, 100.0) == (50.0, 100.0)


def test_clamp_target_within_reach_origin() -> None:
    assert clamp_target_within_reach(0.0, 0.0) == (0.0, 0.0)


def test_handover_pose_reachable_by_fk() -> None:
    fk = forward_kinematics_mm(HANDOVER_POSE_PULSES)
    assert fk["z"] > 100.0  # above table, safe for hand-over
    assert fk["y"] > 120.0  # reaching forward toward the person


def test_compute_handover_reach_error_true_when_close() -> None:
    current = {6: 500, 5: 545}
    target = {6: 505, 5: 560}
    assert compute_handover_reach_error(current, target, tol_pulse=30) is True


def test_compute_handover_reach_error_false_when_far() -> None:
    current = {6: 500, 5: 545}
    target = {6: 600, 5: 560}
    assert compute_handover_reach_error(current, target, tol_pulse=30) is False


def test_verify_grasp_grip_firm() -> None:
    # |570 - 620| = 50 <= 60 -> firm grip
    assert verify_grasp_grip(570, 620, stall_window_pulse=60) is True


def test_verify_grasp_grip_not_closed() -> None:
    # |400 - 620| = 220 > 60 -> gripper slipped open
    assert verify_grasp_grip(400, 620, stall_window_pulse=60) is False


def test_detect_person_and_overlay_work_without_cascade_or_input_mutation() -> None:
    import numpy as np

    from arm_train.detector import detect_person, draw_person_overlay, person_seen

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = detect_person(blank)
    assert boxes == []

    sample_boxes = [(5, 20, 20, 80), (480, 40, 60, 120)]
    assert person_seen(sample_boxes, (640, 480)) is True
    assert person_seen([(590, 40, 45, 100)], (640, 480)) is False

    rendered = draw_person_overlay(blank, sample_boxes)
    assert int(blank.sum()) == 0
    assert int(rendered.sum()) > 0


def test_pick_plier_handover_names_all_defined_and_valid_pose() -> None:
    import ast

    from arm_train.armpi_fpv import forward_kinematics_mm, search_kinematics_solutions

    src_path = Path(__file__).resolve().parents[1] / "scripts" / "pick_plier.py"
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    # Every Name loaded inside _execute_lane_centered_pick must be bound locally or at module scope
    module_bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_bound.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                module_bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    module_bound.add(t.id)

    import builtins

    builtins_set = set(dir(builtins))
    for fn_name in ("_execute_lane_centered_pick", "_execute_person_handover", "_scan_and_lock_with_sweep", "main"):
        fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        fn_locals = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                fn_locals.add(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                fn_locals.add(sub.name)
            elif isinstance(sub, ast.ImportFrom):
                for alias in sub.names:
                    fn_locals.add(alias.asname or alias.name)
            elif isinstance(sub, ast.Lambda):
                for arg in sub.args.posonlyargs + sub.args.args + sub.args.kwonlyargs:
                    fn_locals.add(arg.arg)
            elif isinstance(sub, ast.comprehension) and isinstance(sub.target, ast.Name):
                fn_locals.add(sub.target.id)
            elif isinstance(sub, ast.comprehension) and isinstance(sub.target, ast.Tuple):
                for elt in sub.target.elts:
                    if isinstance(elt, ast.Name):
                        fn_locals.add(elt.id)

        allowed = module_bound | fn_locals | builtins_set
        undefined = sorted(
            {
                sub.id
                for sub in ast.walk(fn)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in allowed
            }
        )
        assert undefined == [], f"Undefined names in {fn_name}: {undefined}"

    # Verify handover IK with real ArmPi-FPV config servo_direction aims forward toward person
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    sol = search_kinematics_solutions(
        0.0, 175.0, 245.0, target_pitch_deg=0.0, pitch_range=(-35.0, 35.0), roll_deg=0.0, servo_direction=real_dir
    )
    fk = forward_kinematics_mm(sol.pulses, servo_direction=real_dir)
    assert fk["y"] > 150.0
    assert fk["z"] > 200.0
    assert -20.0 <= fk["pitch"] <= 20.0


def _load_pick_plier_module():
    import importlib.util

    src_path = Path(__file__).resolve().parents[1] / "scripts" / "pick_plier.py"
    spec = importlib.util.spec_from_file_location("pick_plier_under_test", src_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_initial_pick_target_preserves_close_y_inside_reach() -> None:
    mod = _load_pick_plier_module()
    x_mm, y_mm = mod.resolve_initial_pick_target_mm(51.6, 131.1)
    assert (x_mm, y_mm) == (51.6, 131.1)


def test_pump_move_respects_detect_false_on_final_frame() -> None:
    mod = _load_pick_plier_module()
    sess = object.__new__(mod.LiveVisionSession)
    sess.aborted = False
    sess.id1_pulse = 300.0
    sess.id2_pulse = 500.0
    seen_detect_flags: list[bool] = []

    def _fake_step_frame(stage: str = "", status_line: str = "", detect: bool = True):
        seen_detect_flags.append(bool(detect))
        return None, None, 0.0, None

    sess.step_frame = _fake_step_frame  # type: ignore[attr-defined]
    sess.pump_move(0.02, stage="RELEASE", status_line="done", detect=False)
    assert seen_detect_flags, "pump_move should call step_frame"
    assert all(flag is False for flag in seen_detect_flags)


def test_handover_moves_base_back_to_center_from_offset_id6(monkeypatch) -> None:
    from arm_train.armpi_fpv import ArmPiFPVPickPlanner, PickConfig

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})

    class _FakeArmClient:
        def __init__(self) -> None:
            self.pos = {6: 420, 5: 625, 4: 825, 3: 80, 2: 500, 1: 586}
            self.moves: list[tuple[int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.moves.append((int(sid), int(pos)))
            self.pos[int(sid)] = int(pos)

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._person_hits = 2
            self._last_canvas = None
            self._last_frame = None
            self.id1_pulse = 586.0
            self.id2_pulse = 500.0

        def step_person_frame(self, stage: str = "", status_line: str = "") -> bool:
            del stage, status_line
            return True

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

    cfg = PickConfig()
    planner = ArmPiFPVPickPlanner(cfg)
    client = _FakeArmClient()
    sess = _FakeSession()
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    mod._execute_person_handover(
        sess,
        client,
        planner,
        cfg,
        real_dir,
        snap_dir=None,
        arm_url="http://127.0.0.1:8080",
        dry_run=False,
    )
    id6_moves = [pos for sid, pos in client.moves if sid == 6]
    assert 500 in id6_moves
    assert client.pos[6] == 500


def test_clamp_workspace_caps_y_within_vertical_reach() -> None:
    mod = _load_pick_plier_module()
    assert mod._clamp_workspace(0.0, 280.0) == (0.0, 250.0)
    assert mod._clamp_workspace(0.0, 120.0) == (0.0, 125.0)
    assert mod.resolve_initial_pick_target_mm(7.6, 245.9) == (7.6, 245.9)


def test_clamp_mid_hover_shift_limits_step_and_total_drift() -> None:
    mod = _load_pick_plier_module()
    # Huge residual pixel error in mid_hover must not drag target +64mm past approach center
    nx, ny = mod.clamp_mid_hover_target_mm(
        anchor_x=10.0,
        anchor_y=180.0,
        cur_x=10.0,
        cur_y=180.0,
        dx_mm=16.0,
        dy_mm=16.0,
    )
    assert (nx - 10.0) <= 8.0
    assert (ny - 180.0) <= 8.0
    nx2, ny2 = mod.clamp_mid_hover_target_mm(
        anchor_x=10.0,
        anchor_y=180.0,
        cur_x=10.0,
        cur_y=192.0,
        dx_mm=0.0,
        dy_mm=8.0,
    )
    assert (ny2 - 180.0) <= 16.0
    nx3, ny3 = mod.clamp_mid_hover_target_mm(
        anchor_x=0.0,
        anchor_y=245.0,
        cur_x=0.0,
        cur_y=247.0,
        dx_mm=-20.0,
        dy_mm=15.0,
    )
    assert nx3 == -8.0
    assert ny3 == 250.0


def test_predict_boxes_prefers_joint_foreground_detector_and_falls_back_safely(monkeypatch) -> None:
    import numpy as np
    import arm_train.armpi_fpv as armpi_fpv_mod

    mod = _load_pick_plier_module()

    class _EmptyDetector:
        def predict(self, _proc):
            return [], None

    class _PassSmoother:
        acquire_conf = 0.6
        min_hits = 3

        def update(self, boxes, frame_shape=None):
            del frame_shape
            return list(boxes)

    sess = object.__new__(mod.LiveVisionSession)
    sess.detector = _EmptyDetector()
    sess.fallback_detector = None
    sess._allow_fg_fallback = True
    sess._using_fallback = False
    sess.smoother = _PassSmoother()

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(mod, "detect_foreground_handle_box", lambda _f: (10.0, 10.0, 50.0, 50.0))

    # When detect_foreground_joint_box exists on arm_train.armpi_fpv, _predict_boxes uses it
    monkeypatch.setattr(
        armpi_fpv_mod,
        "detect_foreground_joint_box",
        lambda _f: (100.0, 110.0, 200.0, 210.0),
        raising=False,
    )
    raw_joint, _ = sess._predict_boxes(frame, frame)
    assert len(raw_joint) == 1
    assert raw_joint[0].xyxy == (100.0, 110.0, 200.0, 210.0)

    # When detect_foreground_joint_box is absent, _predict_boxes falls back to detect_foreground_handle_box
    monkeypatch.delattr(armpi_fpv_mod, "detect_foreground_joint_box", raising=False)
    raw_handle, _ = sess._predict_boxes(frame, frame)
    assert len(raw_handle) == 1
    assert raw_handle[0].xyxy == (10.0, 10.0, 50.0, 50.0)


def test_mid_hover_preserves_forward_lane_and_caps_refine_steps(monkeypatch) -> None:
    from arm_train.armpi_fpv import GripperLaneSpec, PickConfig, PlierPose, TrackedGripperLane

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})
    monkeypatch.setattr(mod, "verify_pliers_picked", lambda *a, **k: (True, "ok"))

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.pos[int(sid)] = int(pos)

    orig_spec = GripperLaneSpec(
        left_tip_x=172.0,
        right_tip_x=420.0,
        tips_y=446.0,
        target_x=296.0,
        target_y=414.0,
        tol_px=18.0,
        hover_forward_px=32.0,
        zero_axis_deg=-90.0,
    )
    mid_checks: list[tuple[float, float]] = []

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._allow_fg_fallback = True
            self._locked_grasp_px = None
            self._last_frame = None
            self._last_pose = None
            self.preferred_handle_side = None
            self.lane_spec = orig_spec
            self.tracked_lane = None
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def get_fresh_pose_or_wait(self, stage: str = "", status_line: str = "", **kwargs):
            del status_line, kwargs
            lane = TrackedGripperLane(
                left_tip_px=(self.lane_spec.left_tip_x, self.lane_spec.tips_y),
                right_tip_px=(self.lane_spec.right_tip_x, self.lane_spec.tips_y),
                midpoint_px=(self.lane_spec.target_x, self.lane_spec.tips_y),
                forward_unit=(0.0, -1.0),
                lane_axis_deg=self.lane_spec.zero_axis_deg,
                lane_width_px=248.0,
                target_px=(self.lane_spec.target_x, self.lane_spec.target_y),
                target_x=self.lane_spec.target_x,
                target_y=self.lane_spec.target_y,
                tol_px=self.lane_spec.tol_px,
            )
            if stage == "MID_HOVER_CHECK":
                mid_checks.append((self.lane_spec.hover_forward_px, self.lane_spec.target_y))
                # Large +90px offset in both X and Y (hypot=127.3 <= 135 outlier gate)
                grasp_px = (lane.target_x + 90.0, lane.target_y + 90.0)
            else:
                grasp_px = (lane.target_x, lane.target_y)
            pose = PlierPose(
                grasp_px=grasp_px,
                major_axis_deg=90.0,
                roll_deg=0.0,
                box_points=[],
            )
            return pose, lane

    cfg = PickConfig(approach_z_mm=85.0, gripper_closed_pulse=640)
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    sess = _FakeSession()
    client = _FakeClient()

    clamp_calls: list[tuple[float, float, float, float]] = []
    orig_clamp = mod.clamp_mid_hover_target_mm

    def _spy_clamp(anchor_x, anchor_y, cur_x, cur_y, dx_mm, dy_mm, **kw):
        nx, ny = orig_clamp(anchor_x, anchor_y, cur_x, cur_y, dx_mm, dy_mm, **kw)
        clamp_calls.append((anchor_x, anchor_y, nx, ny))
        return nx, ny

    monkeypatch.setattr(mod, "clamp_mid_hover_target_mm", _spy_clamp)

    def _fast_move_scurve(client_obj, start_pulses, target_pulses, *args, **kwargs):
        del args, kwargs
        out = dict(start_pulses)
        for k, v in target_pulses.items():
            client_obj.move(int(k), int(v), duration_ms=0)
            out[int(k)] = int(v)
        return out

    monkeypatch.setattr(mod, "_move_smooth_scurve", _fast_move_scurve)

    mod._execute_lane_centered_pick(
        sess,
        cfg,
        real_dir,
        initial_x=0.0,
        initial_y=180.0,
        z_mm=-2.0,
        initial_roll_deg=0.0,
        client=client,
        dry_run=False,
        snap_dir=None,
        arm_url="http://127.0.0.1:8080",
    )

    assert len(mid_checks) == 2
    for hover_fwd, target_y in mid_checks:
        assert hover_fwd >= 32.0
        assert target_y == pytest.approx(orig_spec.tips_y - hover_fwd)
    assert len(clamp_calls) == 2
    for ax, ay, nx, ny in clamp_calls:
        assert abs(nx - ax) <= 16.0
        assert abs(ny - ay) <= 16.0


def test_armpi_fpv_pick_config_approach_and_grasp_params() -> None:
    import json

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "armpi_fpv_pick.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    pick = data["pick"]
    assert pick["approach_z_mm"] == 85.0
    assert pick["default_pick_z_mm"] == -2.0
    assert pick["gripper_closed_pulse"] == 640
    assert pick["firm_grip_margin_pulses"] == 26
    assert pick["preferred_max_radius_mm"] == 215.0


def test_evaluate_two_stage_grasp_rejects_marginal_and_slip() -> None:
    mod = _load_pick_plier_module()

    ok_marginal, reason_marginal = mod.evaluate_two_stage_grasp(
        {1: 623}, {1: 623}, closed_pulse=640, open_pulse=300, min_stall_margin=26, max_slip_pulses=18
    )
    assert ok_marginal is False
    assert "closed_empty" in reason_marginal

    for slipped_carry in (625, 635):
        ok_slip, reason_slip = mod.evaluate_two_stage_grasp(
            {1: 560},
            {1: slipped_carry},
            closed_pulse=640,
            open_pulse=300,
            min_stall_margin=26,
            max_slip_pulses=18,
        )
        assert ok_slip is False
        assert reason_slip == f"slipped_during_carry(560->{slipped_carry})"

    ok_creep, reason_creep = mod.evaluate_two_stage_grasp(
        {1: 590}, {1: 610}, closed_pulse=640, open_pulse=300, min_stall_margin=26, max_slip_pulses=18
    )
    assert ok_creep is False
    assert reason_creep == "slipped_during_carry(590->610)"

    ok_firm, reason_firm = mod.evaluate_two_stage_grasp(
        {1: 560}, {1: 568}, closed_pulse=640, open_pulse=300, min_stall_margin=26, max_slip_pulses=18
    )
    assert ok_firm is True
    assert "holding_handle" in reason_firm


def test_verify_carry_after_lift_catches_slip_or_drop(monkeypatch) -> None:
    from arm_train.armpi_fpv import GripperLaneSpec, PickConfig, PlierPose, TrackedGripperLane

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})

    class _SlipClient:
        def __init__(self, carry_id1: int) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}
            self.read_calls = 0
            self.carry_id1 = carry_id1

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            self.read_calls += 1
            out = dict(self.pos)
            # First read_all after lift_plier shows firm stall at 560;
            # second read_all after carry_retract shows slip to 625/635.
            out[1] = 560 if self.read_calls == 1 else self.carry_id1
            return out

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.pos[int(sid)] = int(pos)

    spec = GripperLaneSpec(
        left_tip_x=172.0,
        right_tip_x=420.0,
        tips_y=446.0,
        target_x=296.0,
        target_y=414.0,
        tol_px=18.0,
        hover_forward_px=32.0,
        zero_axis_deg=-90.0,
    )

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._allow_fg_fallback = True
            self._locked_grasp_px = None
            self._last_frame = None
            self._last_pose = None
            self.preferred_handle_side = None
            self.lane_spec = spec
            self.tracked_lane = None
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def get_fresh_pose_or_wait(self, stage: str = "", status_line: str = "", **kwargs):
            del stage, status_line, kwargs
            lane = TrackedGripperLane(
                left_tip_px=(self.lane_spec.left_tip_x, self.lane_spec.tips_y),
                right_tip_px=(self.lane_spec.right_tip_x, self.lane_spec.tips_y),
                midpoint_px=(self.lane_spec.target_x, self.lane_spec.tips_y),
                forward_unit=(0.0, -1.0),
                lane_axis_deg=self.lane_spec.zero_axis_deg,
                lane_width_px=248.0,
                target_px=(self.lane_spec.target_x, self.lane_spec.target_y),
                target_x=self.lane_spec.target_x,
                target_y=self.lane_spec.target_y,
                tol_px=self.lane_spec.tol_px,
            )
            pose = PlierPose(
                grasp_px=(lane.target_x, lane.target_y),
                major_axis_deg=90.0,
                roll_deg=0.0,
                box_points=[],
            )
            return pose, lane

    def _fast_move_scurve(client_obj, start_pulses, target_pulses, *args, **kwargs):
        del args, kwargs
        out = dict(start_pulses)
        for k, v in target_pulses.items():
            client_obj.move(int(k), int(v), duration_ms=0)
            out[int(k)] = int(v)
        return out

    monkeypatch.setattr(mod, "_move_smooth_scurve", _fast_move_scurve)

    cfg = PickConfig(approach_z_mm=85.0, gripper_closed_pulse=640, gripper_open_pulse=300)
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    for slipped_val in (625, 635):
        client = _SlipClient(slipped_val)
        sess = _FakeSession()
        picked_ok, reason = mod._execute_lane_centered_pick(
            sess,
            cfg,
            real_dir,
            initial_x=0.0,
            initial_y=180.0,
            z_mm=-2.0,
            initial_roll_deg=0.0,
            client=client,
            dry_run=False,
            snap_dir=None,
            arm_url="http://127.0.0.1:8080",
            firm_grip_margin_pulses=26,
        )
        assert picked_ok is False
        assert reason == f"slipped_during_carry(560->{slipped_val})"
        assert client.read_calls == 2


def test_pose_from_handles_uses_select_master_grasp_and_falls_back(monkeypatch) -> None:
    import numpy as np
    import arm_train.armpi_fpv as armpi_fpv_mod
    from arm_train.armpi_fpv import PlierPose, TrackedGripperLane

    mod = _load_pick_plier_module()
    sess = object.__new__(mod.LiveVisionSession)  # pixel_to_robot_fn intentionally unset

    lane = TrackedGripperLane(
        left_tip_px=(170.0, 440.0),
        right_tip_px=(420.0, 440.0),
        midpoint_px=(295.0, 440.0),
        forward_unit=(0.0, -1.0),
        lane_axis_deg=-90.0,
        lane_width_px=250.0,
        target_px=(295.0, 408.0),
        target_x=295.0,
        target_y=408.0,
        tol_px=18.0,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (120.0, 100.0, 420.0, 340.0)

    master_pose = PlierPose(grasp_px=(250.0, 210.0), major_axis_deg=45.0, roll_deg=-45.0, box_points=[])
    joint_pose = PlierPose(grasp_px=(260.0, 220.0), major_axis_deg=40.0, roll_deg=-50.0, box_points=[])
    est_pose = PlierPose(grasp_px=(270.0, 230.0), major_axis_deg=35.0, roll_deg=-55.0, box_points=[])

    captured: dict[str, object] = {}

    def _fake_master(proc_arg, xyxy_arg, *, ignore_points=None, pixel_to_robot_fn=None, preferred_max_radius_mm=215.0):
        del proc_arg
        captured["xyxy"] = xyxy_arg
        captured["ignore_points"] = ignore_points
        captured["pixel_to_robot_fn"] = pixel_to_robot_fn
        captured["preferred_max_radius_mm"] = preferred_max_radius_mm
        return master_pose

    monkeypatch.setattr(armpi_fpv_mod, "select_master_grasp", _fake_master, raising=False)
    monkeypatch.setattr(mod, "detect_plier_joint", lambda *a, **k: joint_pose)
    monkeypatch.setattr(mod, "estimate_plier_pose_in_bbox", lambda *a, **k: est_pose)

    pose1, res1 = sess._pose_from_handles(frame, bbox, lane)
    assert pose1 is master_pose
    assert res1 is None
    assert captured["xyxy"] == bbox
    assert captured["ignore_points"] == ((170.0, 440.0), (420.0, 440.0))
    assert captured["pixel_to_robot_fn"] is None
    assert captured["preferred_max_radius_mm"] == 215.0

    # When select_master_grasp returns None, falls back to detect_plier_joint
    monkeypatch.setattr(armpi_fpv_mod, "select_master_grasp", lambda *a, **k: None, raising=False)
    pose2, _ = sess._pose_from_handles(frame, bbox, lane)
    assert pose2 is joint_pose

    # When select_master_grasp is absent and detect_plier_joint returns None, falls back to estimate_plier_pose_in_bbox
    monkeypatch.delattr(armpi_fpv_mod, "select_master_grasp", raising=False)
    monkeypatch.setattr(mod, "detect_plier_joint", lambda *a, **k: None)
    pose3, _ = sess._pose_from_handles(frame, bbox, lane)
    assert pose3 is est_pose


def test_parallax_hover_updates_approach_and_mid_hover_lanes(monkeypatch) -> None:
    import arm_train.armpi_fpv as armpi_fpv_mod
    from arm_train.armpi_fpv import GripperLaneSpec, PickConfig, PlierPose, TrackedGripperLane

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})
    monkeypatch.setattr(mod, "verify_pliers_picked", lambda *a, **k: (True, "ok"))

    def _fake_parallax(pitch_deg: float, z_mm: float, base_hover_px: float = 32.0) -> float:
        del pitch_deg, base_hover_px
        return 42.0 if z_mm > 50.0 else 56.0

    monkeypatch.setattr(armpi_fpv_mod, "compute_parallax_hover_px", _fake_parallax, raising=False)

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            out = dict(self.pos)
            out[1] = 560
            return out

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.pos[int(sid)] = int(pos)

    orig_spec = GripperLaneSpec(
        left_tip_x=172.0,
        right_tip_x=420.0,
        tips_y=446.0,
        target_x=296.0,
        target_y=414.0,
        tol_px=18.0,
        hover_forward_px=32.0,
        zero_axis_deg=-90.0,
    )
    seen_lanes: dict[str, tuple[float, float]] = {}

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._allow_fg_fallback = True
            self._locked_grasp_px = None
            self._last_frame = None
            self._last_pose = None
            self.preferred_handle_side = None
            self.lane_spec = orig_spec
            self.tracked_lane = None
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def get_fresh_pose_or_wait(self, stage: str = "", status_line: str = "", **kwargs):
            del status_line, kwargs
            seen_lanes[stage] = (self.lane_spec.hover_forward_px, self.lane_spec.target_y)
            lane = TrackedGripperLane(
                left_tip_px=(self.lane_spec.left_tip_x, self.lane_spec.tips_y),
                right_tip_px=(self.lane_spec.right_tip_x, self.lane_spec.tips_y),
                midpoint_px=(self.lane_spec.target_x, self.lane_spec.tips_y),
                forward_unit=(0.0, -1.0),
                lane_axis_deg=self.lane_spec.zero_axis_deg,
                lane_width_px=248.0,
                target_px=(self.lane_spec.target_x, self.lane_spec.target_y),
                target_x=self.lane_spec.target_x,
                target_y=self.lane_spec.target_y,
                tol_px=self.lane_spec.tol_px,
            )
            pose = PlierPose(
                grasp_px=(lane.target_x, lane.target_y),
                major_axis_deg=90.0,
                roll_deg=0.0,
                box_points=[],
            )
            return pose, lane

    def _fast_move_scurve(client_obj, start_pulses, target_pulses, *args, **kwargs):
        del args, kwargs
        out = dict(start_pulses)
        for k, v in target_pulses.items():
            client_obj.move(int(k), int(v), duration_ms=0)
            out[int(k)] = int(v)
        return out

    monkeypatch.setattr(mod, "_move_smooth_scurve", _fast_move_scurve)

    cfg = PickConfig(approach_z_mm=85.0, gripper_closed_pulse=640)
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    sess = _FakeSession()
    client = _FakeClient()
    picked_ok, _ = mod._execute_lane_centered_pick(
        sess,
        cfg,
        real_dir,
        initial_x=0.0,
        initial_y=180.0,
        z_mm=-2.0,
        initial_roll_deg=0.0,
        client=client,
        dry_run=False,
        snap_dir=None,
        arm_url="http://127.0.0.1:8080",
    )
    assert picked_ok is True
    assert seen_lanes["LANE_CENTER"] == (42.0, pytest.approx(orig_spec.tips_y - 42.0))
    assert seen_lanes["MID_HOVER_CHECK"] == (56.0, pytest.approx(orig_spec.tips_y - 56.0))
    assert sess.lane_spec == orig_spec


def test_compute_person_face_id6_pulse_tracks_person_side_and_clamps() -> None:
    mod = _load_pick_plier_module()
    # Person centered -> ID 6 unchanged
    assert mod.compute_person_face_id6_pulse(500, (260, 50, 120, 240), frame_w=640, id6_dir=-1) == 500
    # Person to the right -> with id6_dir=-1, ID 6 decreases
    right_p = mod.compute_person_face_id6_pulse(500, (440, 50, 120, 240), frame_w=640, id6_dir=-1)
    assert right_p < 500
    # Person to the left -> ID 6 increases
    left_p = mod.compute_person_face_id6_pulse(500, (40, 50, 120, 240), frame_w=640, id6_dir=-1)
    assert left_p > 500
    # Clamped within [125, 875]
    assert mod.compute_person_face_id6_pulse(130, (550, 50, 90, 200), frame_w=640, id6_dir=-1) == 125
    assert mod.compute_person_face_id6_pulse(870, (0, 50, 90, 200), frame_w=640, id6_dir=-1) == 875


def test_scan_for_person_sweeps_only_id6_and_stops_on_first_hit(monkeypatch) -> None:
    mod = _load_pick_plier_module()
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 574, 4: 685, 3: 236, 2: 500, 1: 560}
            self.moves: list[tuple[int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.moves.append((int(sid), int(pos)))
            self.pos[int(sid)] = int(pos)

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self._person_hits = 0
            self._person_boxes: list[tuple[int, int, int, int]] = []
            self.id1_pulse = 560.0
            self.id2_pulse = 500.0
            self.calls = 0

        def step_person_frame(self, stage: str = "", status_line: str = "") -> bool:
            del stage, status_line
            self.calls += 1
            if self.calls >= 2:
                self._person_hits = 1
                self._person_boxes = [(420, 40, 140, 300)]
                return True
            return False

    client = _FakeClient()
    sess = _FakeSession()
    found, box, state = mod.scan_for_person(
        sess, client, cur_arm=dict(client.pos), sweep_pulses=(500, 360, 640, 220, 780)
    )
    assert found is True
    assert box == (420, 40, 140, 300)
    # Must NEVER command gripper ID 1 while sweeping for person!
    assert all(sid == 6 for sid, _ in client.moves)
    assert state[1] == 560
    assert state[6] == 360


def test_handover_sweeps_faces_person_and_uses_5s_release_timeout(monkeypatch) -> None:
    from arm_train.armpi_fpv import ArmPiFPVPickPlanner, PickConfig

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 560}
            self.moves: list[tuple[int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.moves.append((int(sid), int(pos)))
            self.pos[int(sid)] = int(pos)

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._person_hits = 0
            self._person_boxes: list[tuple[int, int, int, int]] = []
            self._last_frame = None
            self._last_canvas = None
            self.id1_pulse = 560.0
            self.id2_pulse = 500.0
            self.status_lines: list[str] = []

        def step_person_frame(self, stage: str = "", status_line: str = "") -> bool:
            self.status_lines.append(f"{stage}:{status_line}")
            if stage == "HANDOVER_SWEEP":
                self._person_hits = 2
                self._person_boxes = [(440, 40, 140, 300)]
                return True
            return True

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

    cfg = PickConfig()
    planner = ArmPiFPVPickPlanner(cfg)
    client = _FakeClient()
    sess = _FakeSession()
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    mod._execute_person_handover(
        sess,
        client,
        planner,
        cfg,
        real_dir,
        snap_dir=None,
        arm_url="http://127.0.0.1:8080",
        dry_run=False,
        release_timeout_s=5.0,
    )
    id6_moves = [pos for sid, pos in client.moves if sid == 6]
    # Must turn ID 6 to face the right-side person (x=440..580 -> < 500) before releasing
    assert any(p < 500 for p in id6_moves)
    # Must extend further forward toward the person after detecting them (y=240, z=215 -> ID5=509, ID3=367)
    assert any(sid == 5 and pos < 550 for sid, pos in client.moves)
    assert any(sid == 3 and pos > 300 for sid, pos in client.moves)
    assert any("Releasing in" in line for line in sess.status_lines)
    # Gripper must open to release and base must park back at 500
    assert (1, cfg.gripper_open_pulse) in client.moves
    assert client.pos[6] == 500


def test_scan_and_lock_continuous_sweep_no_steps_and_ends_when_missing(monkeypatch) -> None:
    from arm_train.armpi_fpv import PickConfig

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}
            self.moves: list[tuple[int, int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            self.moves.append((int(sid), int(pos), int(duration_ms)))
            self.pos[int(sid)] = int(pos)

    class _EmptySession:
        def __init__(self) -> None:
            self.aborted = False
            self._allow_fg_fallback = False
            self._locked_grasp_px = None
            self._last_pose = None
            self._last_pose_time = 0.0
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0
            self.status_lines: list[str] = []

        def reset_smoother(self, min_hits: int = 3) -> None:
            del min_hits

        def wait_for_stable_plier(self, **_kwargs):
            raise SystemExit("Timed out")

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del detect
            self.status_lines.append(f"{stage}:{status_line}")
            return None, None, 0.0, None

    cfg = PickConfig()
    client = _FakeClient()
    sess = _EmptySession()
    vis_raw = {
        "min_hits": 3,
        "homography_file": "config/homography.json",
        "workspace_center_mm": [0.0, 180.0],
        "mm_per_pixel_fallback": 0.45,
    }
    try:
        mod._scan_and_lock_with_sweep(
            session=sess,
            client=client,
            pick_cfg=cfg,
            servo_dir={6: -1, 5: 1, 4: 1, 3: -1, 2: 1},
            vis_raw=vis_raw,
            is_dry=False,
        )
        raise AssertionError("Expected SystemExit when no pliers found during continuous sweep")
    except SystemExit as exc:
        assert "no pliers" in str(exc).lower()

    # Must be continuous (only 1 or 2 ID6 moves, NOT 30 steps!), always +90° (875) first then -90° (125).
    assert len(client.moves) <= 2, f"Expected continuous sweep (<=2 moves), got {len(client.moves)}: {client.moves}"
    assert [pos for _, pos, _ in client.moves] == [875, 125]
    assert all(sid == 6 for sid, _, _ in client.moves)
    assert all("/30" not in line for line in sess.status_lines)
    # Must NOT be clamped down to 1600ms by _move_smooth_scurve
    assert max(dur for _, _, dur in client.moves) >= 5000


def test_lane_center_roll_is_not_overwritten_by_initial_roll_when_mid_hover_skips(monkeypatch) -> None:
    from arm_train.armpi_fpv import (
        GripperLaneSpec,
        PickConfig,
        PlierPose,
        TrackedGripperLane,
        compute_matched_roll_from_zero_lane,
        normalize_axis_angle,
    )

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})
    monkeypatch.setattr(mod, "verify_pliers_picked", lambda *a, **k: (True, "ok"))

    class _FakeClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}
            self.moves: list[tuple[int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            del duration_ms
            self.moves.append((int(sid), int(pos)))
            self.pos[int(sid)] = int(pos)

    orig_spec = GripperLaneSpec(
        left_tip_x=172.0,
        right_tip_x=420.0,
        tips_y=446.0,
        target_x=296.0,
        target_y=414.0,
        tol_px=18.0,
        hover_forward_px=32.0,
        zero_axis_deg=-90.0,
    )
    lane_pose = PlierPose(
        grasp_px=(296.0, 382.0),
        major_axis_deg=-84.0,  # ~ +6 deg relative to zero_axis=-90
        roll_deg=6.0,
        box_points=[(270, 320), (322, 320), (322, 444), (270, 444)],
    )
    expected_roll = compute_matched_roll_from_zero_lane(lane_pose.major_axis_deg, orig_spec)
    assert abs(expected_roll) < 15.0

    class _FakeSession:
        def __init__(self) -> None:
            self.aborted = False
            self.show_gui = False
            self._allow_fg_fallback = False
            self._locked_grasp_px = None
            self._last_frame = None
            self._last_pose = None
            self.preferred_handle_side = None
            self.lane_spec = orig_spec
            self.tracked_lane = None
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0

        def pump_move(self, *args, **kwargs) -> None:
            del args, kwargs

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del stage, status_line, detect
            return None, None, 0.0, None

        def get_fresh_pose_or_wait(self, stage: str = "", status_line: str = "", **_kwargs):
            del status_line
            if stage == "MID_HOVER_CHECK":
                raise SystemExit("mid hover lost sight")
            lane = TrackedGripperLane(
                left_tip_px=(172.0, 446.0),
                right_tip_px=(420.0, 446.0),
                midpoint_px=(296.0, 446.0),
                forward_unit=(0.0, -1.0),
                lane_axis_deg=-90.0,
                lane_width_px=248.0,
                target_px=(self.lane_spec.target_x, self.lane_spec.target_y),
                target_x=self.lane_spec.target_x,
                target_y=self.lane_spec.target_y,
                tol_px=18.0,
            )
            return lane_pose, lane

    cfg = PickConfig()
    client = _FakeClient()
    sess = _FakeSession()
    real_dir = {6: -1, 5: 1, 4: 1, 3: -1, 2: 1}
    ok, _reason = mod._execute_lane_centered_pick(
        session=sess,
        pick_cfg=cfg,
        servo_dir=real_dir,
        initial_x=0.0,
        initial_y=180.0,
        z_mm=-2.0,
        initial_roll_deg=75.8,  # STALE far-edge roll!
        client=client,
        dry_run=False,
        snap_dir=None,
        arm_url="http://127.0.0.1:8080",
        firm_grip_margin_pulses=26,
    )
    assert ok is True
    # Compute expected ID2 pulse from the FRESH centered roll (~+6 deg), NOT stale +75.8 deg!
    expected_plan = mod.ArmPiFPVPickPlanner(cfg).build_pick_plan(
        0.0, 180.0, -2.0, grasp_angle_deg=normalize_axis_angle(expected_roll)
    )
    stale_plan = mod.ArmPiFPVPickPlanner(cfg).build_pick_plan(
        0.0, 180.0, -2.0, grasp_angle_deg=75.8
    )
    id2_moves = [pos for sid, pos in client.moves if sid == 2 and pos != 500]
    assert id2_moves, f"Expected wrist roll alignment move, got {client.moves}"
    chosen_id2 = id2_moves[0]
    assert abs(chosen_id2 - expected_plan.grasp_sol.pulses[2]) < 25
    assert abs(chosen_id2 - stale_plan.grasp_sol.pulses[2]) > 150


def test_scan_and_lock_brakes_id6_at_live_position_on_early_stop(monkeypatch) -> None:
    import numpy as np
    from arm_train.armpi_fpv import PickConfig, PlierPose

    mod = _load_pick_plier_module()
    fake_clock = [0.0]

    def _fake_monotonic() -> float:
        fake_clock[0] += 0.5
        return fake_clock[0]

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(mod, "wait_for_servo_settle", lambda *a, **k: {})

    class _EarlyStopClient:
        def __init__(self) -> None:
            self.pos = {6: 500, 5: 625, 4: 825, 3: 80, 2: 500, 1: 300}
            self.moves: list[tuple[int, int, int]] = []

        def get_positions(self) -> dict[int, int]:
            return dict(self.pos)

        def read_all(self) -> dict[int, int]:
            return dict(self.pos)

        def move(self, sid: int, pos: int, duration_ms: int = 500) -> None:
            self.moves.append((int(sid), int(pos), int(duration_ms)))
            # Simulate hardware still at 612 while sweeping 500 -> 875!
            if int(sid) == 6 and int(pos) == 875:
                self.pos[6] = 612
            else:
                self.pos[int(sid)] = int(pos)

    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_pose = PlierPose(
        grasp_px=(320.0, 240.0),
        major_axis_deg=0.0,
        roll_deg=0.0,
        box_points=[(260, 180), (380, 180), (380, 300), (260, 300)],
    )

    class _EarlyStopSession:
        def __init__(self) -> None:
            self.aborted = False
            self._allow_fg_fallback = False
            self._locked_grasp_px = None
            self._last_pose = None
            self._last_pose_time = 0.0
            self.id1_pulse = 300.0
            self.id2_pulse = 500.0
            self._swept = False

        def reset_smoother(self, min_hits: int = 3) -> None:
            del min_hits

        def wait_for_stable_plier(self, stage: str = "", status_line: str = "", **_kwargs):
            del stage
            if "Scanning table" in status_line:
                raise SystemExit("not in initial fov")
            return (fake_frame, (260, 180, 380, 300), 0.80, fake_pose, None)

        def step_frame(self, stage: str = "", status_line: str = "", detect: bool = False):
            del status_line, detect
            if stage == "SCAN_ID6_SWEEP" and not self._swept:
                self._swept = True
                self._last_pose = fake_pose
                self._last_pose_time = mod.time.monotonic() + 1.0
            return None, None, 0.0, None

    cfg = PickConfig()
    client = _EarlyStopClient()
    sess = _EarlyStopSession()
    vis_raw = {
        "min_hits": 3,
        "homography_file": "config/homography.json",
        "workspace_center_mm": [0.0, 200.0],
        "mm_per_pixel_fallback": 0.45,
    }
    x_mm, y_mm, _roll, conf = mod._scan_and_lock_with_sweep(
        session=sess,
        client=client,
        pick_cfg=cfg,
        servo_dir={6: -1, 5: 1, 4: 1, 3: -1, 2: 1},
        vis_raw=vis_raw,
        is_dry=False,
    )
    assert conf == 0.80
    # Must send a hardware brake command holding ID6 at real live position 612!
    assert any(sid == 6 and pos == 612 and dur <= 200 for sid, pos, dur in client.moves), (
        f"Expected brake command (6, 612, <=200), got {client.moves}"
    )
    # With ID6=612 (yaw ~ -27 deg, NOT -90 deg), pliers stay well inside positive Y!
    assert y_mm > 100.0 and abs(x_mm) < 150.0, f"Unexpected projection ({x_mm}, {y_mm})"


