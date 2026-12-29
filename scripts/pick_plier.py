#!/usr/bin/env python3

"""Pick-only script using Hiwonder ArmPi-FPV URDF/Transform IK + sorting.py trajectory.



Features:

  - Live YOLO26n Pliers detection + unified dark/silver contour orientation estimation

  - Real-time tracking of left/right gripper tips during open, close, and wrist roll

  - Forward line lane projected ahead of tracked tips for visual alignment & centering

  - Live GUI feed + safe staggered servo commands over HTTP / DryRun

"""



from __future__ import annotations



import argparse

from collections.abc import Callable, Mapping

from dataclasses import replace

import json

import sys

import time

import urllib.request

from math import atan2, cos, degrees, hypot, radians, sin

from pathlib import Path

from typing import Any



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "pi_arm_vision" / "src"))

sys.path.insert(0, str(ROOT / "yolo26n-tools" / "src"))

PYLIBS = ROOT / "yolo26n-tools" / "pylibs"

if PYLIBS.is_dir():

    sys.path.insert(0, str(PYLIBS))



import arm_train.armpi_fpv as _armpi_fpv_mod  # noqa: E402

from arm_train.armpi_fpv import (  # noqa: E402

    SAFE_CARRY_PULSES,

    ArmPiFPVPickPlanner,

    GripperLaneSpec,

    HANDOVER_POSE_PULSES,

    MAX_STRAIGHT_DOWN_REACH_MM,

    PickConfig,

    PickPlan,

    PlierHandlesResult,

    PlierPose,

    TrackedGripperLane,

    calibrate_zero_reference_lane,

    clamp_target_within_reach,

    compute_handover_reach_error,

    compute_matched_roll_from_zero_lane,

    detect_foreground_handle_box,

    detect_plier_handles,

    detect_plier_joint,

    draw_lane_and_plier_hud,

    estimate_plier_pose_in_bbox,

    forward_kinematics_mm,

    interpolate_linear_z_trajectory,

    interpolate_scurve_joint_steps,

    lane_centering_step_mm,

    pulse_to_deg,

    read_hardware_positions,

    search_kinematics_solutions,

    smooth_axis_angles_deg,

    track_gripper_tips_and_lane,

    verify_grasp_grip,

    verify_pliers_picked,

    wait_for_servo_settle,

)

from arm_train.calibration import HomographyTransform  # noqa: E402

from arm_train.detector import (  # noqa: E402

    detect_person,

    draw_person_overlay,

    normalize_axis_angle,

    person_seen,

)

from pi_arm_vision.arm_client import DryRunArmClient, HttpArmClient  # noqa: E402



WINDOW_NAME = "ArmPi-FPV Pliers Pick (Forward Gripper Tips Lane)"





def _parse_trim_arg(raw: str | None, base: dict[int, int]) -> dict[int, int]:

    trim = dict(base)

    if not raw:

        return trim

    for item in raw.split(","):

        item = item.strip()

        if not item:

            continue

        sid_s, val_s = item.split("=", 1)

        trim[int(sid_s.strip())] = int(val_s.strip())

    return trim





def _pixel_to_robot_mm(

    cx_px: float,

    cy_px: float,

    frame_w: int,

    frame_h: int,

    homography_path: Path,

    workspace_center_mm: tuple[float, float],

    mm_per_px: float,

) -> tuple[float, float]:

    if homography_path.is_file():

        tf = HomographyTransform.load(homography_path)

        return tf.pixel_to_robot(cx_px, cy_px)

    x_mm = workspace_center_mm[0] + (cx_px - frame_w * 0.5) * mm_per_px

    y_mm = workspace_center_mm[1] - (cy_px - frame_h * 0.5) * mm_per_px

    return (round(x_mm, 1), round(y_mm, 1))





def _build_pixel_to_robot_fn(

    vis_raw: Mapping[str, Any],

    frame_shape_fn: Callable[[], tuple[int, int]] | None = None,

) -> Callable[[float, float], tuple[float, float]]:

    """Build a lightweight (cx, cy) -> (x_mm, y_mm) mapper with cached homography."""

    homography_path = ROOT / str(vis_raw["homography_file"])

    tf = HomographyTransform.load(homography_path) if homography_path.is_file() else None

    ws_center = tuple(vis_raw["workspace_center_mm"])

    mm_per_px = float(vis_raw["mm_per_pixel_fallback"])



    def _convert(cx_px: float, cy_px: float) -> tuple[float, float]:

        if tf is not None:

            return tf.pixel_to_robot(cx_px, cy_px)

        h, w = frame_shape_fn() if frame_shape_fn is not None else (480, 640)

        x_mm = float(ws_center[0]) + (float(cx_px) - w * 0.5) * mm_per_px

        y_mm = float(ws_center[1]) - (float(cy_px) - h * 0.5) * mm_per_px

        return (round(x_mm, 1), round(y_mm, 1))



    return _convert





def _parallax_hover_px(

    pitch_deg: float,

    z_mm: float,

    base_hover_px: float = 32.0,

) -> float:

    """Compute dynamic camera-to-tip parallax hover offset with safe fallback."""

    fn = getattr(_armpi_fpv_mod, "compute_parallax_hover_px", None)

    if fn is not None:

        return float(fn(pitch_deg, z_mm, base_hover_px=base_hover_px))

    return float(base_hover_px)





def _extract_id1_pulse(pos_or_mapping: Any) -> int | None:

    if isinstance(pos_or_mapping, Mapping):

        val = pos_or_mapping.get(1)

        return None if val is None else int(val)

    return None if pos_or_mapping is None else int(pos_or_mapping)





def evaluate_two_stage_grasp(

    lift_pos: Mapping[int, int] | int | None,

    carry_pos: Mapping[int, int] | int | None,

    closed_pulse: int = 640,

    open_pulse: int = 300,

    min_stall_margin: int = 26,

    max_slip_pulses: int = 18,

) -> tuple[bool, str]:

    """Verify firm grip after lift AND no slip/drop after carry_retract."""

    lift_id1 = _extract_id1_pulse(lift_pos)

    lift_ok, lift_reason = verify_pliers_picked(

        lift_id1,

        closed_pulse=closed_pulse,

        open_pulse=open_pulse,

        min_stall_margin=min_stall_margin,

    )

    if not lift_ok:

        return (False, lift_reason)



    carry_id1 = _extract_id1_pulse(carry_pos)

    if carry_id1 is None:

        return (False, "no_servo_readback")



    slipped = lift_id1 is not None and (carry_id1 - lift_id1) > int(max_slip_pulses)

    carry_ok, carry_reason = verify_pliers_picked(

        carry_id1,

        closed_pulse=closed_pulse,

        open_pulse=open_pulse,

        min_stall_margin=min_stall_margin,

    )

    if not carry_ok:

        if slipped:

            return (False, f"slipped_during_carry({lift_id1}->{carry_id1})")

        return (False, carry_reason)

    if slipped:

        return (False, f"slipped_during_carry({lift_id1}->{carry_id1})")

    return (True, carry_reason)





class LiveVisionSession:

    """Thread-backed camera reader with live tip/lane tracking + YOLO26n + GUI display."""



    def __init__(

        self,

        source: str,

        weights_path: Path,

        conf: float,

        acquire_conf: float,

        min_hits: int,

        lane_spec: GripperLaneSpec,

        id2_dir: int = 1,

        initial_id1: int = 550,

        initial_id2: int = 500,

        show_gui: bool = False,

        pixel_to_robot_fn: Callable[[float, float], tuple[float, float]] | None = None,

        preferred_max_radius_mm: float = 215.0,

    ) -> None:

        import cv2

        from tools_det.infer import BoxSmoother, enhance_dark_frame

        from tools_det.ort_infer import OnnxYoloDetector

        from tools_det.stream import LatestFrameReader



        self.cv2 = cv2

        self.enhance_dark_frame = enhance_dark_frame

        self.lane_spec = lane_spec

        self.id2_dir = int(id2_dir)

        self.id1_pulse = float(initial_id1)

        self.id2_pulse = float(initial_id2)

        self.tracked_lane: TrackedGripperLane | None = None

        self.preferred_handle_side: str | None = None

        self.pixel_to_robot_fn = pixel_to_robot_fn

        self.preferred_max_radius_mm = float(preferred_max_radius_mm)

        self.show_gui = show_gui

        self.conf = conf

        self.acquire_conf = acquire_conf

        self.min_hits = min_hits

        self.BoxSmoother = BoxSmoother



        self.detector = OnnxYoloDetector(

            weights_path, class_names={0: "Pliers"}, conf_thresh=conf, threads=2

        )

        self.fallback_detector = None

        self._using_fallback = False

        self.smoother = self._new_smoother()

        self.reader = LatestFrameReader(source)

        self.reader.start()

        self._last_seq = 0

        self._last_frame: Any = None

        self._last_canvas: Any = None

        self._last_pose: PlierPose | None = None

        self._last_pose_time: float = 0.0

        self._last_lane: TrackedGripperLane | None = None

        self._locked_grasp_px: tuple[float, float] | None = None

        self._allow_fg_fallback: bool = False

        self._person_hits: int = 0

        self._person_boxes: list[tuple[int, int, int, int]] = []

        self.aborted = False

        if self.show_gui:

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

            cv2.resizeWindow(WINDOW_NAME, 820, 620)



    def _new_smoother(self, min_hits: int | None = None) -> Any:

        return self.BoxSmoother(

            window_size=6,

            max_missed=5,

            iou_threshold=0.25,

            min_hits=self.min_hits if min_hits is None else int(min_hits),

            acquire_conf=self.acquire_conf,

            deadzone_px=4.0,

            ema_alpha=0.28,

            max_area_frac=0.82,

        )



    def reset_smoother(self, min_hits: int | None = None) -> None:

        self.smoother = self._new_smoother(min_hits=min_hits)



    def close(self) -> None:

        self.reader.stop()

        if self.show_gui:

            try:

                self.cv2.destroyAllWindows()

            except Exception:

                pass



    def update_lane(self, frame: Any) -> TrackedGripperLane:

        self.tracked_lane = track_gripper_tips_and_lane(

            frame,

            id1_pulse=self.id1_pulse,

            id2_pulse=self.id2_pulse,

            id2_dir=self.id2_dir,

            lane_spec=self.lane_spec,

            prev_lane=self.tracked_lane,

        )

        return self.tracked_lane



    def _pose_from_handles(

        self,

        proc: Any,

        bbox: tuple[float, float, float, float],

        lane: TrackedGripperLane | None,

    ) -> tuple[PlierPose | None, PlierHandlesResult | None]:

        tips = (lane.left_tip_px, lane.right_tip_px) if lane is not None else None

        master_fn = getattr(_armpi_fpv_mod, "select_master_grasp", None)

        if master_fn is not None:

            master_pose = master_fn(

                proc,

                bbox,

                ignore_points=tips,

                pixel_to_robot_fn=getattr(self, "pixel_to_robot_fn", None),

                preferred_max_radius_mm=float(getattr(self, "preferred_max_radius_mm", 215.0)),

            )

            if master_pose is not None:

                return master_pose, None

        joint_pose = detect_plier_joint(proc, bbox, ignore_points=tips)

        if joint_pose is not None:

            return joint_pose, None

        return estimate_plier_pose_in_bbox(proc, bbox), None



    def _predict_boxes(self, frame: Any, proc: Any) -> tuple[list[Any], list[Any]]:

        """Run primary YOLO, secondary YOLO fallback, and optional close-up handle fallback."""

        from tools_det.infer import DetectionBox



        raw_boxes, _ = self.detector.predict(proc)

        if not raw_boxes and self.fallback_detector is not None:

            fb_boxes, _ = self.fallback_detector.predict(proc)

            raw_boxes = [

                b

                for b in fb_boxes

                if (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]) >= 4000.0

                and ((b.xyxy[0] + b.xyxy[2]) * 0.5) >= 95.0

            ]

            if raw_boxes and not self._using_fallback:

                self._using_fallback = True

                self.smoother.acquire_conf = min(self.smoother.acquire_conf, 0.09)

                self.smoother.min_hits = min(self.smoother.min_hits, 2)

        if not raw_boxes and self._allow_fg_fallback:

            fg_detector = getattr(

                _armpi_fpv_mod, "detect_foreground_joint_box", detect_foreground_handle_box

            )

            cur_lane = getattr(self, "tracked_lane", None)

            if cur_lane is not None and fg_detector is not detect_foreground_handle_box:

                fg_xyxy = fg_detector(frame, ignore_points=(cur_lane.left_tip_px, cur_lane.right_tip_px))

            else:

                fg_xyxy = fg_detector(frame)

            if fg_xyxy is not None:

                raw_boxes = [

                    DetectionBox(class_id=0, class_name="Pliers", confidence=0.50, xyxy=fg_xyxy)

                ]

        stable = self.smoother.update(raw_boxes, frame_shape=proc.shape[:2])

        return raw_boxes, stable



    def step_frame(

        self,

        stage: str,

        status_line: str = "",

        detect: bool = True,

    ) -> tuple[Any | None, tuple[float, float, float, float] | None, float, PlierPose | None]:

        got = self.reader.get(self._last_seq, timeout=0.05)

        if got is not None:

            self._last_frame, self._last_seq, _ = got

        frame = self._last_frame

        if frame is None:

            if self.show_gui:

                key = self.cv2.waitKey(10) & 0xFF

                if key in (ord("q"), 27):

                    self.aborted = True

            return None, None, 0.0, None



        lane = self.update_lane(frame)

        bbox = None

        conf_val = 0.0

        pose: PlierPose | None = None

        handles_res: PlierHandlesResult | None = None

        if detect:

            proc, _ = self.enhance_dark_frame(frame)

            raw_boxes, stable = self._predict_boxes(frame, proc)

            cand = stable if stable else ([] if self._using_fallback else raw_boxes)

            if cand:

                best = max(cand, key=lambda b: b.confidence)

                bbox = best.xyxy

                conf_val = float(best.confidence)

                pose, handles_res = self._pose_from_handles(proc, bbox, lane)

                if pose is not None and self._locked_grasp_px is not None:

                    jump = hypot(

                        pose.grasp_px[0] - self._locked_grasp_px[0],

                        pose.grasp_px[1] - self._locked_grasp_px[1],

                    )

                    if jump > 135.0:

                        pose = None

                        handles_res = None

                if pose is not None:

                    self._last_pose = pose

                    self._last_pose_time = time.monotonic()

                    self._last_lane = lane

                    if self._locked_grasp_px is not None:

                        self._locked_grasp_px = pose.grasp_px



        canvas = draw_lane_and_plier_hud(

            frame,

            lane,

            stage=stage,

            bbox=bbox,

            conf=conf_val,

            pose=pose,

            status_line=status_line,

            handles_res=handles_res,

        )

        self._last_canvas = canvas

        if self.show_gui:

            self.cv2.imshow(WINDOW_NAME, canvas)

            key = self.cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):

                self.aborted = True

        return frame, bbox, conf_val, pose



    def step_person_frame(self, stage: str, status_line: str) -> bool:

        """Read latest frame, run person detection, and render HUD concurrently."""

        got = self.reader.get(self._last_seq, timeout=0.05)

        if got is not None:

            self._last_frame, self._last_seq, _ = got

        frame = self._last_frame

        if frame is None:

            if self.show_gui:

                key = self.cv2.waitKey(5) & 0xFF

                if key in (ord("q"), 27):

                    self.aborted = True

            return False

        boxes = detect_person(frame)

        self._person_boxes = boxes

        if person_seen(boxes, (frame.shape[1], frame.shape[0])):

            self._person_hits += 1

        else:

            self._person_hits = 0

        vis = draw_person_overlay(frame, boxes)

        h_f, w_f = vis.shape[:2]

        self.cv2.rectangle(vis, (0, 0), (w_f, 34), (20, 20, 20), -1)

        self.cv2.putText(

            vis,

            f"[{stage}] {status_line}",

            (10, 24),

            self.cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (0, 255, 160) if self._person_hits > 0 else (0, 220, 255),

            2,

        )

        self._last_canvas = vis

        if self.show_gui:

            self.cv2.imshow(WINDOW_NAME, vis)

            key = self.cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):

                self.aborted = True

        return self._person_hits >= 2



    def get_fresh_pose_or_wait(

        self,

        stage: str,

        status_line: str,

        max_age_s: float = 0.35,

        timeout_s: float = 3.0,

    ) -> tuple[PlierPose, TrackedGripperLane]:

        """Return concurrently computed pose if fresh, else wait for next detection."""

        if (

            self._last_pose is not None

            and self._last_lane is not None

            and (time.monotonic() - self._last_pose_time) <= max_age_s

        ):

            return self._last_pose, self._last_lane

        self.reset_smoother(min_hits=1)

        _, _, _, pose, lane = self.wait_for_stable_plier(

            stage=stage,

            status_line=status_line,

            timeout_s=timeout_s,

            min_stable_frames=1,

        )

        return pose, lane



    def pump_move(

        self,

        total_seconds: float,

        stage: str,

        status_line: str = "",

        target_id1: float | None = None,

        target_id2: float | None = None,

        move_seconds: float | None = None,

        detect: bool = False,

        detect_person_live: bool = False,

    ) -> None:

        """Pump live GUI & tip/lane/person tracker concurrently while servos move."""

        start_t = time.monotonic()

        dur_m = max(0.05, float(total_seconds if move_seconds is None else move_seconds))

        end_t = start_t + max(0.0, total_seconds)

        id1_0, id2_0 = self.id1_pulse, self.id2_pulse

        while not self.aborted:

            now = time.monotonic()

            if now >= end_t:

                break

            frac = min(1.0, (now - start_t) / dur_m)

            if target_id1 is not None:

                self.id1_pulse = id1_0 + frac * (float(target_id1) - id1_0)

            if target_id2 is not None:

                self.id2_pulse = id2_0 + frac * (float(target_id2) - id2_0)

            if detect_person_live:

                self.step_person_frame(stage=stage, status_line=status_line)

            else:

                self.step_frame(stage=stage, status_line=status_line, detect=detect)

            time.sleep(0.005)

        if target_id1 is not None:

            self.id1_pulse = float(target_id1)

        if target_id2 is not None:

            self.id2_pulse = float(target_id2)

        if not self.aborted:

            if detect_person_live:

                self.step_person_frame(stage=stage, status_line=status_line)

            else:

                self.step_frame(stage=stage, status_line=status_line, detect=detect)



    def wait_for_stable_plier(

        self,

        stage: str,

        status_line: str,

        timeout_s: float = 10.0,

        min_stable_frames: int = 1,

    ) -> tuple[Any, tuple[float, float, float, float], float, PlierPose, TrackedGripperLane]:

        deadline = time.monotonic() + timeout_s

        hits = 0

        while time.monotonic() < deadline and not self.aborted:

            got = self.reader.get(self._last_seq, timeout=0.15)

            if got is None:

                if self.show_gui and self._last_frame is not None:

                    self.step_frame(stage=stage, status_line=status_line, detect=False)

                continue

            frame, seq, _ = got

            self._last_seq = seq

            self._last_frame = frame

            lane = self.update_lane(frame)

            proc, _ = self.enhance_dark_frame(frame)

            raw_boxes, stable = self._predict_boxes(frame, proc)

            pose = None

            bbox = None

            conf_val = 0.0

            handles_res: PlierHandlesResult | None = None

            if stable:

                best = max(stable, key=lambda b: b.confidence)

                bbox = best.xyxy

                conf_val = float(best.confidence)

                pose, handles_res = self._pose_from_handles(proc, bbox, lane)

                if pose is not None and self._locked_grasp_px is not None:

                    jump = hypot(

                        pose.grasp_px[0] - self._locked_grasp_px[0],

                        pose.grasp_px[1] - self._locked_grasp_px[1],

                    )

                    if jump > 135.0:

                        pose = None

                        handles_res = None

                if pose is not None:

                    if handles_res is not None and self.preferred_handle_side is None:

                        self.preferred_handle_side = handles_res.selected.side

                    if self._locked_grasp_px is not None:

                        self._locked_grasp_px = pose.grasp_px

                    hits += 1

            elif raw_boxes:

                best = max(raw_boxes, key=lambda b: b.confidence)

                bbox = best.xyxy

                conf_val = float(best.confidence)

                pose, handles_res = self._pose_from_handles(proc, bbox, lane)



            canvas = draw_lane_and_plier_hud(

                frame,

                lane,

                stage=stage,

                bbox=bbox,

                conf=conf_val,

                pose=pose,

                status_line=status_line,

                handles_res=handles_res,

            )

            self._last_canvas = canvas

            if self.show_gui:

                self.cv2.imshow(WINDOW_NAME, canvas)

                key = self.cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):

                    self.aborted = True

                    break



            if stable and pose is not None and bbox is not None and hits >= min_stable_frames:

                return frame, bbox, conf_val, pose, lane

        raise SystemExit("Timed out waiting for a stable Pliers detection (or GUI closed).")





def _save_snapshot(

    arm_url: str,

    snap_dir: Path | None,

    step_name: str,

    session: LiveVisionSession | None = None,

) -> None:

    if snap_dir is None:

        return

    snap_dir.mkdir(parents=True, exist_ok=True)

    if session is not None and session._last_canvas is not None:

        session.cv2.imwrite(str(snap_dir / f"{step_name}_gui.jpg"), session._last_canvas)

        if session._last_frame is not None:

            session.cv2.imwrite(str(snap_dir / f"{step_name}.jpg"), session._last_frame)

        return

    try:

        with urllib.request.urlopen(f"{arm_url.rstrip('/')}/snapshot.jpg", timeout=2.0) as r:

            (snap_dir / f"{step_name}.jpg").write_bytes(r.read())

    except Exception:

        pass





def _clamp_workspace(x_mm: float, y_mm: float) -> tuple[float, float]:

    return (max(-175.0, min(175.0, round(x_mm, 1))), max(125.0, min(250.0, round(y_mm, 1))))





def resolve_initial_pick_target_mm(initial_x: float, initial_y: float) -> tuple[float, float]:

    """Clamp initial detected XY inside IK workspace without overshooting close tools."""

    x_mm, y_mm = clamp_target_within_reach(initial_x, max(125.0, initial_y), max_radius_mm=252.0)

    return _clamp_workspace(x_mm, y_mm)





def clamp_mid_hover_target_mm(

    anchor_x: float,

    anchor_y: float,

    cur_x: float,

    cur_y: float,

    dx_mm: float,

    dy_mm: float,

    max_step_mm: float = 8.0,

    max_total_shift_mm: float = 16.0,

) -> tuple[float, float]:

    """Clamp mid-hover XY step to [-8, +8] mm and cumulative drift from anchor to <= 16 mm."""

    step_x = max(-max_step_mm, min(max_step_mm, float(dx_mm)))

    step_y = max(-max_step_mm, min(max_step_mm, float(dy_mm)))

    cand_x = max(

        anchor_x - max_total_shift_mm,

        min(anchor_x + max_total_shift_mm, float(cur_x) + step_x),

    )

    cand_y = max(

        anchor_y - max_total_shift_mm,

        min(anchor_y + max_total_shift_mm, float(cur_y) + step_y),

    )

    return _clamp_workspace(cand_x, cand_y)





def _move_staggered(

    client: Any,

    targets: dict[int, int],

    duration_ms: int,

    stagger_s: float = 0.07,

) -> None:

    """Send servo targets with 70ms staggering so peak inrush current never browns out Pi 5."""

    items = list(targets.items())

    for idx, (sid, pos) in enumerate(items):

        client.move(int(sid), int(pos), duration_ms=duration_ms)

        if idx + 1 < len(items) and stagger_s > 0.0:

            time.sleep(stagger_s)





def _move_smooth_scurve(

    client: Any,

    start_pulses: dict[int, int],

    target_pulses: dict[int, int],

    duration_ms: int,

    step_ms: int = 175,

    session: LiveVisionSession | None = None,

    stage: str = "",

    status_line: str = "",

    target_id1: float | None = None,

    target_id2: float | None = None,

    detect: bool = False,

    detect_person_live: bool = False,

    early_stop_on_plier: bool = False,

    max_duration_ms: int = 1600,

) -> dict[int, int]:

    """Execute a delta-filtered, staggered hardware-timed move while pumping vision concurrently."""

    del step_ms

    cur_pulses = dict(start_pulses)

    changed = {

        int(k): int(v)

        for k, v in target_pulses.items()

        if int(k) not in start_pulses or abs(int(v) - int(start_pulses[int(k)])) >= 2

    }

    if not changed:

        return cur_pulses

    max_delta = max(

        (abs(int(v) - int(start_pulses.get(int(k), v))) for k, v in changed.items()),

        default=0,

    )

    eff_ms = max(450, min(max(1600, int(max_duration_ms)), max(int(duration_ms), max_delta * 3)))

    _move_staggered(client, changed, duration_ms=eff_ms, stagger_s=0.07)

    cur_pulses.update({int(k): int(v) for k, v in target_pulses.items()})

    wait_s = (eff_ms / 1000.0) + 0.12

    scan_t0 = time.monotonic()

    if session is not None:

        id1_0, id2_0 = session.id1_pulse, session.id2_pulse

        t_end = scan_t0 + wait_s

        dur_s = max(0.05, eff_ms / 1000.0)

        while not session.aborted:

            now = time.monotonic()

            frac = min(1.0, (now - scan_t0) / dur_s)

            if target_id1 is not None:

                session.id1_pulse = id1_0 + frac * (float(target_id1) - id1_0)

            if target_id2 is not None:

                session.id2_pulse = id2_0 + frac * (float(target_id2) - id2_0)

            if detect_person_live:

                session.step_person_frame(stage=stage, status_line=status_line)

            else:

                session.step_frame(stage=stage, status_line=status_line, detect=detect)

            if early_stop_on_plier and session._last_pose is not None and session._last_pose_time >= scan_t0:

                return cur_pulses

            if now >= t_end:

                break

            time.sleep(0.010)

        if target_id1 is not None:

            session.id1_pulse = float(target_id1)

        if target_id2 is not None:

            session.id2_pulse = float(target_id2)

    else:

        time.sleep(wait_s)

    return cur_pulses





def _execute_z_segments(

    planner: ArmPiFPVPickPlanner,

    client: Any,

    waypoints: list[Any],

    total_duration_ms: int,

    final_pause_s: float,

    stage: str,

    dry_run: bool = False,

    session: LiveVisionSession | None = None,

    include_roll: bool = False,

    settle_tol_pulse: int = 8,

    settle_timeout_s: float = 0.85,

) -> dict[int, int]:

    """Execute straight-line Cartesian Z waypoints sequentially for smooth motion."""

    n = max(1, len(waypoints))

    seg_ms = max(240, int(round(total_duration_ms / n)))

    last_targets: dict[int, int] = {}

    for idx, wp in enumerate(waypoints):

        if session is not None and session.aborted:

            break

        raw_t = {6: wp.pulses[6], 5: wp.pulses[5], 4: wp.pulses[4], 3: wp.pulses[3]}

        if include_roll:

            raw_t[2] = wp.pulses[2]

        last_targets = planner._apply_trim(raw_t)

        is_last = idx + 1 == n

        pause = final_pause_s if is_last else 0.02

        print(f"    [{stage.lower()} {idx + 1}/{n}] pitch={wp.pitch_deg:5.1f}deg dur={seg_ms:4d}ms targets={last_targets}")

        if not dry_run:

            _move_staggered(client, last_targets, duration_ms=seg_ms)

            wait_s = (seg_ms / 1000.0) + pause

            if session is not None:

                session.pump_move(

                    wait_s,

                    stage=stage,

                    status_line=f"seg {idx + 1}/{n} targets={last_targets}",

                    target_id2=last_targets.get(2),

                    move_seconds=seg_ms / 1000.0,

                )

            else:

                time.sleep(wait_s)

    if not dry_run and last_targets and (session is None or not session.aborted):

        wait_for_servo_settle(

            client,

            last_targets,

            timeout_s=settle_timeout_s,

            poll_interval_s=0.05,

            tol_pulse=settle_tol_pulse,

        )

    return last_targets





def _execute_open_loop(

    plan: PickPlan,

    client: Any,

    dry_run: bool,

    servo_direction: dict[int, int] | None = None,

    snap_dir: Path | None = None,

    arm_url: str = "http://127.0.0.1:8080",

    session: LiveVisionSession | None = None,

    planner: ArmPiFPVPickPlanner | None = None,

) -> None:

    print(

        f"[ArmPi-FPV Pick Plan] target=({plan.x_mm:.1f}, {plan.y_mm:.1f}, {plan.z_mm:.1f}) mm, "

        f"roll={plan.grasp_angle_deg:.1f} deg"

    )

    for tag, sol in (

        ("approach", plan.approach_sol),

        ("grasp", plan.grasp_sol),

        ("lift", plan.lift_sol),

    ):

        fk = forward_kinematics_mm(sol.pulses, servo_direction=servo_direction)

        print(

            f"  IK {tag:8s}: pitch={sol.pitch_deg:6.1f} deg | pulses={sol.pulses} "

            f"| FK=({fk['x']:.1f}, {fk['y']:.1f}, {fk['z']:.1f}) mm"

        )



    for step in plan.steps:

        if session is not None and session.aborted:

            break

        if planner is not None and step.name in ("descend_to_grasp", "lift_plier"):

            cfg = planner.config

            if step.name == "descend_to_grasp":

                wps = interpolate_linear_z_trajectory(

                    plan.x_mm,

                    plan.y_mm,

                    z_start_mm=plan.z_mm + cfg.approach_z_mm,

                    z_end_mm=plan.z_mm,

                    num_steps=3,

                    target_pitch_deg=cfg.target_pitch_deg,

                    pitch_range=cfg.pitch_range,

                    roll_deg=plan.grasp_angle_deg,

                    current_pulses=plan.approach_sol.pulses,

                    servo_direction=servo_direction,

                    start_pitch_deg=plan.approach_sol.pitch_deg,

                )

            else:

                wps = interpolate_linear_z_trajectory(

                    plan.x_mm,

                    plan.y_mm,

                    z_start_mm=plan.z_mm,

                    z_end_mm=plan.z_mm + cfg.lift_z_mm,

                    num_steps=3,

                    target_pitch_deg=cfg.target_pitch_deg,

                    pitch_range=cfg.pitch_range,

                    roll_deg=plan.grasp_angle_deg,

                    current_pulses=plan.grasp_sol.pulses,

                    servo_direction=servo_direction,

                    start_pitch_deg=plan.grasp_sol.pitch_deg,

                )

            print(f"  -> {step.name:18s}: 3-seg vertical dur={step.duration_ms:4d}ms")

            is_descend = step.name == "descend_to_grasp"

            _execute_z_segments(

                planner,

                client,

                wps,

                total_duration_ms=step.duration_ms,

                final_pause_s=step.pause_s,

                stage=step.name.upper(),

                dry_run=dry_run,

                session=session,

                include_roll=False,

                settle_tol_pulse=8 if is_descend else 16,

                settle_timeout_s=0.85 if is_descend else 0.50,

            )

            if not dry_run and step.name == "descend_to_grasp":

                _save_snapshot(arm_url, snap_dir, step.name, session=session)

            continue



        print(f"  -> {step.name:18s}: dur={step.duration_ms:4d}ms targets={step.targets}")

        if not dry_run:

            _move_staggered(client, step.targets, duration_ms=step.duration_ms)

            wait_s = (step.duration_ms / 1000.0) + step.pause_s

            if session is not None:

                session.pump_move(

                    wait_s,

                    stage=step.name.upper(),

                    status_line=f"targets={step.targets}",

                    target_id1=step.targets.get(1),

                    target_id2=step.targets.get(2),

                    move_seconds=step.duration_ms / 1000.0,

                )

            else:

                time.sleep(wait_s)

            if step.name in ("open_and_aim_base", "descend_to_grasp", "close_gripper", "carry_retract"):

                _save_snapshot(arm_url, snap_dir, step.name, session=session)





def _get_handle_centroid(xyxy: tuple[float, float, float, float], frame_bgr: Any, w_img: int, h_img: int) -> tuple[float, float] | None:

    """Extract colored handle mask centroid as grasp point.



    Returns (gx, gy) in frame coords, or None if no colored handle found.

    """

    import cv2

    import numpy as np



    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]

    x1, y1 = max(0, x1), max(0, y1)

    x2, y2 = min(w_img, x2), min(h_img, y2)

    rw, rh = x2 - x1, y2 - y1

    if rw < 20 or rh < 20:

        return None



    roi = frame_bgr[y1:y2, x1:x2]

    colored, dark = _extract_colored_and_dark_masks(

        roi,

        dark_cap=88.0,

        dark_drop=52.0,

        open_ksize=5,

        offset_xy=(x1, y1),

        frame_shape=(h_img, w_img),

        apply_edge_guards=False,

    )



    if int(colored.sum()) < 60:

        return None



    # Use colored handle region centroid as grasp point

    cy, cx = np.where(colored > 0)

    if cx.size == 0:

        return None

    gx = float(x1 + cx.mean())

    gy = float(y1 + cy.mean())

    return (gx, gy)





def _execute_lane_centered_pick(

    session: LiveVisionSession,

    pick_cfg: PickConfig,

    servo_dir: dict[int, int],

    initial_x: float,

    initial_y: float,

    z_mm: float,

    initial_roll_deg: float,

    client: Any,

    dry_run: bool,

    snap_dir: Path | None,

    arm_url: str,

    firm_grip_margin_pulses: int = 26,

    *,

    handle_only: bool = False,

) -> None:

    import numpy as np



    x_mm, y_mm = resolve_initial_pick_target_mm(initial_x, initial_y)

    # Keep pure YOLO during high hover (z=83mm) so table clutter/wires cannot hijack centering;
    # foreground fallback is enabled only at close-up mid_hover (z=24mm).
    session._allow_fg_fallback = False

    session._locked_grasp_px = None

    cur_pos = (

        client.get_positions()

        if not dry_run

        else {6: 500, **SAFE_CARRY_PULSES, 1: pick_cfg.gripper_open_pulse}

    )

    if 1 in cur_pos:

        session.id1_pulse = float(cur_pos[1])

    if 2 in cur_pos:

        session.id2_pulse = float(cur_pos[2])



    planner = ArmPiFPVPickPlanner(pick_cfg)

    if dry_run:

        plan = planner.build_pick_plan(

            x_mm, y_mm, z_mm, grasp_angle_deg=initial_roll_deg, current_pulses=cur_pos

        )

        _execute_open_loop(

            plan, client, dry_run=True, servo_direction=servo_dir, snap_dir=snap_dir, arm_url=arm_url, session=session

        )

        return



    # ---- handle-only mode: skip lane centering/spine scoring ----

    if handle_only:

        print("[Handle-Only Pick] skipping lane centering & spine scoring; using initialized target")

        # Skip straight to approach kinematics with initialized x_mm/y_mm

        # The arm will move to the initialized target position

    # If arm started extended from a prior run, tuck safely first so zero-ref lane sees known view

    if not handle_only and cur_pos.get(5, 625) < 560:

        tuck_targets = planner._apply_trim({1: pick_cfg.gripper_open_pulse, **SAFE_CARRY_PULSES, 6: 500})

        print(f"  -> retract_before_pick: dur= 900ms targets={tuck_targets}")

        _move_staggered(client, tuck_targets, duration_ms=900)

        session.pump_move(

            1.15,

            stage="RETRACT_RESET",

            status_line="Resetting arm to carry pose",

            target_id1=tuck_targets[1],

            target_id2=tuck_targets[2],

            move_seconds=0.90,

        )

        cur_pos = dict(tuck_targets)



    z_approach = z_mm + pick_cfg.approach_z_mm

    yaw0 = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0

    approach_sol = search_kinematics_solutions(

        x_mm,

        y_mm,

        z_approach,

        target_pitch_deg=pick_cfg.target_pitch_deg,

        pitch_range=pick_cfg.pitch_range,

        roll_deg=yaw0,

        current_pulses=cur_pos,

        servo_direction=servo_dir,

    )



    print(

        f"[ArmPi-FPV Lane Pick] init=({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f})mm, "

        f"init_roll={initial_roll_deg:+.1f}deg, open={pick_cfg.gripper_open_pulse}"

    )

    open_targets = planner._apply_trim({1: pick_cfg.gripper_open_pulse, 2: 500, 6: approach_sol.pulses[6]})

    print(f"  -> open_and_aim_base : dur= 650ms targets={open_targets}")

    cur_arm = _move_smooth_scurve(

        client,

        cur_pos,

        open_targets,

        duration_ms=650,

        session=session,

        stage="OPEN_AND_AIM",

        status_line=f"Zeroing ID2=500 & opening ID1={open_targets[1]}",

        target_id1=open_targets[1],

        target_id2=open_targets[2],

    )

    if session._last_frame is not None:

        session.lane_spec = calibrate_zero_reference_lane(session._last_frame, base_spec=session.lane_spec)

        session.tracked_lane = None

        session.update_lane(session._last_frame)

        print(

            f"  [Zero-Ref Lane] L0=({session.lane_spec.left_tip_x:.1f},{session.lane_spec.tips_y:.1f}) "

            f"R0=({session.lane_spec.right_tip_x:.1f},{session.lane_spec.tips_y:.1f}) "

            f"zero_axis={session.lane_spec.zero_axis_deg:+.1f}deg target=({session.lane_spec.target_x:.1f},{session.lane_spec.target_y:.1f})"

        )

    _save_snapshot(arm_url, snap_dir, "open_and_aim_base", session=session)

    if session.aborted:

        return (False, "aborted")



    hover_targets = planner._apply_trim(

        {2: 500, 3: approach_sol.pulses[3], 4: approach_sol.pulses[4], 5: approach_sol.pulses[5]}

    )

    print(f"  -> approach_above    : dur={pick_cfg.approach_duration_ms:4d}ms z={z_approach:.1f}mm targets={hover_targets}")

    orig_spec = session.lane_spec

    try:

        approach_hover_fwd = _parallax_hover_px(

            approach_sol.pitch_deg, z_approach, orig_spec.hover_forward_px

        )

        session.lane_spec = replace(

            orig_spec,

            hover_forward_px=approach_hover_fwd,

            target_y=float(orig_spec.tips_y) - approach_hover_fwd,

        )

        cur_arm = _move_smooth_scurve(

            client,

            cur_arm,

            hover_targets,

            duration_ms=pick_cfg.approach_duration_ms,

            session=session,

            stage="APPROACH_ABOVE",

            status_line=f"hover ({x_mm:.1f},{y_mm:.1f},{z_approach:.1f})mm",

            detect=True,

        )

        # Keep zero-reference lane from open_and_aim_base and lock closest handle at hover

        session.preferred_handle_side = None

        session._locked_grasp_px = None

        try:

            lock_pose, _ = session.get_fresh_pose_or_wait(

                stage="SCAN_AND_LOCK",

                status_line="Locking pliers joint at hover...",

                max_age_s=0.35,

                timeout_s=2.5,

            )

            session._locked_grasp_px = lock_pose.grasp_px

        except SystemExit:

            pass

        _save_snapshot(arm_url, snap_dir, "approach_above", session=session)



        # ---- handle-only mode: skip lane centering & spine scoring ----

        if handle_only:

            # Set ref_pulses for the rest of the pipeline; skip lane centering iterations

            ref_pulses = dict(approach_sol.pulses)

            final_img_roll_deg = initial_roll_deg  # use detected roll, skip zero-lane matching

        else:

            # Closed-loop centering with unobstructed ID2=500 onto tracked forward gripper-tips lane

            roll_samples_deg: list[float] = []

            final_img_roll_deg = initial_roll_deg

            ref_pulses = dict(approach_sol.pulses)

            for it in range(5):

                if session.aborted:

                    return (False, "aborted")

                try:

                    pose, lane = session.get_fresh_pose_or_wait(

                        stage="LANE_CENTER",

                        status_line=f"iter {it + 1}/5 centering in zero-ref forward lane...",

                        max_age_s=0.30,

                        timeout_s=2.5,

                    )

                except SystemExit:

                    print(f"  [lane iter {it + 1}] lost sight of pliers, locking ({x_mm:.1f}, {y_mm:.1f}) mm")

                    break



                sample_roll = compute_matched_roll_from_zero_lane(pose.major_axis_deg, orig_spec)

                roll_samples_deg.append(sample_roll)

                final_img_roll_deg = smooth_axis_angles_deg(roll_samples_deg[-4:])

                cur_yaw = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0

                dx_mm, dy_mm, centered = lane_centering_step_mm(

                    pose.grasp_px, lane, gain_mm_per_px=0.22, max_step_mm=16.0, yaw_deg=cur_yaw

                )

                print(

                    f"  [lane iter {it + 1}] grasp=({pose.grasp_px[0]:.1f},{pose.grasp_px[1]:.1f})px "

                    f"target=({lane.target_x:.1f},{lane.target_y:.1f})px match_roll={final_img_roll_deg:+.1f}deg "

                    f"-> dXY=({dx_mm:+.1f},{dy_mm:+.1f})mm centered={centered}"

                )

                if centered:

                    session.pump_move(0.10, stage="LANE_LOCKED", status_line=f"centered! roll={final_img_roll_deg:+.1f}deg", detect=True)

                    _save_snapshot(arm_url, snap_dir, "lane_locked", session=session)

                    break



                cand_x, cand_y = _clamp_workspace(x_mm + dx_mm, y_mm + dy_mm)

                if (cand_x, cand_y) == (x_mm, y_mm):

                    break

                cur_yaw = degrees(atan2(cand_x, cand_y)) if hypot(cand_x, cand_y) > 1e-6 else 0.0

                sol_step = search_kinematics_solutions(

                    cand_x,

                    cand_y,

                    z_approach,

                    target_pitch_deg=pick_cfg.target_pitch_deg,

                    pitch_range=pick_cfg.pitch_range,

                    roll_deg=cur_yaw,

                    current_pulses=ref_pulses,

                    servo_direction=servo_dir,

                )

                x_mm, y_mm = cand_x, cand_y

                ref_pulses = dict(sol_step.pulses)

                step_hover_fwd = _parallax_hover_px(

                    sol_step.pitch_deg, z_approach, orig_spec.hover_forward_px

                )

                session.lane_spec = replace(

                    orig_spec,

                    hover_forward_px=step_hover_fwd,

                    target_y=float(orig_spec.tips_y) - step_hover_fwd,

                )

                step_targets = planner._apply_trim(

                    {6: sol_step.pulses[6], 5: sol_step.pulses[5], 4: sol_step.pulses[4], 3: sol_step.pulses[3]}

                )

                cur_arm = _move_smooth_scurve(

                    client,

                    cur_arm,

                    step_targets,

                duration_ms=420,

                step_ms=140,

                session=session,

                stage="LANE_CENTER",

                status_line=f"moving -> ({x_mm:.1f},{y_mm:.1f})mm",

                detect=True,

            )



        # Pre-drop mid-height lane lock (z_mm + 26 mm) BEFORE rolling ID2 so camera stays unobstructed
        session._allow_fg_fallback = True

        z_mid = z_mm + 26.0

        mid_anchor_x, mid_anchor_y = x_mm, y_mm

        mid_pitch_deg = pick_cfg.target_pitch_deg

        final_yaw_deg = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0

        sol_mid = search_kinematics_solutions(

            x_mm,

            y_mm,

            z_mid,

            target_pitch_deg=pick_cfg.target_pitch_deg,

            pitch_range=pick_cfg.pitch_range,

            roll_deg=final_yaw_deg,

            current_pulses=ref_pulses,

            servo_direction=servo_dir,

        )

        ref_pulses = dict(sol_mid.pulses)

        mid_pitch_deg = sol_mid.pitch_deg

        mid_hover_fwd = max(

            float(orig_spec.hover_forward_px),

            _parallax_hover_px(mid_pitch_deg, z_mid, orig_spec.hover_forward_px),

        )

        session.lane_spec = replace(

            orig_spec,

            hover_forward_px=mid_hover_fwd,

            target_y=float(orig_spec.tips_y) - mid_hover_fwd,

        )

        mid_targets = planner._apply_trim(

            {6: sol_mid.pulses[6], 5: sol_mid.pulses[5], 4: sol_mid.pulses[4], 3: sol_mid.pulses[3], 2: 500}

        )

        print(f"  -> mid_hover         : dur= 650ms z={z_mid:.1f}mm targets={mid_targets}")

        cur_arm = _move_smooth_scurve(

            client,

            cur_arm,

            mid_targets,

            duration_ms=650,

            session=session,

            stage="MID_HOVER",

            status_line=f"Pre-drop lane refine z={z_mid:.1f}mm",

            target_id2=500,

            detect=True,

        )

        session._last_pose = None

        for m_it in range(2):

            if session.aborted:

                break

            if handle_only:

                # In handle-only mode, just wait without lane centering/roll computation

                import time

                time.sleep(0.5)

                continue

            try:

                pose_m, lane_m = session.get_fresh_pose_or_wait(

                    stage="MID_HOVER_CHECK",

                    status_line=f"mid refine {m_it + 1}/2...",

                    max_age_s=0.30,

                    timeout_s=2.0,

                )

            except SystemExit:

                break

            cur_yaw_m = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0

            if hypot(pose_m.grasp_px[0] - lane_m.target_x, pose_m.grasp_px[1] - lane_m.target_y) > 185.0:

                print("  [mid iter] outlier jump rejected -> keeping locked target")

                break

            dx_m, dy_m, centered_m = lane_centering_step_mm(

                pose_m.grasp_px, lane_m, gain_mm_per_px=0.22, max_step_mm=8.0, yaw_deg=cur_yaw_m

            )

            sample_roll_m = compute_matched_roll_from_zero_lane(pose_m.major_axis_deg, orig_spec)

            roll_samples_deg.append(sample_roll_m)

            final_img_roll_deg = smooth_axis_angles_deg(roll_samples_deg[-4:])

            print(

                f"  [mid iter {m_it + 1}] grasp=({pose_m.grasp_px[0]:.1f},{pose_m.grasp_px[1]:.1f})px "

                f"target=({lane_m.target_x:.1f},{lane_m.target_y:.1f})px match_roll={final_img_roll_deg:+.1f}deg "

                f"-> dXY=({dx_m:+.1f},{dy_m:+.1f})mm centered={centered_m}"

            )

            if centered_m:

                break

            cand_x, cand_y = clamp_mid_hover_target_mm(

                mid_anchor_x, mid_anchor_y, x_mm, y_mm, dx_m, dy_m

            )

            if (cand_x, cand_y) == (x_mm, y_mm):

                break

            cur_yaw = degrees(atan2(cand_x, cand_y)) if hypot(cand_x, cand_y) > 1e-6 else 0.0

            sol_m2 = search_kinematics_solutions(

                cand_x,

                cand_y,

                z_mid,

                target_pitch_deg=mid_pitch_deg,

                pitch_range=pick_cfg.pitch_range,

                roll_deg=cur_yaw,

                current_pulses=ref_pulses,

                servo_direction=servo_dir,

            )

            x_mm, y_mm = cand_x, cand_y

            ref_pulses = dict(sol_m2.pulses)

            mid_pitch_deg = sol_m2.pitch_deg

            mid_hover_fwd = max(

                float(orig_spec.hover_forward_px),

                _parallax_hover_px(mid_pitch_deg, z_mid, orig_spec.hover_forward_px),

            )

            session.lane_spec = replace(

                orig_spec,

                hover_forward_px=mid_hover_fwd,

                target_y=float(orig_spec.tips_y) - mid_hover_fwd,

            )

            m2_targets = planner._apply_trim(

                {6: sol_m2.pulses[6], 5: sol_m2.pulses[5], 4: sol_m2.pulses[4], 3: sol_m2.pulses[3], 2: 500}

            )

            cur_arm = _move_smooth_scurve(

                client,

                cur_arm,

                m2_targets,

                duration_ms=400,

                step_ms=140,

                session=session,

                stage="MID_HOVER",

                status_line=f"mid -> ({x_mm:.1f},{y_mm:.1f})mm",

                target_id2=500,

                detect=True,

            )

        _save_snapshot(arm_url, snap_dir, "mid_hover", session=session)

    finally:

        session.lane_spec = orig_spec



    # Align ID2 wrist roll right before final vertical descent

    if handle_only:

        world_roll_deg = initial_roll_deg  # use detected roll, skip zero-lane matching

    else:

        final_yaw_deg = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0

        world_roll_deg = normalize_axis_angle(final_yaw_deg + final_img_roll_deg)



    pre_plan = planner.build_pick_plan(

        x_mm, y_mm, z_mm, grasp_angle_deg=world_roll_deg, current_pulses=ref_pulses

    )

    orient_targets = planner._apply_trim({2: pre_plan.grasp_sol.pulses[2]})

    roll_desc = " (handle-only)" if handle_only else ""

    print(

        f"[ArmPi-FPV Matched Pick] target=({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f})mm, "

        f"img_roll={final_img_roll_deg:+.1f}deg, ID2={orient_targets[2]}{roll_desc}"

    )

    print(f"  -> align_wrist_roll  : dur={pick_cfg.roll_duration_ms:4d}ms targets{roll_desc}= {orient_targets}")

    cur_arm = _move_smooth_scurve(

        client,

        cur_arm,

        orient_targets,

        duration_ms=pick_cfg.roll_duration_ms,

        step_ms=150,

        session=session,

        stage="ALIGN_WRIST_ROLL",

        status_line=f"Wrist roll{roll_desc} ({final_img_roll_deg:+.1f}deg)",

        target_id2=orient_targets[2],

    )

    _save_snapshot(arm_url, snap_dir, "align_wrist_roll", session=session)



    descend_waypoints = interpolate_linear_z_trajectory(

        x_mm,

        y_mm,

        z_start_mm=z_mid,

        z_end_mm=z_mm,

        num_steps=3,

        target_pitch_deg=pick_cfg.target_pitch_deg,

        pitch_range=pick_cfg.pitch_range,

        roll_deg=world_roll_deg,

        current_pulses=ref_pulses,

        servo_direction=servo_dir,

        start_pitch_deg=mid_pitch_deg,

    )

    grasp_sol = descend_waypoints[-1]

    lift_waypoints = interpolate_linear_z_trajectory(

        x_mm,

        y_mm,

        z_start_mm=z_mm,

        z_end_mm=z_mm + pick_cfg.lift_z_mm,

        num_steps=3,

        target_pitch_deg=pick_cfg.target_pitch_deg,

        pitch_range=pick_cfg.pitch_range,

        roll_deg=world_roll_deg,

        current_pulses=grasp_sol.pulses,

        servo_direction=servo_dir,

        start_pitch_deg=grasp_sol.pitch_deg,

    )

    pre_close = max(300, pick_cfg.gripper_closed_pulse - 80)



    if not session.aborted:

        print(f"  -> descend_to_grasp  : 3-seg vertical z={z_mid:.1f}->{z_mm:.1f}mm")

        _execute_z_segments(

            planner,

            client,

            descend_waypoints,

            total_duration_ms=pick_cfg.descend_duration_ms,

            final_pause_s=0.25,

            stage="DESCEND_TO_GRASP",

            dry_run=dry_run,

            session=session,

            include_roll=True,

            settle_tol_pulse=8,

            settle_timeout_s=0.85,

        )

        _save_snapshot(arm_url, snap_dir, "descend_to_grasp", session=session)



    for g_name, g_pulse, g_pause in (

        ("pre_close_gripper", pre_close, 0.20),

        ("close_gripper", pick_cfg.gripper_closed_pulse, 0.35),

    ):

        if session.aborted:

            break

        g_targets = planner._apply_trim({1: g_pulse})

        print(f"  -> {g_name:18s}: dur={pick_cfg.grasp_duration_ms:4d}ms targets={g_targets}")

        _move_staggered(client, g_targets, duration_ms=pick_cfg.grasp_duration_ms)

        session.pump_move(

            (pick_cfg.grasp_duration_ms / 1000.0) + g_pause,

            stage=g_name.upper(),

            status_line=f"targets={g_targets}",

            target_id1=g_targets[1],

            move_seconds=pick_cfg.grasp_duration_ms / 1000.0,

        )

        if g_name == "close_gripper":

            wait_for_servo_settle(client, {1: pre_close}, timeout_s=0.35, poll_interval_s=0.05, tol_pulse=30)

        _save_snapshot(arm_url, snap_dir, g_name, session=session)



    lift_pos: dict[int, int] = {}

    if not session.aborted:

        print(f"  -> lift_plier        : 3-seg vertical z={z_mm:.1f}->{z_mm + pick_cfg.lift_z_mm:.1f}mm")

        _execute_z_segments(

            planner,

            client,

            lift_waypoints,

            total_duration_ms=pick_cfg.lift_duration_ms,

            final_pause_s=0.20,

            stage="LIFT_PLIER",

            dry_run=dry_run,

            session=session,

            include_roll=False,

            settle_tol_pulse=16,

            settle_timeout_s=0.50,

        )

        lift_pos = read_hardware_positions(client)

        lift_ok, lift_reason = verify_pliers_picked(

            lift_pos.get(1),

            closed_pulse=pick_cfg.gripper_closed_pulse,

            open_pulse=pick_cfg.gripper_open_pulse,

            min_stall_margin=firm_grip_margin_pulses,

        )

        print(f"  [pick verify lift] picked={lift_ok} reason={lift_reason} pos={lift_pos}")

        if not lift_ok:

            return (False, lift_reason)



    if not session.aborted:

        carry_targets = planner._apply_trim(SAFE_CARRY_PULSES)

        print(f"  -> carry_retract     : dur={pick_cfg.carry_duration_ms:4d}ms targets={carry_targets}")

        _move_smooth_scurve(

            client,

            {**grasp_sol.pulses, 6: lift_waypoints[-1].pulses[6]},

            carry_targets,

            duration_ms=pick_cfg.carry_duration_ms,

            session=session,

            stage="CARRY_RETRACT",

            status_line=f"targets={carry_targets}",

            target_id2=carry_targets.get(2),

        )

        wait_for_servo_settle(client, carry_targets, timeout_s=0.45, poll_interval_s=0.05, tol_pulse=22)

        _save_snapshot(arm_url, snap_dir, "carry_retract", session=session)



    if session.aborted:

        return (False, "aborted")

    post_pick = read_hardware_positions(client)

    picked_ok, pick_reason = evaluate_two_stage_grasp(

        lift_pos,

        post_pick,

        closed_pulse=pick_cfg.gripper_closed_pulse,

        open_pulse=pick_cfg.gripper_open_pulse,

        min_stall_margin=firm_grip_margin_pulses,

        max_slip_pulses=18,

    )

    print(f"  [pick verify] picked={picked_ok} reason={pick_reason} pos={post_pick}")

    return (picked_ok, pick_reason)





def _execute_person_handover(

    session: LiveVisionSession,

    client: Any,

    planner: ArmPiFPVPickPlanner,

    pick_cfg: PickConfig,

    servo_dir: dict[int, int],

    snap_dir: Path | None,

    arm_url: str,

    dry_run: bool,

    release_timeout_s: float = 5.0,

) -> None:

    """Extend held pliers, sweep base ID6 to find a person, face them, and release within 5s."""

    hand_over_pulse = search_kinematics_solutions(

        0.0,

        175.0,

        245.0,

        target_pitch_deg=0.0,

        pitch_range=(-35.0, 35.0),

        roll_deg=0.0,

        current_pulses=dict(SAFE_CARRY_PULSES),

        servo_direction=dict(servo_dir),

    )

    handover_pulses = planner._apply_trim(hand_over_pulse.pulses)

    session._person_hits = 0

    session._person_boxes = []

    print(f"  -> hand_over         : dur=1000ms targets={handover_pulses}")

    if not dry_run:

        start_arm = read_hardware_positions(client) or dict(SAFE_CARRY_PULSES)

        cur_arm = _move_smooth_scurve(

            client,

            start_arm,

            handover_pulses,

            duration_ms=1000,

            session=session,

            stage="HANDOVER",

            status_line="Extending & scanning for person...",

            target_id2=handover_pulses.get(2),

            detect_person_live=True,

        )

        person_box: tuple[int, int, int, int] | None = None

        person_detected = session._person_hits >= 2

        if person_detected and getattr(session, "_person_boxes", None):

            person_box = max(session._person_boxes, key=lambda b: b[2] * b[3])

        elif not session.aborted:

            # Fast base-yaw (ID6) sweep to find person while keeping gripper closed!

            person_detected, person_box, cur_arm = scan_for_person(

                session,

                client,

                cur_arm=cur_arm,

                sweep_pulses=(500, 360, 640, 220, 780),

            )

        if person_detected and person_box is not None and not session.aborted:

            frame = getattr(session, "_last_frame", None)

            frame_w = int(frame.shape[1]) if frame is not None else 640

            cur_id6 = int(cur_arm.get(6, handover_pulses.get(6, 500)))

            face_id6 = compute_person_face_id6_pulse(

                cur_id6,

                person_box,

                frame_w=frame_w,

                id6_dir=int(servo_dir.get(6, -1)),

            )

            if abs(face_id6 - cur_id6) >= 8:

                print(f"  -> face_person       : ID6 {cur_id6} -> {face_id6}")

                cur_arm = _move_smooth_scurve(

                    client,

                    cur_arm,

                    {6: face_id6},

                    duration_ms=550,

                    session=session,

                    stage="HANDOVER_FACE",

                    status_line=f"Facing person (ID6={face_id6})",

                    detect_person_live=True,

                )

            # After detecting and facing the person, extend 65mm further toward them (keeping ID 6).
            reach_sol = search_kinematics_solutions(
                0.0,
                240.0,
                215.0,
                target_pitch_deg=0.0,
                pitch_range=(-35.0, 35.0),
                roll_deg=0.0,
                current_pulses=dict(SAFE_CARRY_PULSES),
                servo_direction=dict(servo_dir),
            )
            reach_pulses = planner._apply_trim(reach_sol.pulses)
            reach_targets = {sid: pos for sid, pos in reach_pulses.items() if sid != 6}
            print(f"  -> extend_to_person  : dur=750ms y=240.0mm z=215.0mm targets={reach_targets}")
            cur_arm = _move_smooth_scurve(
                client,
                cur_arm,
                reach_targets,
                duration_ms=750,
                session=session,
                stage="HANDOVER_REACH",
                status_line="Reaching closer to person...",
                target_id2=reach_targets.get(2),
                detect_person_live=True,
            )

        if not session.aborted:

            wait_deadline = time.monotonic() + max(0.0, float(release_timeout_s))

            label = (

                "Person found! Releasing in"

                if person_detected

                else "No person found; releasing in"

            )

            base_id3 = int(cur_arm.get(3, handover_pulses.get(3, 236)))
            base_id5 = int(cur_arm.get(5, handover_pulses.get(5, 574)))
            wave_idx = 0
            next_wave_t = time.monotonic() + 0.15

            while time.monotonic() < wait_deadline and not session.aborted:

                now = time.monotonic()
                rem_s = max(0.0, wait_deadline - now)

                # Gently nod wrist/arm up and down like calling the person over.
                if person_detected and now >= next_wave_t and rem_s > 0.45:
                    delta3 = 45 if (wave_idx % 2 == 0) else -45
                    delta5 = 18 if (wave_idx % 2 == 0) else -18
                    wave_id3 = max(120, min(560, base_id3 + delta3))
                    wave_id5 = max(430, min(620, base_id5 + delta5))
                    _move_staggered(client, {3: wave_id3, 5: wave_id5}, duration_ms=420, stagger_s=0.07)
                    cur_arm[3] = wave_id3
                    cur_arm[5] = wave_id5
                    wave_idx += 1
                    next_wave_t = now + 0.65

                session.step_person_frame(

                    stage="HANDOVER",

                    status_line=f"{label} {rem_s:.1f}s...",

                )

                time.sleep(0.05)

            if person_detected and not session.aborted:
                _move_staggered(client, {3: base_id3, 5: base_id5}, duration_ms=300, stagger_s=0.07)
                cur_arm[3] = base_id3
                cur_arm[5] = base_id5

        _save_snapshot(arm_url, snap_dir, "handover", session=session)



        release_targets = planner._apply_trim({1: pick_cfg.gripper_open_pulse})

        print(f"  -> release_gripper   : dur={pick_cfg.grasp_duration_ms:4d}ms targets={release_targets}")

        _move_staggered(client, release_targets, duration_ms=pick_cfg.grasp_duration_ms)

        session.pump_move(

            (pick_cfg.grasp_duration_ms / 1000.0) + 0.35,

            stage="RELEASE",

            status_line="Released pliers into hand!",

            target_id1=release_targets[1],

            move_seconds=pick_cfg.grasp_duration_ms / 1000.0,

            detect=False,

        )

        wait_for_servo_settle(client, release_targets, timeout_s=0.6, poll_interval_s=0.05, tol_pulse=20)

        _save_snapshot(arm_url, snap_dir, "release_gripper", session=session)



        if not session.aborted:

            retract_targets = planner._apply_trim({**SAFE_CARRY_PULSES, 6: 500})

            print(f"  -> post_release_park : dur={pick_cfg.carry_duration_ms:4d}ms targets={retract_targets}")

            _move_smooth_scurve(

                client,

                cur_arm,

                retract_targets,

                duration_ms=pick_cfg.carry_duration_ms,

                session=session,

                stage="DONE",

                status_line=f"Handed over! person_detected={person_detected}",

                target_id2=retract_targets.get(2),

            )

    if session.show_gui and not session.aborted:

        session.pump_move(1.2, stage="DONE", status_line="Complete!", detect=False)





def _scan_and_lock_with_sweep(

    session: LiveVisionSession,

    client: Any,

    pick_cfg: PickConfig,

    servo_dir: dict[int, int],

    vis_raw: dict[str, Any],

    is_dry: bool,

    angle_override: float | None = None,

) -> tuple[float, float, float, float]:

    """Scan initial FOV for pliers; sweep nearby workspace if not visible; lock & return (x_mm, y_mm, roll_deg, conf)."""

    session._allow_fg_fallback = False

    session._locked_grasp_px = None

    cur_pos = (

        client.get_positions()

        if not is_dry

        else {6: 500, **SAFE_CARRY_PULSES, 1: pick_cfg.gripper_open_pulse}

    )

    if not is_dry and (

        cur_pos.get(5, 625) < 560 or cur_pos.get(3, 80) > 150 or cur_pos.get(1, 300) > 360

    ):

        home_scan = {**SAFE_CARRY_PULSES, 6: 500, 1: pick_cfg.gripper_open_pulse}

        cur_pos = _move_smooth_scurve(

            client,

            cur_pos,

            home_scan,

            duration_ms=850,

            session=session,

            stage="SCAN_PARK",

            status_line="Opening & positioning camera to scan workspace...",

            target_id1=pick_cfg.gripper_open_pulse,

            target_id2=500,

        )



    scan_id6 = int(cur_pos.get(6, 500))

    found = None

    session.reset_smoother(min_hits=min(3, int(vis_raw["min_hits"])))

    try:

        found = session.wait_for_stable_plier(

            stage="SCAN_AND_LOCK",

            status_line="Scanning table for Pliers...",

            timeout_s=2.8,

            min_stable_frames=min(3, int(vis_raw["min_hits"])),

        )

    except SystemExit:

        pass



    if found is None and not session.aborted:
        # Always sweep to +90° (875) first, then continuously to -90° (125).
        SWEEP_MIN_PULSE = 125   # -90°
        SWEEP_MAX_PULSE = 875   # +90°
        start_id6 = int(cur_pos.get(6, 500))
        sweep_legs = [
            (SWEEP_MAX_PULSE, "to +90°"),
            (SWEEP_MIN_PULSE, "continuous +90° -> -90°"),
        ]

        fixed_positions = {
            1: cur_pos.get(1, pick_cfg.gripper_open_pulse),
            2: cur_pos.get(2, 500),
            3: cur_pos.get(3, 80),
            4: cur_pos.get(4, 825),
            5: cur_pos.get(5, 500),
        }

        for target_id6, leg_label in sweep_legs:
            if session.aborted or found is not None:
                break
            cur_id6 = int(cur_pos.get(6, start_id6))
            delta = abs(target_id6 - cur_id6)
            if delta < 10:
                continue
            leg_duration_ms = max(1800, int(round(delta * 14.0)))
            print(f"  -> scan_sweep (continuous ID6): {cur_id6} -> {target_id6} ({leg_duration_ms}ms)")
            try:
                cur_pos = _move_smooth_scurve(
                    client,
                    cur_pos,
                    {**fixed_positions, 6: target_id6},
                    duration_ms=leg_duration_ms,
                    session=session,
                    stage="SCAN_ID6_SWEEP",
                    status_line=f"Continuous ID6 sweep ({leg_label})...",
                    detect=True,
                    early_stop_on_plier=True,
                    max_duration_ms=leg_duration_ms,
                )
            except Exception:
                pass

            if session._last_pose is not None and not session.aborted:
                # Immediately read real live ID6 and brake the servo so it does not coast to 875/125.
                try:
                    live_pos = client.get_positions()
                    if live_pos and 6 in live_pos:
                        live_id6 = int(live_pos[6])
                        if abs(live_id6 - int(target_id6)) > 5:
                            client.move(6, live_id6, duration_ms=120)
                        cur_pos = dict(live_pos)
                        scan_id6 = live_id6
                except Exception:
                    pass
                try:
                    found = session.wait_for_stable_plier(
                        stage="SCAN_AND_LOCK",
                        status_line="Locking pliers...",
                        timeout_s=1.2,
                        min_stable_frames=1,
                    )
                except SystemExit:
                    pass
                if found is not None:
                    break

        if found is None:
            print("[SCAN] No pliers found after continuous ID6 sweep; detection complete.")
            raise SystemExit("No pliers found during continuous ID6 sweep.")
        scan_id6 = int(cur_pos.get(6, scan_id6))






    frame, _bbox, conf_val, pose, _ = found

    h, w = frame.shape[:2]

    gx, gy = pose.grasp_px

    lx_mm, ly_mm = _pixel_to_robot_mm(

        gx,

        gy,

        w,

        h,

        ROOT / vis_raw["homography_file"],

        tuple(vis_raw["workspace_center_mm"]),

        float(vis_raw["mm_per_pixel_fallback"]),

    )

    yaw_deg = pulse_to_deg(6, scan_id6, direction=servo_dir.get(6, -1))

    yr = radians(yaw_deg)

    x_mm = lx_mm * cos(yr) + ly_mm * sin(yr)

    y_mm = -lx_mm * sin(yr) + ly_mm * cos(yr)

    roll_deg = float(angle_override) if angle_override is not None else normalize_axis_angle(pose.roll_deg + yaw_deg)

    print(

        f"Locked Pliers (conf={conf_val:.2f}, scan_ID6={scan_id6}, yaw={yaw_deg:+.1f}deg) "

        f"grasp=({gx:.1f}, {gy:.1f})px roll={roll_deg:+.1f}deg -> ({x_mm:.1f}, {y_mm:.1f})mm"

    )

    return (x_mm, y_mm, roll_deg, conf_val)





def main() -> int:

    parser = argparse.ArgumentParser(description="Hiwonder ArmPi-FPV pick-only script for pliers")

    parser.add_argument("--config", type=Path, default=ROOT / "config" / "armpi_fpv_pick.json")

    parser.add_argument("--x", type=float, default=None, help="Manual target X in mm (+right/-left)")

    parser.add_argument("--y", type=float, default=None, help="Manual target Y in mm (+forward)")

    parser.add_argument("--z", type=float, default=None, help="Manual pick Z in mm (tabletop ~15)")

    parser.add_argument("--angle", type=float, default=None, help="Override pliers grasp roll angle (deg)")

    parser.add_argument("--source", default=None, help="Camera index, /dev/videoN, or stream URL")

    parser.add_argument("--detections-url", default=None, help="Poll /detections JSON from stream server")

    parser.add_argument("--backend", choices=("dry_run", "http"), default="dry_run")

    parser.add_argument("--arm-url", default="http://127.0.0.1:8080")

    parser.add_argument("--servo-trim", default=None, help="Per-servo trim offsets e.g. '6=5,3=-8'")

    parser.add_argument("--snap-dir", type=Path, default=None, help="Save stage snapshots when executing")

    parser.add_argument("--gui", action="store_true", help="Open live GUI feed showing Forward Gripper Tips Lane")

    parser.add_argument("--no-lane-center", action="store_true", help="Skip closed-loop forward lane centering")

    parser.add_argument("--handle-only", action="store_true", help="Grip only the handle; skip spine scoring, lane-centering, wrist-roll alignment")

    parser.add_argument("--max-attempts", type=int, default=5, help="Retry pick attempts until gripper holds pliers")

    parser.add_argument("--execute", action="store_true", help="Actually move servos (required for http)")

    args = parser.parse_args()



    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    pick_raw = dict(raw_cfg["pick"])

    vis_raw = dict(raw_cfg["vision"])

    trim = {int(k): int(v) for k, v in pick_raw.pop("servo_trim", {}).items()}

    trim = _parse_trim_arg(args.servo_trim, trim)

    servo_dir = {int(k): int(v) for k, v in pick_raw.pop("servo_direction", {}).items()}

    default_z = float(pick_raw.pop("default_pick_z_mm", 15.0))

    firm_grip_margin_pulses = int(pick_raw.pop("firm_grip_margin_pulses", 26))

    preferred_max_radius_mm = float(pick_raw.pop("preferred_max_radius_mm", 215.0))

    pick_raw["pitch_range"] = tuple(pick_raw["pitch_range"])

    pick_cfg = PickConfig(**pick_raw, servo_trim=trim, servo_direction=servo_dir)

    lane_spec = GripperLaneSpec(**vis_raw.get("gripper_lane", {}))



    z_mm = float(args.z if args.z is not None else default_z)

    is_dry = args.backend == "dry_run" or not args.execute

    client = DryRunArmClient() if args.backend == "dry_run" else HttpArmClient(args.arm_url, timeout=3.5)



    if args.x is not None and args.y is not None:

        planner = ArmPiFPVPickPlanner(pick_cfg)

        cur_pos = client.get_positions() if not is_dry else None

        plan = planner.build_pick_plan(

            float(args.x),

            float(args.y),

            z_mm,

            grasp_angle_deg=float(args.angle or 0.0),

            current_pulses=cur_pos,

        )

        _execute_open_loop(

            plan,

            client,

            dry_run=is_dry,

            servo_direction=servo_dir,

            snap_dir=args.snap_dir,

            arm_url=args.arm_url,

            planner=planner,

        )

        return 0



    if args.detections_url:

        with urllib.request.urlopen(args.detections_url, timeout=3.0) as r:

            tel = json.loads(r.read().decode("utf-8"))

        dets = tel.get("detections", [])

        if not dets:

            raise SystemExit("No Pliers detection currently present on /detections.")

        best = max(dets, key=lambda d: float(d.get("confidence", 0.0)))

        bbox = best.get("bbox") or best.get("xyxy")

        cx, cy = (float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5

        x_mm, y_mm = _pixel_to_robot_mm(

            cx,

            cy,

            640,

            480,

            ROOT / vis_raw["homography_file"],

            tuple(vis_raw["workspace_center_mm"]),

            float(vis_raw["mm_per_pixel_fallback"]),

        )

        planner = ArmPiFPVPickPlanner(pick_cfg)

        cur_pos = client.get_positions() if not is_dry else None

        plan = planner.build_pick_plan(

            x_mm, y_mm, z_mm, grasp_angle_deg=float(args.angle or 0.0), current_pulses=cur_pos

        )

        _execute_open_loop(

            plan,

            client,

            dry_run=is_dry,

            servo_direction=servo_dir,

            snap_dir=args.snap_dir,

            arm_url=args.arm_url,

            planner=planner,

        )

        return 0



    if args.source is None:

        raise SystemExit("Provide either --x & --y coordinates, --source, or --detections-url.")



    session_ref: list[LiveVisionSession] = []

    pixel_to_robot_fn = _build_pixel_to_robot_fn(

        vis_raw,

        frame_shape_fn=lambda: (

            session_ref[0]._last_frame.shape[:2]

            if session_ref and session_ref[0]._last_frame is not None

            else (480, 640)

        ),

    )

    session = LiveVisionSession(

        source=args.source,

        weights_path=ROOT / vis_raw["onnx_weights"],

        conf=float(vis_raw["conf_thresh"]),

        acquire_conf=float(vis_raw["acquire_conf"]),

        min_hits=int(vis_raw["min_hits"]),

        lane_spec=lane_spec,

        id2_dir=int(servo_dir.get(2, 1)),

        initial_id1=pick_cfg.gripper_open_pulse if is_dry else 550,

        initial_id2=500,

        show_gui=args.gui,

        pixel_to_robot_fn=pixel_to_robot_fn,

        preferred_max_radius_mm=preferred_max_radius_mm,

    )

    session_ref.append(session)

    planner = ArmPiFPVPickPlanner(pick_cfg)

    try:

        max_attempts = max(1, int(args.max_attempts))

        for attempt in range(1, max_attempts + 1):

            if session.aborted:

                break

            x_mm, y_mm, roll_deg, _conf = _scan_and_lock_with_sweep(

                session=session,

                client=client,

                pick_cfg=pick_cfg,

                servo_dir=servo_dir,

                vis_raw=vis_raw,

                is_dry=is_dry,

                angle_override=args.angle,

            )

            if session.aborted:

                break

            if args.no_lane_center:

                cur_pos = client.get_positions() if not is_dry else None

                plan = planner.build_pick_plan(

                    x_mm, y_mm, z_mm, grasp_angle_deg=roll_deg, current_pulses=cur_pos

                )

                _execute_open_loop(

                    plan,

                    client,

                    dry_run=is_dry,

                    servo_direction=servo_dir,

                    snap_dir=args.snap_dir,

                    arm_url=args.arm_url,

                    session=session,

                    planner=planner,

                )

                break



            picked_ok, pick_reason = _execute_lane_centered_pick(

                session=session,

                pick_cfg=pick_cfg,

                servo_dir=servo_dir,

                initial_x=x_mm,

                initial_y=y_mm,

                z_mm=z_mm,

                initial_roll_deg=roll_deg,

                client=client,

                dry_run=is_dry,

                snap_dir=args.snap_dir,

                arm_url=args.arm_url,

                firm_grip_margin_pulses=firm_grip_margin_pulses,

                handle_only=args.handle_only,

            )

            if picked_ok:

                print(f"[PICK VERIFIED] Attempt {attempt}/{max_attempts} succeeded ({pick_reason}) -> handing over!")

                _execute_person_handover(

                    session=session,

                    client=client,

                    planner=planner,

                    pick_cfg=pick_cfg,

                    servo_dir=servo_dir,

                    snap_dir=args.snap_dir,

                    arm_url=args.arm_url,

                    dry_run=is_dry,

                )

                break



            print(

                f"[PICK RETRY {attempt}/{max_attempts}] Pliers NOT picked ({pick_reason}); reopening gripper & re-scanning..."

            )

            _save_snapshot(args.arm_url, args.snap_dir, f"retry_{attempt}_miss", session=session)

            if not is_dry and not session.aborted:

                reopen = planner._apply_trim({1: pick_cfg.gripper_open_pulse, **SAFE_CARRY_PULSES, 6: 500})

                _move_smooth_scurve(

                    client,

                    client.get_positions(),

                    reopen,

                    duration_ms=700,

                    session=session,

                    stage="RETRY_RESET",

                    status_line=f"Retry {attempt + 1}/{max_attempts}: re-scanning...",

                    target_id1=reopen[1],

                    target_id2=reopen[2],

                )

            session.reset_smoother()

        else:

            print(f"[PICK FAILED] Reached max_attempts={max_attempts} without confirmed grasp.")

    finally:

        session.close()



    if args.backend != "dry_run" and not args.execute:

        print("[DRY-RUN] Re-run with --execute to send servo commands to the real ArmPi-FPV.")

    return 0





def compute_person_face_id6_pulse(
    current_id6: int,
    box_xywh: tuple[int, int, int, int],
    frame_w: int = 640,
    id6_dir: int = -1,
    fov_deg: float = 60.0,
) -> int:
    """Compute base-yaw (ID 6) pulse to center the detected person box (x, y, w, h) in frame."""
    x, _y, bw, _bh = box_xywh
    cx = float(x) + 0.5 * float(bw)
    fw = max(1.0, float(frame_w))
    angle_offset_deg = ((cx - 0.5 * fw) / fw) * float(fov_deg)
    delta_pulse = int(round(angle_offset_deg * (1000.0 / 240.0) * int(id6_dir)))
    return max(125, min(875, int(current_id6) + delta_pulse))


def scan_for_person(
    session: LiveVisionSession,
    client: Any,
    cur_arm: dict[int, int] | None = None,
    sweep_pulses: tuple[int, ...] = (500, 360, 640, 220, 780),
    step_duration_ms: int = 550,
) -> tuple[bool, tuple[int, int, int, int] | None, dict[int, int]]:
    """Fast base-yaw (ID 6 only) sweep to locate a person while holding the gripper closed.

    Stops immediately on the first confirmed person detection.
    Returns ``(person_found, best_box_xywh, updated_cur_arm)``.
    """
    state = dict(cur_arm) if cur_arm is not None else dict(read_hardware_positions(client) or SAFE_CARRY_PULSES)
    for idx, pulse in enumerate(sweep_pulses):
        if session.aborted:
            return False, None, state
        target_id6 = max(125, min(875, int(pulse)))
        print(f"  -> person_sweep {idx + 1}/{len(sweep_pulses)}: ID6={target_id6}")
        state = _move_smooth_scurve(
            client,
            state,
            {6: target_id6},
            duration_ms=step_duration_ms,
            session=session,
            stage="HANDOVER_SWEEP",
            status_line=f"Searching person {idx + 1}/{len(sweep_pulses)} (ID6={target_id6})",
            detect_person_live=True,
        )
        boxes = getattr(session, "_person_boxes", None) or []
        if getattr(session, "_person_hits", 0) >= 1 and boxes:
            best = max(boxes, key=lambda b: b[2] * b[3])
            return True, best, state
        if session.step_person_frame(
            stage="HANDOVER_SWEEP",
            status_line=f"Checking person at ID6={target_id6}...",
        ):
            boxes = getattr(session, "_person_boxes", None) or []
            best = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
            return True, best, state
        boxes = getattr(session, "_person_boxes", None) or []
        if getattr(session, "_person_hits", 0) >= 1 and boxes:
            best = max(boxes, key=lambda b: b[2] * b[3])
            return True, best, state
    return False, None, state





if __name__ == "__main__":

    raise SystemExit(main())
