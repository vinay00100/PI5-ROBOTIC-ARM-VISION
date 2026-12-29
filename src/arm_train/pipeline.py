"""Integrated Stage 1-5 pick-and-place pipeline with multi-frame stability gating."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from arm_train.arm_control import XArmController
from arm_train.calibration import HomographyTransform
from arm_train.config import SystemConfig
from arm_train.detector import DetectedTool, ToolDetector, normalize_axis_angle
from arm_train.grasp import GraspEstimator, GraspPlan, draw_grasp_overlay


@dataclass(frozen=True)
class PickTarget:
    """Complete vision + coordinate estimate ready for arm execution."""

    detection: DetectedTool
    grasp: GraspPlan
    robot_x_mm: float
    robot_y_mm: float
    robot_grasp_angle_deg: float


def _axial_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def _axial_mean_deg(angles_deg: list[float]) -> float:
    """Circular mean for 180-degree symmetric axis angles."""
    doubled = [math.radians(2.0 * a) for a in angles_deg]
    sin_sum = sum(math.sin(r) for r in doubled)
    cos_sum = sum(math.cos(r) for r in doubled)
    return normalize_axis_angle(math.degrees(0.5 * math.atan2(sin_sum, cos_sum)))


class StabilityBuffer:
    """Require consecutive agreeing frames before commanding a pick."""

    def __init__(
        self,
        required_frames: int = 5,
        max_position_jitter_px: float = 10.0,
        max_angle_jitter_deg: float = 8.0,
    ) -> None:
        self.required_frames = max(1, int(required_frames))
        self.max_position_jitter_px = float(max_position_jitter_px)
        self.max_angle_jitter_deg = float(max_angle_jitter_deg)
        self._buffer: list[PickTarget] = []

    def reset(self) -> None:
        self._buffer.clear()

    def push(self, target: PickTarget | None) -> PickTarget | None:
        """Add a frame observation; return stabilized median target once ready."""
        if target is None or not target.grasp.valid:
            self._buffer.clear()
            return None

        if self._buffer:
            ref = self._buffer[-1]
            dist = math.hypot(
                target.grasp.point_px[0] - ref.grasp.point_px[0],
                target.grasp.point_px[1] - ref.grasp.point_px[1],
            )
            ang_diff = _axial_diff_deg(
                target.grasp.gripper_angle_deg, ref.grasp.gripper_angle_deg
            )
            if (
                dist > self.max_position_jitter_px
                or ang_diff > self.max_angle_jitter_deg
            ):
                self._buffer = [target]
                return None

        self._buffer.append(target)
        if len(self._buffer) < self.required_frames:
            return None

        stable = PickTarget(
            detection=self._buffer[-1].detection,
            grasp=self._buffer[-1].grasp,
            robot_x_mm=float(np.median([t.robot_x_mm for t in self._buffer])),
            robot_y_mm=float(np.median([t.robot_y_mm for t in self._buffer])),
            robot_grasp_angle_deg=_axial_mean_deg(
                [t.robot_grasp_angle_deg for t in self._buffer]
            ),
        )
        self._buffer.clear()
        return stable


class PickAndPlacePipeline:
    """Coordinates detection, grasp estimation, homography mapping, and arm motion."""

    def __init__(
        self,
        config: SystemConfig,
        homography: HomographyTransform,
        arm: XArmController,
        detector: ToolDetector | None = None,
        grasp_estimator: GraspEstimator | None = None,
    ) -> None:
        self.config = config
        self.homography = homography
        self.arm = arm
        self.detector = detector or ToolDetector(config.detector)
        self.grasp_estimator = grasp_estimator or GraspEstimator(
            config.grasp, mm_per_pixel=config.calibration.mm_per_pixel_fallback
        )
        self.stability = StabilityBuffer(
            required_frames=config.pipeline.stability_frames,
            max_position_jitter_px=config.pipeline.max_position_jitter_px,
            max_angle_jitter_deg=config.pipeline.max_angle_jitter_deg,
        )

    def analyze_frame(self, frame: np.ndarray) -> PickTarget | None:
        """Run Stages 1-4 on a single frame without moving the arm."""
        mask = self.detector.segment(frame)
        detections = self.detector.detect_from_mask(mask)
        if not detections:
            return None

        det = detections[0]
        local_scale = self.homography.estimate_mm_per_pixel(det.center_px)
        grasp = self.grasp_estimator.estimate(det, mask=mask, mm_per_pixel=local_scale)
        if not grasp.valid:
            return PickTarget(
                detection=det,
                grasp=grasp,
                robot_x_mm=0.0,
                robot_y_mm=0.0,
                robot_grasp_angle_deg=0.0,
            )

        rx, ry = self.homography.pixel_to_robot(*grasp.point_px)
        robot_angle = self.homography.transform_angle_deg(
            grasp.point_px, grasp.gripper_angle_deg
        )
        return PickTarget(
            detection=det,
            grasp=grasp,
            robot_x_mm=rx,
            robot_y_mm=ry,
            robot_grasp_angle_deg=robot_angle,
        )

    def step(self, frame: np.ndarray, execute: bool = True) -> PickTarget | None:
        """Analyze one frame, wait for stability consensus, and optionally pick."""
        target = self.analyze_frame(frame)
        stable = self.stability.push(target)
        if stable is None:
            return None
        if execute:
            self.arm.pick_and_place(
                pick_x_mm=stable.robot_x_mm,
                pick_y_mm=stable.robot_y_mm,
                grasp_angle_deg=stable.robot_grasp_angle_deg,
            )
        return stable

    def annotate(self, frame: np.ndarray, target: PickTarget | None) -> np.ndarray:
        """Draw detection, grasp footprint, and mapped robot coordinates."""
        if target is None:
            vis = frame.copy()
            cv2.putText(
                vis,
                "No tool detected",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )
            return vis

        vis = draw_grasp_overlay(frame, target.detection, target.grasp)
        if target.grasp.valid:
            coord_text = (
                f"ROBOT X={target.robot_x_mm:+.1f}mm Y={target.robot_y_mm:+.1f}mm "
                f"angle={target.robot_grasp_angle_deg:+.1f}deg"
            )
            cv2.putText(
                vis, coord_text, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3
            )
            cv2.putText(
                vis,
                coord_text,
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                1,
            )
        return vis
