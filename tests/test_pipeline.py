"""End-to-end tests for the integrated detection -> grasp -> homography -> arm pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from arm_train.arm_control import DryRunArmDriver, XArmController
from arm_train.calibration import fit_homography
from arm_train.config import ArmConfig, DetectorConfig, PipelineConfig, SystemConfig
from arm_train.pipeline import PickAndPlacePipeline


def _make_scene(
    center: tuple[int, int] = (320, 240),
    angle_deg: float = 25.0,
) -> np.ndarray:
    img = np.full((480, 640, 3), (235, 235, 235), dtype=np.uint8)
    layer = np.zeros((480, 640, 3), dtype=np.uint8)
    cx, cy = 320, 240
    cv2.line(layer, (cx - 90, cy - 18), (cx - 10, cy - 6), (30, 30, 180), 14)
    cv2.line(layer, (cx - 90, cy + 18), (cx - 10, cy + 6), (30, 30, 180), 14)
    cv2.circle(layer, (cx, cy), 15, (90, 90, 95), -1)
    cv2.line(layer, (cx + 5, cy - 4), (cx + 70, cy - 2), (90, 90, 95), 10)
    cv2.line(layer, (cx + 5, cy + 4), (cx + 70, cy + 2), (90, 90, 95), 10)

    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    mat[0, 2] += center[0] - cx
    mat[1, 2] += center[1] - cy
    rot = cv2.warpAffine(layer, mat, (640, 480), flags=cv2.INTER_NEAREST)
    fg = np.any(rot > 0, axis=2)
    img[fg] = rot[fg]
    return img


def test_pipeline_requires_multi_frame_stability_before_picking() -> None:
    # Map image center (320, 240) -> robot (0, 160) mm at 0.5 mm/px
    img_pts = [(220.0, 140.0), (420.0, 140.0), (420.0, 340.0), (220.0, 340.0)]
    rob_pts = [(-50.0, 210.0), (50.0, 210.0), (50.0, 110.0), (-50.0, 110.0)]
    homography = fit_homography(img_pts, rob_pts)

    cfg = SystemConfig(
        detector=DetectorConfig(min_area_px=600),
        arm=ArmConfig(backend="dry_run", settle_delay_s=0.0, move_duration_ms=200),
        pipeline=PipelineConfig(
            stability_frames=3, max_position_jitter_px=8.0, max_angle_jitter_deg=6.0
        ),
    )
    driver = DryRunArmDriver()
    arm = XArmController(cfg.arm, driver=driver)
    pipeline = PickAndPlacePipeline(config=cfg, homography=homography, arm=arm)

    frame = _make_scene(center=(320, 240), angle_deg=25.0)
    # First 2 frames should accumulate without triggering motion
    assert pipeline.step(frame) is None
    assert pipeline.step(frame) is None
    assert driver.history == []

    # 3rd consistent frame stabilizes and executes pick-and-place
    executed = pipeline.step(frame)
    assert executed is not None
    assert executed.robot_x_mm == pytest.approx(0.0, abs=15.0)
    assert executed.robot_y_mm == pytest.approx(160.0, abs=15.0)
    assert len(driver.history) >= 8


def test_pipeline_resets_stability_when_tool_moves_between_frames() -> None:
    img_pts = [(220.0, 140.0), (420.0, 140.0), (420.0, 340.0), (220.0, 340.0)]
    rob_pts = [(-50.0, 210.0), (50.0, 210.0), (50.0, 110.0), (-50.0, 110.0)]
    homography = fit_homography(img_pts, rob_pts)

    cfg = SystemConfig(
        detector=DetectorConfig(min_area_px=600),
        arm=ArmConfig(backend="dry_run", settle_delay_s=0.0),
        pipeline=PipelineConfig(
            stability_frames=3, max_position_jitter_px=5.0, max_angle_jitter_deg=5.0
        ),
    )
    driver = DryRunArmDriver()
    pipeline = PickAndPlacePipeline(
        config=cfg, homography=homography, arm=XArmController(cfg.arm, driver=driver)
    )

    assert pipeline.step(_make_scene(center=(300, 240), angle_deg=10.0)) is None
    assert pipeline.step(_make_scene(center=(300, 240), angle_deg=10.0)) is None
    # Tool shifts significantly -> buffer resets instead of firing on 3rd call
    assert pipeline.step(_make_scene(center=(360, 240), angle_deg=10.0)) is None
    assert driver.history == []
