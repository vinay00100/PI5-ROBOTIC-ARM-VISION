"""Tests for Stage 3: Geometric grasp estimation on detected tool shapes."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from arm_train.config import DetectorConfig, GraspConfig
from arm_train.detector import ToolDetector
from arm_train.grasp import GraspEstimator, draw_grasp_overlay


def _render_open_pliers(angle_deg: float = 20.0) -> np.ndarray:
    """Create an image of pliers with wide-open handles and a solid hinge/neck."""
    h, w = 480, 640
    img = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    cx, cy = 320, 240

    # Wide-open handles on the left (separated by air gap!)
    cv2.line(layer, (cx - 110, cy - 50), (cx - 10, cy - 8), (30, 30, 180), 14)
    cv2.line(layer, (cx - 110, cy + 50), (cx - 10, cy + 8), (30, 30, 180), 14)
    # Solid hinge / neck near center
    cv2.circle(layer, (cx, cy), 17, (90, 90, 95), -1)
    # Closed/narrow jaws on the right
    cv2.line(layer, (cx + 10, cy - 4), (cx + 75, cy - 2), (90, 90, 95), 11)
    cv2.line(layer, (cx + 10, cy + 4), (cx + 75, cy + 2), (90, 90, 95), 11)

    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    rotated = cv2.warpAffine(layer, mat, (w, h), flags=cv2.INTER_NEAREST)
    fg = np.any(rotated > 0, axis=2)
    img[fg] = rotated[fg]
    return img


def _render_screwdriver(angle_deg: float = -40.0) -> np.ndarray:
    """Create a screwdriver: wide handle on one side, thin shaft on the other."""
    h, w = 480, 640
    img = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    cx, cy = 320, 240

    # Handle (thick)
    cv2.line(layer, (cx - 95, cy), (cx - 15, cy), (20, 120, 220), 32)
    # Shaft (thin)
    cv2.line(layer, (cx - 15, cy), (cx + 95, cy), (90, 90, 95), 8)

    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    rotated = cv2.warpAffine(layer, mat, (w, h), flags=cv2.INTER_NEAREST)
    fg = np.any(rotated > 0, axis=2)
    img[fg] = rotated[fg]
    return img


def _angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def test_grasp_avoids_air_gap_on_open_pliers() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=600))
    image = _render_open_pliers(angle_deg=20.0)
    mask = detector.segment(image)
    det = detector.detect_from_mask(mask)[0]

    estimator = GraspEstimator(
        GraspConfig(max_jaw_width_mm=40.0, min_jaw_width_mm=3.0),
        mm_per_pixel=0.5,
    )
    grasp = estimator.estimate(det, mask=mask)

    assert grasp.valid is True
    assert grasp.segment_count == 1
    # Grasp point must lie ON the foreground tool mask (not in the empty gap between handles)
    gx, gy = int(round(grasp.point_px[0])), int(round(grasp.point_px[1]))
    assert mask[gy, gx] > 0
    # Gripper jaw closing angle should be perpendicular to tool axis (~20 + 90 -> -70 deg)
    assert _angle_diff_deg(grasp.gripper_angle_deg, det.orientation_deg + 90.0) < 2.0
    assert 3.0 <= grasp.width_mm <= 40.0


def test_grasp_estimates_screwdriver_inside_bounds() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=500))
    image = _render_screwdriver(angle_deg=-40.0)
    mask = detector.segment(image)
    det = detector.detect_from_mask(mask)[0]

    estimator = GraspEstimator(
        GraspConfig(max_jaw_width_mm=35.0, min_jaw_width_mm=2.0),
        mm_per_pixel=0.5,
    )
    grasp = estimator.estimate(det, mask=mask)

    assert grasp.valid is True
    gx, gy = int(round(grasp.point_px[0])), int(round(grasp.point_px[1]))
    assert mask[gy, gx] > 0
    assert _angle_diff_deg(grasp.gripper_angle_deg, det.orientation_deg + 90.0) < 2.0


def test_grasp_marks_invalid_when_tool_exceeds_max_jaw_width() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=500))
    image = _render_screwdriver(angle_deg=0.0)
    mask = detector.segment(image)
    det = detector.detect_from_mask(mask)[0]

    # Set an impossibly small jaw limit so every section is too wide
    estimator = GraspEstimator(
        GraspConfig(max_jaw_width_mm=1.0, min_jaw_width_mm=0.2),
        mm_per_pixel=0.5,
    )
    grasp = estimator.estimate(det, mask=mask)

    assert grasp.valid is False
    assert "jaw" in grasp.reason.lower()


def test_grasp_overlay_renders_cleanly() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=500))
    image = _render_open_pliers(angle_deg=15.0)
    mask = detector.segment(image)
    det = detector.detect_from_mask(mask)[0]
    grasp = GraspEstimator(mm_per_pixel=0.5).estimate(det, mask=mask)

    vis = draw_grasp_overlay(image, det, grasp)

    assert vis.shape == image.shape
    assert not np.array_equal(vis, image)
