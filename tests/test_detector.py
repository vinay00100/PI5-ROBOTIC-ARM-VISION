"""Tests for Stage 1 & 2: OpenCV tool detection, hull, minAreaRect, and orientation."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from arm_train.config import DetectorConfig
from arm_train.detector import ToolDetector, draw_detection_overlay


def _make_pliers_image(
    width: int = 640,
    height: int = 480,
    center: tuple[int, int] = (320, 240),
    angle_deg: float = 30.0,
    bg_color: tuple[int, int, int] = (230, 230, 230),
    handle_color: tuple[int, int, int] = (35, 35, 190),
    jaw_color: tuple[int, int, int] = (120, 120, 125),
) -> np.ndarray:
    """Render a synthetic pliers-like silhouette on a plain table background."""
    canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)
    mask_layer = np.zeros((height, width, 3), dtype=np.uint8)

    # Build pliers in local coordinates centered at origin along +x (jaw) and -x (handles)
    # Two handles on left, hinge in middle, narrower jaws on right
    cx, cy = width // 2, height // 2
    cv2.line(mask_layer, (cx - 95, cy - 20), (cx - 10, cy - 6), handle_color, 14)
    cv2.line(mask_layer, (cx - 95, cy + 20), (cx - 10, cy + 6), handle_color, 14)
    cv2.circle(mask_layer, (cx, cy), 16, jaw_color, -1)
    cv2.line(mask_layer, (cx + 5, cy - 4), (cx + 70, cy - 2), jaw_color, 10)
    cv2.line(mask_layer, (cx + 5, cy + 4), (cx + 70, cy + 2), jaw_color, 10)

    # Rotate and translate to target center/angle
    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    mat[0, 2] += center[0] - cx
    mat[1, 2] += center[1] - cy
    rotated = cv2.warpAffine(mask_layer, mat, (width, height), flags=cv2.INTER_NEAREST)

    fg_mask = np.any(rotated > 0, axis=2)
    canvas[fg_mask] = rotated[fg_mask]
    return canvas


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest angular difference modulo 180 degrees."""
    diff = (a - b + 90.0) % 180.0 - 90.0
    return abs(diff)


def test_detect_single_pliers_center_and_orientation() -> None:
    detector = ToolDetector(DetectorConfig(threshold_mode="auto", min_area_px=600))
    image = _make_pliers_image(center=(340, 220), angle_deg=35.0)

    detections = detector.detect(image)

    assert len(detections) == 1
    det = detections[0]
    assert det.center_px[0] == pytest.approx(335.0, abs=20.0)
    assert det.center_px[1] == pytest.approx(218.0, abs=20.0)
    assert _angle_diff_deg(det.orientation_deg, 35.0) < 5.0
    assert det.length_px > det.width_px
    assert det.hull.shape[1:] == (1, 2)
    assert det.box_points.shape == (4, 2)
    assert 0.4 < det.solidity <= 1.0


@pytest.mark.parametrize("target_angle", [-70.0, -15.0, 0.0, 45.0, 82.0])
def test_detect_orientation_across_angles(target_angle: float) -> None:
    detector = ToolDetector(DetectorConfig(threshold_mode="auto", min_area_px=600))
    image = _make_pliers_image(center=(320, 240), angle_deg=target_angle)

    detections = detector.detect(image)

    assert len(detections) == 1
    assert _angle_diff_deg(detections[0].orientation_deg, target_angle) < 6.0


def test_detect_returns_empty_on_blank_table() -> None:
    detector = ToolDetector(DetectorConfig())
    blank = np.full((480, 640, 3), 225, dtype=np.uint8)

    detections = detector.detect(blank)

    assert detections == []


def test_detect_ignores_small_specks_and_picks_primary_tool() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=800))
    image = _make_pliers_image(center=(300, 240), angle_deg=-25.0)
    # Add small noise specks that should be filtered out
    cv2.circle(image, (80, 80), 5, (20, 20, 20), -1)
    cv2.circle(image, (560, 400), 6, (20, 20, 20), -1)

    primary = detector.detect_primary(image)

    assert primary is not None
    assert _angle_diff_deg(primary.orientation_deg, -25.0) < 6.0


def test_otsu_mode_handles_uneven_grayscale_input() -> None:
    detector = ToolDetector(DetectorConfig(threshold_mode="otsu", min_area_px=600))
    image = _make_pliers_image(
        center=(320, 240),
        angle_deg=12.0,
        handle_color=(40, 40, 40),
        jaw_color=(60, 60, 60),
    )

    detections = detector.detect(image)

    assert len(detections) == 1
    assert _angle_diff_deg(detections[0].orientation_deg, 12.0) < 6.0


def test_overlay_renders_without_mutating_input() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=600))
    image = _make_pliers_image()
    copy = image.copy()
    detections = detector.detect(image)

    vis = draw_detection_overlay(image, detections)

    assert vis.shape == image.shape
    assert np.array_equal(image, copy)
    assert not np.array_equal(vis, image)


def test_detect_with_background_reference_on_cluttered_scene() -> None:
    # Cluttered uneven background (bright left, dark right, stripes)
    bg = np.zeros((480, 640, 3), dtype=np.uint8)
    bg[:, :320] = (220, 220, 220)
    bg[:, 320:] = (45, 55, 65)
    cv2.rectangle(bg, (100, 40), (260, 420), (80, 90, 100), -1)

    fg_scene = bg.copy()
    # Place pliers spanning across the cluttered boundary
    cv2.line(fg_scene, (240, 220), (315, 232), (30, 30, 190), 14)
    cv2.line(fg_scene, (240, 255), (315, 242), (30, 30, 190), 14)
    cv2.circle(fg_scene, (325, 237), 15, (140, 140, 145), -1)
    cv2.line(fg_scene, (335, 234), (400, 236), (140, 140, 145), 10)
    cv2.line(fg_scene, (335, 240), (400, 239), (140, 140, 145), 10)

    detector = ToolDetector(DetectorConfig(min_area_px=600, border_margin_px=0))
    detections = detector.detect(fg_scene, background=bg)

    assert len(detections) == 1
    assert detections[0].center_px[0] == pytest.approx(310.0, abs=30.0)
    assert detections[0].center_px[1] == pytest.approx(237.0, abs=20.0)


def test_detect_allows_tool_touching_edge_when_border_margin_zero() -> None:
    detector = ToolDetector(DetectorConfig(min_area_px=600, border_margin_px=0))
    image = _make_pliers_image(center=(320, 430), angle_deg=90.0)

    detections = detector.detect(image)

    assert len(detections) == 1


def test_shape_template_filters_out_non_plier_objects() -> None:
    ref_img = _make_pliers_image(center=(320, 240), angle_deg=0.0)
    base_detector = ToolDetector(DetectorConfig(min_area_px=600))
    ref_pliers = base_detector.detect_primary(ref_img)
    assert ref_pliers is not None

    # Scene contains rotated pliers PLUS an unwanted elongated rectangle block
    scene = _make_pliers_image(center=(200, 220), angle_deg=42.0)
    cv2.rectangle(scene, (420, 180), (485, 215), (40, 40, 40), -1)

    filtered_detector = ToolDetector(
        DetectorConfig(min_area_px=600, max_shape_distance=0.35),
        template_contour=ref_pliers.contour,
    )
    detections = filtered_detector.detect(scene)

    assert len(detections) == 1
    assert detections[0].center_px[0] == pytest.approx(200.0, abs=30.0)
    assert _angle_diff_deg(detections[0].orientation_deg, 42.0) < 6.0


def test_auto_mode_detects_dark_pliers_even_with_dark_image_borders() -> None:
    # Mimics real desk: light table center, dark arm base/clutter on outer borders
    img = _make_pliers_image(
        center=(320, 220),
        angle_deg=85.0,
        bg_color=(185, 185, 185),
        handle_color=(25, 25, 25),
        jaw_color=(80, 80, 85),
    )
    img[-70:, :] = (25, 25, 25)
    img[:, :45] = (30, 30, 30)
    img[:, -55:] = (30, 30, 30)

    detector = ToolDetector(
        DetectorConfig(
            threshold_mode="auto",
            min_area_px=1200,
            max_area_ratio=0.22,
            min_aspect_ratio=1.6,
            roi=(80, 40, 480, 340),
        )
    )
    detections = detector.detect(img)

    assert len(detections) == 1
    assert detections[0].center_px[0] == pytest.approx(320.0, abs=30.0)
    assert detections[0].center_px[1] == pytest.approx(220.0, abs=30.0)
    assert _angle_diff_deg(detections[0].orientation_deg, 85.0) < 6.0


def test_roi_crops_before_thresholding_so_outside_clutter_cannot_skew_otsu() -> None:
    # Subtle dark-gray pliers inside ROI, plus super-saturated red/cyan clutter outside ROI
    img = _make_pliers_image(
        center=(320, 240),
        angle_deg=15.0,
        bg_color=(180, 180, 180),
        handle_color=(150, 150, 150),
        jaw_color=(152, 152, 152),
    )
    cv2.rectangle(img, (0, 0), (140, 480), (0, 0, 255), -1)
    cv2.rectangle(img, (500, 0), (640, 480), (255, 255, 0), -1)

    detector = ToolDetector(
        DetectorConfig(
            threshold_mode="auto",
            min_area_px=1200,
            max_area_ratio=0.05,
            min_aspect_ratio=1.25,
            roi=(180, 100, 280, 280),
        )
    )
    detections = detector.detect(img)

    assert len(detections) == 1
    assert _angle_diff_deg(detections[0].orientation_deg, 15.0) < 6.0
