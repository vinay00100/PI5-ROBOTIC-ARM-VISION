"""Tests for Stage 4: Camera intrinsics and planar homography calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from arm_train.calibration import (
    HomographyTransform,
    calibrate_camera_from_frames,
    fit_homography,
)


def test_fit_homography_recovers_perspective_mapping(tmp_path: Path) -> None:
    # Known ground-truth planar projection from robot (mm) to camera (px)
    robot_pts = np.array(
        [
            [-100.0, 120.0],
            [100.0, 120.0],
            [120.0, 260.0],
            [-120.0, 260.0],
            [0.0, 190.0],
            [50.0, 160.0],
        ],
        dtype=np.float64,
    )
    true_h_r2p = np.array(
        [
            [2.1, 0.15, 320.0],
            [-0.08, -1.85, 560.0],
            [0.0001, -0.0004, 1.0],
        ],
        dtype=np.float64,
    )
    image_pts = cv2.perspectiveTransform(robot_pts.reshape(-1, 1, 2), true_h_r2p).reshape(-1, 2)

    transform = fit_homography(image_pts, robot_pts)

    assert transform.mean_error_mm < 1e-4
    assert transform.max_error_mm < 1e-4

    # Check novel test point
    test_robot = np.array([[[35.0, 210.0]]], dtype=np.float64)
    test_px = cv2.perspectiveTransform(test_robot, true_h_r2p)[0, 0]
    recovered_x, recovered_y = transform.pixel_to_robot(float(test_px[0]), float(test_px[1]))
    assert recovered_x == pytest.approx(35.0, abs=1e-3)
    assert recovered_y == pytest.approx(210.0, abs=1e-3)

    # Roundtrip save & load
    out_file = tmp_path / "homography.json"
    transform.save(out_file)
    loaded = HomographyTransform.load(out_file)
    rx2, ry2 = loaded.pixel_to_robot(float(test_px[0]), float(test_px[1]))
    assert rx2 == pytest.approx(35.0, abs=1e-3)
    assert ry2 == pytest.approx(210.0, abs=1e-3)


def test_fit_homography_requires_at_least_four_points() -> None:
    img_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    rob_pts = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]
    with pytest.raises(ValueError, match="at least 4"):
        fit_homography(img_pts, rob_pts)


def test_transform_angle_and_scale_reflect_axis_flip() -> None:
    # Simple orthogonal scaling: +x_px -> +2 mm, +y_px -> -2 mm (image y points down, robot y forward)
    robot_pts = np.array([[0.0, 200.0], [200.0, 200.0], [200.0, 100.0], [0.0, 100.0]])
    image_pts = np.array([[100.0, 100.0], [200.0, 100.0], [200.0, 150.0], [100.0, 150.0]])
    transform = fit_homography(image_pts, robot_pts)

    scale = transform.estimate_mm_per_pixel((150.0, 125.0))
    assert scale == pytest.approx(2.0, abs=1e-3)

    # +45 deg in image (down-right) -> -45 deg in robot (forward-right has y inverted)
    robot_angle = transform.transform_angle_deg((150.0, 125.0), 45.0)
    assert robot_angle == pytest.approx(-45.0, abs=1e-3)


def test_calibrate_camera_from_synthetic_chessboard_frames(tmp_path: Path) -> None:
    # Render 5 warped views of a 7x5 internal-corner chessboard
    pattern = (7, 5)
    square_px = 40
    board_w = (pattern[0] + 3) * square_px
    board_h = (pattern[1] + 3) * square_px
    board = np.full((board_h, board_w), 240, dtype=np.uint8)
    for r in range(1, pattern[1] + 2):
        for c in range(1, pattern[0] + 2):
            if (r + c) % 2 == 0:
                y0, y1 = r * square_px, (r + 1) * square_px
                x0, x1 = c * square_px, (c + 1) * square_px
                board[y0:y1, x0:x1] = 20

    frames = []
    src_pts = np.float32([[0, 0], [board_w, 0], [board_w, board_h], [0, board_h]])
    dst_sets = [
        np.float32([[80, 60], [560, 50], [570, 420], [70, 430]]),
        np.float32([[110, 80], [530, 40], [540, 390], [90, 410]]),
        np.float32([[70, 40], [520, 70], [550, 440], [90, 400]]),
        np.float32([[100, 90], [560, 90], [520, 410], [130, 410]]),
        np.float32([[90, 50], [540, 80], [510, 430], [110, 390]]),
    ]
    for dst in dst_sets:
        m = cv2.getPerspectiveTransform(src_pts, dst)
        warped = cv2.warpPerspective(board, m, (640, 480), borderValue=200)
        frames.append(cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR))

    out_npz = tmp_path / "intrinsics.npz"
    result = calibrate_camera_from_frames(
        frames, pattern_size=pattern, square_size_mm=25.0, save_path=out_npz
    )

    assert result.used_frames == 5
    assert result.reprojection_error_px < 1.0
    assert result.camera_matrix.shape == (3, 3)
    assert out_npz.is_file()
