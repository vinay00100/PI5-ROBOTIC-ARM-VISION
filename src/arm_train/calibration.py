"""Stage 4: Camera intrinsic calibration and planar pixel-to-robot homography."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from arm_train.detector import normalize_axis_angle


@dataclass(frozen=True)
class CameraCalibrationResult:
    """Intrinsic calibration matrices and reprojection error."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    reprojection_error_px: float
    used_frames: int


class HomographyTransform:
    """Bidirectional planar mapping between camera pixels and robot XY (mm)."""

    def __init__(
        self,
        matrix: np.ndarray,
        image_points_px: np.ndarray | None = None,
        robot_points_mm: np.ndarray | None = None,
        mean_error_mm: float = 0.0,
        max_error_mm: float = 0.0,
    ) -> None:
        self.matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        self.inv_matrix = np.linalg.inv(self.matrix)
        self.image_points_px = (
            np.asarray(image_points_px, dtype=np.float64)
            if image_points_px is not None
            else None
        )
        self.robot_points_mm = (
            np.asarray(robot_points_mm, dtype=np.float64)
            if robot_points_mm is not None
            else None
        )
        self.mean_error_mm = float(mean_error_mm)
        self.max_error_mm = float(max_error_mm)

    def pixel_to_robot(self, px_x: float, px_y: float) -> tuple[float, float]:
        """Map a single camera pixel coordinate (u, v) to robot table (x_mm, y_mm)."""
        pt = np.array([[[float(px_x), float(px_y)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def robot_to_pixel(self, robot_x_mm: float, robot_y_mm: float) -> tuple[float, float]:
        """Map a robot table coordinate (x_mm, y_mm) back to pixel (u, v)."""
        pt = np.array([[[float(robot_x_mm), float(robot_y_mm)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.inv_matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def estimate_mm_per_pixel(self, point_px: tuple[float, float]) -> float:
        """Estimate isotropic local scale (mm/px) around a pixel coordinate."""
        x, y = float(point_px[0]), float(point_px[1])
        p0 = np.array(self.pixel_to_robot(x, y), dtype=np.float64)
        px_step = np.array(self.pixel_to_robot(x + 1.0, y), dtype=np.float64)
        py_step = np.array(self.pixel_to_robot(x, y + 1.0), dtype=np.float64)
        scale_x = float(np.linalg.norm(px_step - p0))
        scale_y = float(np.linalg.norm(py_step - p0))
        return 0.5 * (scale_x + scale_y)

    def transform_angle_deg(self, point_px: tuple[float, float], angle_deg: float) -> float:
        """Transform an undirected image-plane axis angle into the robot XY plane."""
        x, y = float(point_px[0]), float(point_px[1])
        rad = math.radians(angle_deg)
        step = 10.0
        p0 = np.array(self.pixel_to_robot(x, y), dtype=np.float64)
        p1 = np.array(
            self.pixel_to_robot(x + step * math.cos(rad), y + step * math.sin(rad)),
            dtype=np.float64,
        )
        delta = p1 - p0
        return normalize_axis_angle(math.degrees(math.atan2(delta[1], delta[0])))

    def save(self, path: str | Path) -> None:
        """Persist homography matrix and calibration point metadata as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "matrix": self.matrix.tolist(),
            "mean_error_mm": self.mean_error_mm,
            "max_error_mm": self.max_error_mm,
            "image_points_px": (
                self.image_points_px.tolist() if self.image_points_px is not None else None
            ),
            "robot_points_mm": (
                self.robot_points_mm.tolist() if self.robot_points_mm is not None else None
            ),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HomographyTransform":
        """Load a saved HomographyTransform from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            matrix=np.array(data["matrix"], dtype=np.float64),
            image_points_px=data.get("image_points_px"),
            robot_points_mm=data.get("robot_points_mm"),
            mean_error_mm=float(data.get("mean_error_mm", 0.0)),
            max_error_mm=float(data.get("max_error_mm", 0.0)),
        )


def fit_homography(
    image_points_px: Sequence[tuple[float, float]] | np.ndarray,
    robot_points_mm: Sequence[tuple[float, float]] | np.ndarray,
    use_ransac: bool = False,
) -> HomographyTransform:
    """Compute planar homography from >=4 matching pixel and robot XY coordinates."""
    img_arr = np.asarray(image_points_px, dtype=np.float64).reshape(-1, 2)
    rob_arr = np.asarray(robot_points_mm, dtype=np.float64).reshape(-1, 2)
    if len(img_arr) < 4 or len(rob_arr) < 4:
        raise ValueError("Homography calibration requires at least 4 point pairs")
    if len(img_arr) != len(rob_arr):
        raise ValueError("Image and robot point counts must match")

    method = cv2.RANSAC if (use_ransac and len(img_arr) > 4) else 0
    matrix, _ = cv2.findHomography(img_arr, rob_arr, method=method)
    if matrix is None:
        raise RuntimeError("cv2.findHomography failed to solve a valid matrix")

    projected = cv2.perspectiveTransform(img_arr.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected - rob_arr, axis=1)
    return HomographyTransform(
        matrix=matrix,
        image_points_px=img_arr,
        robot_points_mm=rob_arr,
        mean_error_mm=float(errors.mean()),
        max_error_mm=float(errors.max()),
    )


def calibrate_camera_from_frames(
    frames: Sequence[np.ndarray],
    pattern_size: tuple[int, int] = (7, 5),
    square_size_mm: float = 25.0,
    save_path: str | Path | None = None,
) -> CameraCalibrationResult:
    """Calibrate camera intrinsics and distortion from chessboard views."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    image_shape: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        image_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not found:
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)

    if len(obj_points) < 3 or image_shape is None:
        raise RuntimeError(
            f"Need at least 3 valid chessboard detections, got {len(obj_points)}"
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, image_shape, None, None
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            reprojection_error_px=np.array([rms], dtype=np.float64),
        )

    return CameraCalibrationResult(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error_px=float(rms),
        used_frames=len(obj_points),
    )
