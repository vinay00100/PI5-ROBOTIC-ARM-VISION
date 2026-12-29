"""Camera acquisition and optional lens undistortion."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from arm_train.config import CameraConfig


class CameraStream:
    """OpenCV VideoCapture wrapper configured for deterministic frame grabbing."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs: Optional[np.ndarray] = None
        self._load_intrinsics_if_present()

    def _load_intrinsics_if_present(self) -> None:
        cal_path = Path(self.config.calibration_file)
        if not cal_path.is_file():
            return
        data = np.load(cal_path)
        self._camera_matrix = data["camera_matrix"]
        self._dist_coeffs = data["dist_coeffs"]

    def open(self) -> None:
        """Open the configured V4L2/OpenCV camera device and warm up frames."""
        if self._cap is not None and self._cap.isOpened():
            return
        source: str | int = self.config.device
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera device: {source}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(max(0, self.config.warmup_frames)):
            cap.read()
        self._cap = cap

    def read(self, undistort: bool = True) -> np.ndarray:
        """Capture and return a single BGR frame."""
        if self._cap is None or not self._cap.isOpened():
            self.open()
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to capture frame from camera")
        if undistort and self._camera_matrix is not None and self._dist_coeffs is not None:
            frame = cv2.undistort(frame, self._camera_matrix, self._dist_coeffs)
        return frame

    def close(self) -> None:
        """Release the underlying VideoCapture device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraStream":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
