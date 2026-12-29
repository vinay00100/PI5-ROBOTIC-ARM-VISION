"""Stage 1 & 2: Model-free OpenCV tool segmentation, contour & shape analysis."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from arm_train.config import DetectorConfig


@dataclass(frozen=True)
class DetectedTool:
    """Geometry and shape descriptors for a single segmented tool."""

    contour: np.ndarray
    hull: np.ndarray
    box_points: np.ndarray
    center_px: tuple[float, float]
    rect_center_px: tuple[float, float]
    orientation_deg: float  # Major axis angle in [-90, 90) degrees
    length_px: float
    width_px: float
    area_px: float
    hull_area_px: float
    solidity: float
    aspect_ratio: float
    shape_distance: float | None = None


def save_template_contour(contour: np.ndarray, path: str | Path) -> None:
    """Save a reference tool contour (for Hu-moment shape matching) as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = contour.reshape(-1, 2).astype(int).tolist()
    out.write_text(json.dumps({"points": pts}), encoding="utf-8")


def load_template_contour(path: str | Path) -> np.ndarray:
    """Load a saved reference tool contour from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pts = np.asarray(data["points"], dtype=np.int32).reshape(-1, 1, 2)
    return pts


def normalize_axis_angle(angle_deg: float) -> float:
    """Wrap an undirected axis angle into [-90, 90) degrees."""
    wrapped = (angle_deg + 90.0) % 180.0 - 90.0
    if math.isclose(wrapped, 90.0, abs_tol=1e-9):
        return -90.0
    return float(wrapped)


def _odd_kernel(value: int, minimum: int = 3) -> int:
    k = max(minimum, int(value))
    return k if k % 2 == 1 else k + 1


def _border_lab_median(lab: np.ndarray, strip_px: int = 12) -> np.ndarray:
    h, w = lab.shape[:2]
    s = max(2, min(strip_px, h // 6, w // 6))
    border_pixels = np.concatenate(
        [
            lab[:s, :, :].reshape(-1, 3),
            lab[-s:, :, :].reshape(-1, 3),
            lab[:, :s, :].reshape(-1, 3),
            lab[:, -s:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border_pixels, axis=0).astype(np.float32)


def _compute_major_axis_angle(contour: np.ndarray, box_points: np.ndarray) -> float:
    """Estimate major-axis orientation in [-90, 90) degrees using contour moments."""
    moments = cv2.moments(contour)
    mu20 = moments["mu20"]
    mu02 = moments["mu02"]
    mu11 = moments["mu11"]
    denom = mu20 - mu02
    if abs(mu11) > 1e-6 or abs(denom) > 1e-6:
        angle_rad = 0.5 * math.atan2(2.0 * mu11, denom)
        return normalize_axis_angle(math.degrees(angle_rad))

    # Degenerate fallback: use the longer edge of the min-area bounding box
    edge0 = box_points[1] - box_points[0]
    edge1 = box_points[2] - box_points[1]
    long_edge = edge0 if np.linalg.norm(edge0) >= np.linalg.norm(edge1) else edge1
    return normalize_axis_angle(math.degrees(math.atan2(long_edge[1], long_edge[0])))


class ToolDetector:
    """Traditional OpenCV detector for hand tools on a plain tabletop."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        template_contour: np.ndarray | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        if template_contour is not None:
            self.template_contour: np.ndarray | None = template_contour
        elif self.config.template_file and Path(self.config.template_file).is_file():
            self.template_contour = load_template_contour(self.config.template_file)
        else:
            self.template_contour = None

    def segment(
        self, frame: np.ndarray, background: np.ndarray | None = None
    ) -> np.ndarray:
        """Return a binary foreground mask (uint8, values 0 or 255)."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty")

        if self.config.roi is not None:
            rx, ry, rw, rh = self.config.roi
            h, w = frame.shape[:2]
            x0, y0 = max(0, int(rx)), max(0, int(ry))
            x1, y1 = min(w, x0 + max(0, int(rw))), min(h, y0 + max(0, int(rh)))
            if x1 <= x0 or y1 <= y0:
                return np.zeros((h, w), dtype=np.uint8)
            sub_frame = frame[y0:y1, x0:x1]
            sub_bg = (
                background[y0:y1, x0:x1]
                if background is not None and background.shape[:2] == frame.shape[:2]
                else None
            )
            sub_mask = self._segment_region(sub_frame, background=sub_bg)
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y0:y1, x0:x1] = sub_mask
            return full_mask

        return self._segment_region(frame, background=background)

    def _segment_region(
        self, frame: np.ndarray, background: np.ndarray | None = None
    ) -> np.ndarray:

        blur_k = _odd_kernel(self.config.blur_kernel, minimum=3)
        mode = self.config.threshold_mode.lower()

        if background is not None and background.shape[:2] == frame.shape[:2]:
            blurred_fg = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
            blurred_bg = cv2.GaussianBlur(background, (blur_k, blur_k), 0)
            if frame.ndim == 3 and frame.shape[2] == 3 and background.ndim == 3:
                lab_fg = cv2.cvtColor(blurred_fg, cv2.COLOR_BGR2Lab).astype(np.float32)
                lab_bg = cv2.cvtColor(blurred_bg, cv2.COLOR_BGR2Lab).astype(np.float32)
                dist = np.linalg.norm(lab_fg - lab_bg, axis=2)
            else:
                dist = np.abs(blurred_fg.astype(np.float32) - blurred_bg.astype(np.float32))
            if float(dist.max()) < 18.0:
                return np.zeros(frame.shape[:2], dtype=np.uint8)
            dist_u8 = np.clip(dist * (255.0 / max(float(dist.max()), 1.0)), 0, 255).astype(
                np.uint8
            )
            otsu_thresh, mask = cv2.threshold(
                dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            if otsu_thresh < 25:
                _, mask = cv2.threshold(dist_u8, 28, 255, cv2.THRESH_BINARY)
        elif mode == "auto" and frame.ndim == 3 and frame.shape[2] == 3:
            blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            bg_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
            morph_op = (
                cv2.MORPH_BLACKHAT if self.config.assume_dark_object else cv2.MORPH_TOPHAT
            )
            luma_diff = cv2.morphologyEx(gray, morph_op, bg_k).astype(np.float32)

            lab_u8 = cv2.cvtColor(blurred, cv2.COLOR_BGR2Lab)
            lab_bg = cv2.medianBlur(lab_u8, 51).astype(np.float32)
            chroma_diff = np.linalg.norm(
                lab_u8.astype(np.float32)[:, :, 1:3] - lab_bg[:, :, 1:3], axis=2
            )
            score = np.maximum(luma_diff, chroma_diff * 1.2)
            if float(score.max()) < 18.0:
                return np.zeros(frame.shape[:2], dtype=np.uint8)
            score_u8 = np.clip(score * (255.0 / max(float(score.max()), 1.0)), 0, 255).astype(
                np.uint8
            )
            otsu_thresh, mask = cv2.threshold(
                score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            if otsu_thresh < 25:
                _, mask = cv2.threshold(score_u8, 28, 255, cv2.THRESH_BINARY)
        else:
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame.ndim == 3
                else frame.copy()
            )
            blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
            if float(blurred.std()) < 4.0:
                return np.zeros(gray.shape[:2], dtype=np.uint8)

            thresh_type = (
                cv2.THRESH_BINARY_INV if self.config.assume_dark_object else cv2.THRESH_BINARY
            )
            if mode == "adaptive":
                block_size = _odd_kernel(self.config.adaptive_block_size, minimum=3)
                mask = cv2.adaptiveThreshold(
                    blurred,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    thresh_type,
                    block_size,
                    self.config.adaptive_c,
                )
            else:
                _, mask = cv2.threshold(
                    blurred, 0, 255, thresh_type + cv2.THRESH_OTSU
                )

        morph_k = _odd_kernel(self.config.morph_kernel, minimum=3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        if self.config.morph_close_iters > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel, iterations=self.config.morph_close_iters
            )
        if self.config.morph_open_iters > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, kernel, iterations=self.config.morph_open_iters
            )
        return mask

    def detect(
        self, frame: np.ndarray, background: np.ndarray | None = None
    ) -> list[DetectedTool]:
        """Detect candidate tool contours and compute shape/orientation descriptors."""
        mask = self.segment(frame, background=background)
        return self.detect_from_mask(mask)

    def detect_from_mask(self, mask: np.ndarray) -> list[DetectedTool]:
        """Extract DetectedTool entries from a precomputed binary mask."""
        h, w = mask.shape[:2]
        max_area_px = float(h * w) * self.config.max_area_ratio
        margin = max(0, int(self.config.border_margin_px))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results: list[DetectedTool] = []

        for contour in contours:
            area_px = float(cv2.contourArea(contour))
            if area_px < self.config.min_area_px or area_px > max_area_px:
                continue

            x, y, bw, bh = cv2.boundingRect(contour)
            if margin > 0 and (
                x <= margin or y <= margin or (x + bw) >= (w - margin) or (y + bh) >= (h - margin)
            ):
                continue

            rect = cv2.minAreaRect(contour)
            (rx, ry), (rw, rh), _ = rect
            length_px = float(max(rw, rh))
            width_px = float(min(rw, rh))
            if width_px <= 1e-6:
                continue
            aspect_ratio = length_px / width_px
            if aspect_ratio < self.config.min_aspect_ratio:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = area_px / hull_area if hull_area > 1e-6 else 0.0

            moments = cv2.moments(contour)
            if abs(moments["m00"]) > 1e-6:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx, cy = float(rx), float(ry)

            box_points = cv2.boxPoints(rect).astype(np.float32)
            orientation_deg = _compute_major_axis_angle(contour, box_points)

            shape_dist: float | None = None
            if self.template_contour is not None:
                shape_dist = float(
                    cv2.matchShapes(
                        contour, self.template_contour, cv2.CONTOURS_MATCH_I3, 0.0
                    )
                )
                if shape_dist > self.config.max_shape_distance:
                    continue

            results.append(
                DetectedTool(
                    contour=contour,
                    hull=hull,
                    box_points=box_points,
                    center_px=(cx, cy),
                    rect_center_px=(float(rx), float(ry)),
                    orientation_deg=orientation_deg,
                    length_px=length_px,
                    width_px=width_px,
                    area_px=area_px,
                    hull_area_px=hull_area,
                    solidity=solidity,
                    aspect_ratio=aspect_ratio,
                    shape_distance=shape_dist,
                )
            )

        if self.template_contour is not None:
            results.sort(
                key=lambda item: (
                    item.shape_distance if item.shape_distance is not None else float("inf"),
                    -item.area_px,
                )
            )
        else:
            results.sort(key=lambda item: item.area_px, reverse=True)
        return results

    def detect_primary(
        self, frame: np.ndarray, background: np.ndarray | None = None
    ) -> DetectedTool | None:
        """Return the largest detected tool on the table, or None."""
        detections = self.detect(frame, background=background)
        return detections[0] if detections else None


# ---------------------------------------------------------------------------
# Person detection (for the hand-over phase of pick-and-give task)
# ---------------------------------------------------------------------------

# Candidate Haar cascades for detecting the person in front of the arm.
# upper-body works best for a seated person at arm's length from the camera.
PERSON_CASCADE_CANDIDATES: list[str] = [
    "/usr/share/opencv4/haarcascades/haarcascade_upperbody.xml",
    "/usr/share/opencv4/haarcascades/haarcascade_fullbody.xml",
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_upperbody.xml",
    "/usr/share/opencv/haarcascades/haarcascade_fullbody.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
]


_PERSON_ONNX_DETECTOR = None
_PERSON_ONNX_SEARCHED = False


def _get_person_onnx_detector():
    """Lazily load COCO YOLO26n ONNX detector for person detection if weights exist."""
    global _PERSON_ONNX_DETECTOR, _PERSON_ONNX_SEARCHED
    if _PERSON_ONNX_SEARCHED:
        return _PERSON_ONNX_DETECTOR
    _PERSON_ONNX_SEARCHED = True
    weights = Path(__file__).resolve().parents[2] / "yolo26n-tools" / "weights" / "yolo26n_coco.onnx"
    if not weights.is_file():
        return None
    try:
        import sys

        tools_src = Path(__file__).resolve().parents[2] / "yolo26n-tools" / "src"
        if tools_src.is_dir() and str(tools_src) not in sys.path:
            sys.path.insert(0, str(tools_src))
        from tools_det.ort_infer import OnnxYoloDetector

        class_names = {i: ("person" if i == 0 else str(i)) for i in range(80)}
        _PERSON_ONNX_DETECTOR = OnnxYoloDetector(
            weights,
            class_names=class_names,
            conf_thresh=0.35,
            iou_thresh=0.45,
            threads=2,
        )
    except Exception:
        _PERSON_ONNX_DETECTOR = None
    return _PERSON_ONNX_DETECTOR


def find_person_cascade() -> cv2.CascadeClassifier | None:
    """Load the first available Haar cascade suitable for person detection."""
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    for path in PERSON_CASCADE_CANDIDATES:
        cascade = cv2.CascadeClassifier(path)
        if not cascade.empty():
            return cascade
    return None


def detect_person(
    frame: np.ndarray,
    cascade: cv2.CascadeClassifier | None = None,
    min_neighbors: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Detect people in front of the arm.

    Uses COCO YOLO26n ONNX (class 0 = person) when available, and safely falls
    back to OpenCV Haar cascade detection when CascadeClassifier is present.

    Returns a list of (x, y, w, h) bounding boxes in pixel coordinates.
    """
    if frame is None or frame.size == 0:
        return []

    if cascade is None:
        onnx_det = _get_person_onnx_detector()
        if onnx_det is not None:
            dets, _ = onnx_det.predict(frame)
            person_boxes = [
                (
                    int(round(d.xyxy[0])),
                    int(round(d.xyxy[1])),
                    max(1, int(round(d.xyxy[2] - d.xyxy[0]))),
                    max(1, int(round(d.xyxy[3] - d.xyxy[1]))),
                )
                for d in dets
                if d.class_id == 0
            ]
            person_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
            return person_boxes

        cascade = find_person_cascade()

    if cascade is None:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(boxes) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes]


def person_seen(boxes: list[tuple[int, int, int, int]], frame_size: tuple[int, int] | None = None) -> bool:
    """Return True when any detected person box is plausibly within central reach.

    ``frame_size`` is ``(width, height)``. A person sitting in front of the arm
    appears in the central ~80% of the frame width.
    """
    if not boxes:
        return False
    if frame_size is None:
        return True
    w, _h = frame_size
    return any((w * 0.1) <= (x + bw / 2.0) <= (w * 0.9) for (x, _y, bw, _bh) in boxes)


def draw_person_overlay(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """Draw person bounding boxes plus a hand-off target point without mutating ``frame``."""
    vis = frame.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (80, 170, 255), 2)
        # Hand-off target: bottom-center of the torso box (approx hand position)
        hx, hy = x + w // 2, y + int(h * 0.75)
        cv2.circle(vis, (hx, hy), 6, (0, 255, 0), -1)
        cv2.putText(
            vis,
            "PERSON",
            (x, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 170, 255),
            2,
        )
    return vis


def draw_detection_overlay(
    frame: np.ndarray, detections: list[DetectedTool]
) -> np.ndarray:
    """Draw contours, convex hulls, min-area boxes, centers, and major axes."""
    vis = frame.copy()
    for idx, det in enumerate(detections):
        cv2.drawContours(vis, [det.contour], -1, (0, 220, 0), 2)
        cv2.drawContours(vis, [det.hull], -1, (255, 200, 0), 1)
        cv2.drawContours(vis, [np.int32(np.round(det.box_points))], -1, (0, 165, 255), 2)

        cx, cy = int(round(det.center_px[0])), int(round(det.center_px[1]))
        cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)

        rad = math.radians(det.orientation_deg)
        half_len = 0.45 * det.length_px
        dx = int(round(math.cos(rad) * half_len))
        dy = int(round(math.sin(rad) * half_len))
        cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (255, 0, 255), 2)

        label = f"#{idx + 1} ang={det.orientation_deg:+.1f}deg area={int(det.area_px)}"
        cv2.putText(
            vis,
            label,
            (max(8, cx - 70), max(22, cy - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            label,
            (max(8, cx - 70), max(22, cy - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (20, 20, 20),
            1,
        )
    return vis
