"""Inference helper with temporal mean smoothing and OpenCV dark-frame enhancement."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionBox:
    """Single predicted tool bounding box."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class _TrackedBox:
    """Internal rolling-mean / EMA-stabilized track for one detected object."""

    class_id: int
    class_name: str
    history_xyxy: deque[tuple[float, float, float, float]]
    history_conf: deque[float]
    hits: int = 1
    missed: int = 0
    stable_xyxy: tuple[float, float, float, float] | None = None

    def mean_detection(self) -> DetectionBox:
        arr = np.asarray(self.history_xyxy, dtype=np.float64)
        mean_box = tuple(float(v) for v in arr.mean(axis=0))
        mean_conf = float(np.mean(self.history_conf))
        box = self.stable_xyxy if self.stable_xyxy is not None else mean_box
        return DetectionBox(
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=mean_conf,
            xyxy=(box[0], box[1], box[2], box[3]),
        )


def _iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class BoxSmoother:
    """Smooth and stabilize bounding boxes with hysteresis, deadzone, and confirmation hits."""

    def __init__(
        self,
        window_size: int = 6,
        max_missed: int = 2,
        iou_threshold: float = 0.30,
        min_hits: int = 1,
        acquire_conf: float = 0.0,
        deadzone_px: float = 0.0,
        ema_alpha: float = 1.0,
        max_area_frac: float = 1.0,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.max_missed = max(0, int(max_missed))
        self.iou_threshold = float(iou_threshold)
        self.min_hits = max(1, int(min_hits))
        self.acquire_conf = float(acquire_conf)
        self.deadzone_px = max(0.0, float(deadzone_px))
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.max_area_frac = float(max_area_frac)
        self._tracks: list[_TrackedBox] = []

    def reset(self) -> None:
        """Clear all active smoothing tracks (e.g. on mode or source switch)."""
        self._tracks.clear()

    def update(
        self,
        detections: list[DetectionBox],
        frame_shape: tuple[int, int] | None = None,
    ) -> list[DetectionBox]:
        """Match detections by IoU, reject transient flashes, and apply deadzone/EMA."""
        matched_track_indices: set[int] = set()
        frame_area = (
            float(frame_shape[0] * frame_shape[1])
            if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0
            else 0.0
        )

        for det in detections:
            if frame_area > 0.0 and self.max_area_frac < 1.0:
                box_area = max(0.0, det.xyxy[2] - det.xyxy[0]) * max(0.0, det.xyxy[3] - det.xyxy[1])
                if (box_area / frame_area) > self.max_area_frac:
                    continue

            best_idx = -1
            best_iou = self.iou_threshold
            for ti, tr in enumerate(self._tracks):
                if ti in matched_track_indices or tr.class_id != det.class_id:
                    continue
                ref_box = tr.mean_detection().xyxy
                iou = _iou_xyxy(det.xyxy, ref_box)
                if iou >= best_iou:
                    best_iou = iou
                    best_idx = ti

            if best_idx >= 0:
                tr = self._tracks[best_idx]
                tr.history_xyxy.append(det.xyxy)
                tr.history_conf.append(det.confidence)
                tr.hits += 1
                tr.missed = 0
                raw_mean = tuple(
                    float(v) for v in np.asarray(tr.history_xyxy, dtype=np.float64).mean(axis=0)
                )
                if tr.stable_xyxy is None or self.ema_alpha >= 1.0:
                    tr.stable_xyxy = raw_mean  # type: ignore[assignment]
                else:
                    max_delta = max(abs(a - b) for a, b in zip(raw_mean, tr.stable_xyxy))
                    if max_delta > self.deadzone_px:
                        a = self.ema_alpha
                        tr.stable_xyxy = tuple(
                            a * n + (1.0 - a) * p for n, p in zip(raw_mean, tr.stable_xyxy)
                        )  # type: ignore[assignment]
                matched_track_indices.add(best_idx)
            elif det.confidence >= self.acquire_conf:
                self._tracks.append(
                    _TrackedBox(
                        class_id=det.class_id,
                        class_name=det.class_name,
                        history_xyxy=deque([det.xyxy], maxlen=self.window_size),
                        history_conf=deque([det.confidence], maxlen=self.window_size),
                        hits=1,
                        missed=0,
                        stable_xyxy=det.xyxy,
                    )
                )
                matched_track_indices.add(len(self._tracks) - 1)

        kept: list[_TrackedBox] = []
        for ti, tr in enumerate(self._tracks):
            if ti not in matched_track_indices:
                tr.missed += 1
            if tr.missed <= self.max_missed:
                kept.append(tr)
        self._tracks = kept

        return [tr.mean_detection() for tr in self._tracks if tr.hits >= self.min_hits]


@lru_cache(maxsize=8)
def _gamma_lut(gamma: float) -> np.ndarray:
    return np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )


@lru_cache(maxsize=8)
def _get_clahe(clahe_clip: float) -> cv2.CLAHE:
    return cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))


def enhance_dark_frame(
    frame: np.ndarray,
    dark_luma_threshold: float = 95.0,
    clahe_clip: float = 2.5,
    gamma: float = 0.65,
    force: bool = False,
) -> tuple[np.ndarray, bool]:
    """Enhance low-light frames with OpenCV LAB gamma + CLAHE while leaving bright frames untouched."""
    if frame is None or frame.size == 0:
        return frame, False
    # Fast strided check avoids full-frame Lab conversion on clearly bright scenes (Pi 5 optimization)
    if not force and float(frame[::4, ::4].mean()) >= dark_luma_threshold + 25.0:
        return frame, False

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_luma = float(l_chan.mean())
    if not force and mean_luma >= dark_luma_threshold:
        return frame, False

    # Gamma LUT lifts shadow detail before CLAHE boosts local edge contrast
    l_lifted = cv2.LUT(l_chan, _gamma_lut(float(gamma)))
    l_eq = _get_clahe(float(clahe_clip)).apply(l_lifted)
    merged = cv2.merge([l_eq, a_chan, b_chan])
    out = cv2.cvtColor(merged, cv2.COLOR_Lab2BGR)
    return out, True


def draw_detections(frame: np.ndarray, detections: list[DetectionBox]) -> np.ndarray:
    """Draw smoothed bounding boxes, class names, and mean confidence scores."""
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, y_top), (x1 + tw + 8, y_top + th + 8), (255, 80, 0), -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, y_top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    return vis


def resolve_video_source(source: str | int) -> str | int:
    """Convert numeric strings or '/dev/videoN' paths to integer camera indices for OpenCV 5."""
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    if s.startswith("/dev/video") and s[len("/dev/video") :].isdigit():
        return int(s[len("/dev/video") :])
    return s


def predict_on_source(
    weights_path: str | Path,
    source: str | int,
    conf: float = 0.25,
    imgsz: int = 640,
    device: str | int | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
    smooth_window: int = 6,
    enhance_dark: bool = True,
    dark_luma_threshold: float = 95.0,
) -> list[dict]:
    """Run YOLO26n object detection on an image, directory, video file, or camera."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="detect")
    src_str = str(source).strip()
    is_video_or_cam = (
        isinstance(source, int)
        or src_str.isdigit()
        or src_str.startswith("/dev/video")
        or Path(src_str).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    )

    if not is_video_or_cam:
        results = model.predict(
            source=src_str, conf=conf, imgsz=imgsz, device=device, verbose=False
        )
        summaries: list[dict] = []
        for idx, res in enumerate(results):
            boxes: list[DetectionBox] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy, cls_t, conf_t in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.cls.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                ):
                    cid = int(cls_t)
                    boxes.append(
                        DetectionBox(
                            class_id=cid,
                            class_name=str(model.names.get(cid, cid)),
                            confidence=float(conf_t),
                            xyxy=tuple(float(v) for v in xyxy),
                        )
                    )
            vis = res.plot()
            if save_path is not None:
                out = Path(save_path)
                if len(results) > 1:
                    out.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / f"pred_{idx:04d}.jpg"), vis)
                else:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out), vis)
            if show:
                cv2.imshow("YOLO26n Tool Detection", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            summaries.append(
                {
                    "path": res.path,
                    "speed_ms": {k: round(float(v), 2) for k, v in res.speed.items()},
                    "detections": [
                        {
                            "class": b.class_name,
                            "confidence": round(b.confidence, 4),
                            "xyxy": [round(v, 1) for v in b.xyxy],
                        }
                        for b in boxes
                    ],
                }
            )
        return summaries

    cap_src = resolve_video_source(source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")
    if isinstance(cap_src, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

    win_name = "YOLO26n Tool Detection"
    if show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    smoother = BoxSmoother(
        window_size=smooth_window,
        max_missed=5,
        iou_threshold=0.28,
        min_hits=3,
        acquire_conf=max(conf, 0.42),
        deadzone_px=4.0,
        ema_alpha=0.28,
        max_area_frac=0.45,
    )
    infer_hist: deque[float] = deque(maxlen=max(1, smooth_window * 2))
    decode_hist: deque[float] = deque(maxlen=max(1, smooth_window * 2))

    writer = None
    frame_summaries: list[dict] = []
    try:
        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            writer = cv2.VideoWriter(
                str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

        while True:
            t_dec0 = time.perf_counter()
            ok, frame = cap.read()
            t_dec1 = time.perf_counter()
            if not ok or frame is None:
                break

            proc_frame, dark_boosted = (
                enhance_dark_frame(frame, dark_luma_threshold=dark_luma_threshold)
                if enhance_dark
                else (frame, False)
            )

            res = model.predict(
                source=proc_frame, conf=conf, imgsz=imgsz, device=device, verbose=False
            )[0]

            raw_boxes: list[DetectionBox] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy, cls_t, conf_t in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.cls.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                ):
                    cid = int(cls_t)
                    raw_boxes.append(
                        DetectionBox(
                            class_id=cid,
                            class_name=str(model.names.get(cid, cid)),
                            confidence=float(conf_t),
                            xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        )
                    )

            smoothed_boxes = (
                smoother.update(raw_boxes, frame_shape=proc_frame.shape[:2])
                if smooth_window > 1
                else raw_boxes
            )
            vis = draw_detections(proc_frame, smoothed_boxes)

            decode_ms = (t_dec1 - t_dec0) * 1000.0
            inf_ms = float(res.speed.get("inference", 0.0))
            decode_hist.append(decode_ms)
            infer_hist.append(inf_ms)
            mean_dec = float(np.mean(decode_hist))
            mean_inf = float(np.mean(infer_hist))
            mean_fps = 1000.0 / max(mean_inf, 0.1)

            dark_tag = "DARK-BOOST" if dark_boosted else "NORMAL"
            hud = (
                f"mean_infer={mean_inf:.1f}ms ({mean_fps:.0f} FPS) "
                f"decode={mean_dec:.1f}ms | smooth={smooth_window} | {dark_tag}"
            )
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)

            if writer is not None:
                writer.write(vis)
            if show:
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF
                try:
                    closed = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    closed = True
                if key in (27, ord("q")) or closed:
                    break

            frame_summaries.append(
                {
                    "decode_ms": round(mean_dec, 2),
                    "inference_ms": round(mean_inf, 2),
                    "dark_enhanced": dark_boosted,
                    "num_detections": len(smoothed_boxes),
                }
            )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    return frame_summaries
