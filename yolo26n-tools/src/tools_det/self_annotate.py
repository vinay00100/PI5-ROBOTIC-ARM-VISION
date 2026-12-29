"""Video frame extraction, deduplication, TTA self-annotation, and hand-review helpers."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from tools_det.dataset import convert_xyxy_to_yolo
from tools_det.infer import enhance_dark_frame, resolve_video_source


def _is_duplicate_frame(
    frame: np.ndarray, prev_small: np.ndarray | None, min_diff: float
) -> tuple[bool, np.ndarray]:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
    if prev_small is not None and min_diff > 0.0:
        diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
        if diff < min_diff:
            return True, prev_small
    return False, small


def extract_diverse_frames(
    video_path: str | Path,
    max_frames: int = 45,
    min_sharpness: float = 20.0,
    min_frame_diff: float = 3.0,
) -> list[np.ndarray]:
    """Break a recorded video into sharp, non-duplicate, evenly sampled frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, total // max(max_frames * 2, 1)) if total > 0 else 4
    candidates: list[tuple[float, np.ndarray]] = []
    prev_small: np.ndarray | None = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % stride == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharpness >= min_sharpness:
                    dup, next_small = _is_duplicate_frame(frame, prev_small, min_frame_diff)
                    if not dup:
                        candidates.append((sharpness, frame))
                        prev_small = next_small
            idx += 1
    finally:
        cap.release()

    if len(candidates) <= max_frames:
        return [f for _, f in candidates]

    step = len(candidates) / float(max_frames)
    selected: list[np.ndarray] = []
    for k in range(max_frames):
        lo = int(k * step)
        hi = max(lo + 1, int((k + 1) * step))
        # Pick sharpest frame in each temporal bucket to suppress motion blur
        best = max(candidates[lo:hi], key=lambda item: item[0])
        selected.append(best[1])
    return selected


def record_camera_clip(
    source: str | int,
    output_path: str | Path,
    duration_s: float = 15.0,
) -> Path:
    """Record a video clip from camera (or HTTP stream used in deployment) with preview."""
    src = resolve_video_source(source)
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera source: {source}")

    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    if fps <= 1.0 or fps > 60.0:
        fps = 20.0

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError(f"Failed to read initial frame from {source}")
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    win = "Recording Arm Camera (move/rotate Pliers | s=stop early)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    import time

    t0 = time.monotonic()
    frames_written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            writer.write(frame)
            frames_written += 1

            elapsed = time.monotonic() - t0
            rem = max(0.0, duration_s - elapsed)
            vis = frame.copy()
            hud = f"REC {elapsed:.1f}s / {duration_s:.0f}s (frames={frames_written}) | press s to finish"
            cv2.putText(vis, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(vis, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed or (key in (ord("s"), ord("q"), 27) and elapsed >= 2.5) or rem <= 0.0:
                break
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()
    return out_path


def self_annotate_frames(
    frames: list[np.ndarray],
    weights_path: str | Path,
    conf_thresh: float = 0.25,
    device: str | int = 0,
    imgsz: int = 640,
    min_area_frac: float = 0.005,
    max_area_frac: float = 0.19,
    neighbor_window: int = 3,
    neighbor_dist_px: float = 130.0,
    grid_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]]:
    """Run tight single-scale detection + area & temporal filtering to self-annotate Pliers.

    Frames with zero confident detections are NEVER emitted as negative labels automatically;
    they are flagged as `missed_needs_review` in the manifest so a missed Pliers detection
    cannot corrupt the training set as a false negative.
    """
    import math
    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="detect")
    raw_per_frame: list[list[tuple[float, tuple[float, float, float, float], int]]] = []

    for frame in frames:
        h, w = frame.shape[:2]
        frame_area = max(float(w * h), 1.0)
        res = model.predict(
            source=frame, conf=conf_thresh, imgsz=imgsz, device=device, augment=False, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            enh, boosted = enhance_dark_frame(frame)
            if boosted:
                res = model.predict(
                    source=enh,
                    conf=conf_thresh,
                    imgsz=imgsz,
                    device=device,
                    augment=False,
                    verbose=False,
                )[0]

        cands: list[tuple[float, tuple[float, float, float, float], int]] = []
        if res.boxes is not None:
            for xyxy, cls_t, conf_t in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                area_frac = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
                if min_area_frac <= area_frac <= max_area_frac:
                    cands.append((float(conf_t), (x1, y1, x2, y2), int(cls_t)))
        raw_per_frame.append(cands)

    hi_centers = [
        ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
        for cands in raw_per_frame
        for conf, b, _ in cands
        if conf >= max(conf_thresh, 0.38)
    ]
    med_x = float(np.median([p[0] for p in hi_centers])) if hi_centers else 0.0
    med_y = float(np.median([p[1] for p in hi_centers])) if hi_centers else 0.0

    labeled: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]] = []
    preview_tiles: list[np.ndarray] = []
    manifest_entries: list[dict[str, object]] = []

    for idx, frame in enumerate(frames):
        cands = raw_per_frame[idx]
        if not cands:
            manifest_entries.append({"frame_idx": idx, "status": "missed_needs_review", "boxes": 0})
            continue

        h, w = frame.shape[:2]
        valid: list[tuple[float, tuple[float, float, float, float], int]] = []
        for conf, box, cid in cands:
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
            has_neighbor = False
            for j in range(
                max(0, idx - neighbor_window), min(len(raw_per_frame), idx + neighbor_window + 1)
            ):
                if j == idx:
                    continue
                if any(
                    math.hypot(cx - (nb[0] + nb[2]) * 0.5, cy - (nb[1] + nb[3]) * 0.5)
                    <= neighbor_dist_px
                    for _, nb, _ in raw_per_frame[j]
                ):
                    has_neighbor = True
                    break
            near_median = (not hi_centers) or math.hypot(cx - med_x, cy - med_y) <= 220.0
            if (has_neighbor or conf >= 0.50) and (near_median or conf >= 0.45):
                valid.append((conf, box, cid))

        if not valid:
            manifest_entries.append({"frame_idx": idx, "status": "missed_needs_review", "boxes": 0})
            continue

        conf, (x1, y1, x2, y2), cid = max(valid, key=lambda item: item[0])
        conv = convert_xyxy_to_yolo((x1, y1, x2, y2), w, h)
        if conv is None:
            manifest_entries.append({"frame_idx": idx, "status": "missed_needs_review", "boxes": 0})
            continue

        cx_n, cy_n, bw_n, bh_n, _ = conv
        labeled.append((frame, [(cid, cx_n, cy_n, bw_n, bh_n)]))
        manifest_entries.append(
            {
                "frame_idx": idx,
                "status": "detected",
                "boxes": 1,
                "min_conf": round(conf, 4),
            }
        )
        if len(preview_tiles) < 16:
            tile = frame.copy()
            ix1, iy1, ix2, iy2 = (int(round(v)) for v in (x1, y1, x2, y2))
            cv2.rectangle(tile, (ix1, iy1), (ix2, iy2), (0, 230, 80), 2)
            cv2.putText(
                tile,
                f"Pliers {conf:.2f}",
                (ix1, max(18, iy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 230, 80),
                2,
            )
            preview_tiles.append(cv2.resize(tile, (320, 240)))

    if grid_path is not None and preview_tiles:
        cols = min(4, len(preview_tiles))
        rows = (len(preview_tiles) + cols - 1) // cols
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        grid_rows = []
        for r in range(rows):
            row_imgs = preview_tiles[r * cols : (r + 1) * cols]
            while len(row_imgs) < cols:
                row_imgs.append(blank)
            grid_rows.append(np.hstack(row_imgs))
        out_grid = Path(grid_path)
        out_grid.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_grid), np.vstack(grid_rows))

    if manifest_path is not None:
        mpath = Path(manifest_path)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

    return labeled


def review_self_annotations(
    labeled: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]],
) -> list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]]:
    """Interactive hand-review over self-annotated frames (`SPACE`=keep, `x`=drop, `q`=finish)."""
    if not labeled:
        return []
    win = "Review Self-Annotations (SPACE=keep | x=drop | q=done)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    kept: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]] = []
    try:
        for idx, (frame, boxes) in enumerate(labeled):
            h, w = frame.shape[:2]
            vis = frame.copy()
            for _, cx, cy, bw, bh in boxes:
                x1 = int(round((cx - 0.5 * bw) * w))
                y1 = int(round((cy - 0.5 * bh) * h))
                x2 = int(round((cx + 0.5 * bw) * w))
                y2 = int(round((cy + 0.5 * bh) * h))
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 80), 2)
            hud = f"Frame {idx + 1}/{len(labeled)} | boxes={len(boxes)} | SPACE=keep x=drop q=finish"
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 180), 1)
            cv2.imshow(win, vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                kept.extend(labeled[idx:])
                break
            if key == ord("x"):
                continue
            kept.append((frame, boxes))
    finally:
        cv2.destroyAllWindows()
    return kept
