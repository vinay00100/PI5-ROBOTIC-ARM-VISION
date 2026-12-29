"""Tests for video frame extraction, deduplication, self-annotation, and Pi 5 helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tools_det.abc_dataset import abc_row_to_yolo_boxes
from tools_det.dataset import convert_xyxy_to_yolo, merge_webcam_samples
from tools_det.infer import BoxSmoother, DetectionBox, enhance_dark_frame
from tools_det.ort_infer import create_pi_detector
from tools_det.self_annotate import extract_diverse_frames, self_annotate_frames


def test_self_annotate_frames_runs_on_weights_and_writes_manifest(tmp_path: Path) -> None:
    conv = convert_xyxy_to_yolo((100.0, 50.0, 300.0, 250.0), 640, 480)
    assert conv is not None
    cx, cy, bw, bh, clamped = conv
    assert clamped is False
    assert (cx, cy, bw, bh) == (200.0 / 640.0, 150.0 / 480.0, 200.0 / 640.0, 200.0 / 480.0)

    weights = Path("weights/yolo26n_pliers_real_best.pt")
    if weights.is_file():
        blank = np.full((240, 320, 3), 180, dtype=np.uint8)
        manifest = tmp_path / "manifest.json"
        assert (
            self_annotate_frames([blank], weights_path=weights, device="cpu", manifest_path=manifest)
            == []
        )
        assert "missed_needs_review" in manifest.read_text(encoding="utf-8")


def test_extract_diverse_frames_samples_sharp_and_dedupes_static_frames(tmp_path: Path) -> None:
    vid = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 120))
    # First half: identical static frame repeated 12 times
    static = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(static, (20, 20), (80, 90), (240, 240, 240), 2)
    for _ in range(12):
        writer.write(static)
    # Second half: moving sharp frames
    for i in range(18):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 3, 20), (80 + i * 3, 90), (240, 240, 240), 2)
        cv2.putText(frame, f"{i}", (25 + i * 3, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    frames = extract_diverse_frames(vid, max_frames=8, min_sharpness=10.0, min_frame_diff=3.0)
    assert 2 <= len(frames) <= 8
    assert frames[0].shape == (120, 160, 3)


def test_merge_webcam_samples_uses_contiguous_split(tmp_path: Path) -> None:
    samples = []
    for i in range(10):
        img = np.full((64, 64, 3), i * 20, dtype=np.uint8)
        samples.append((img, [(0, 0.5, 0.5, 0.2, 0.2)]))

    res = merge_webcam_samples(
        samples, dataset_dir=tmp_path, val_fraction=0.20, train_repeat=1, contiguous_split=True
    )
    assert res["train_unique"] == 8
    assert res["val_unique"] == 2
    # Last 2 frames (intensities ~160, ~180) must be in val, not mixed with first 8
    val_im = cv2.imread(str(tmp_path / "images" / "val" / "webcam_val_0000.jpg"))
    tr_im = cv2.imread(str(tmp_path / "images" / "train" / "webcam_tr_0000_r0.jpg"))
    assert val_im is not None and tr_im is not None
    assert float(val_im.mean()) > 140.0
    assert float(tr_im.mean()) < 20.0


def test_enhance_dark_frame_and_box_smoother_reset() -> None:
    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    out_b, boosted_b = enhance_dark_frame(bright, dark_luma_threshold=95.0)
    assert boosted_b is False
    assert np.array_equal(out_b, bright)

    dark = np.full((120, 160, 3), 35, dtype=np.uint8)
    out_d, boosted_d = enhance_dark_frame(dark, dark_luma_threshold=95.0)
    assert boosted_d is True
    assert float(out_d.mean()) > float(dark.mean())

    smoother = BoxSmoother(window_size=4, max_missed=2)
    smoother.update([DetectionBox(0, "Pliers", 0.8, (10.0, 10.0, 50.0, 50.0))])
    assert len(smoother.update([])) == 1
    smoother.reset()
    assert smoother.update([]) == []


def test_create_pi_detector_supports_ncnn_and_onnx() -> None:
    onnx_path = Path("weights/yolo26n_pliers_real_best.onnx")
    ncnn_dir = Path("weights/yolo26n_pliers_real_best_ncnn_model")
    if not onnx_path.is_file() or not ncnn_dir.is_dir():
        return

    blank = np.full((480, 640, 3), 180, dtype=np.uint8)
    det_onnx = create_pi_detector(onnx_path, backend="onnx")
    assert det_onnx.backend_name in ("onnxruntime", "cv2.dnn")
    b1, _ = det_onnx.predict(blank)
    assert b1 == []

    det_ncnn = create_pi_detector(ncnn_dir, backend="ncnn")
    assert det_ncnn.backend_name == "ncnn"
    b2, _ = det_ncnn.predict(blank)
    assert b2 == []

    # Auto mode selects NCNN when available, and falls back to ONNX when ncnn is absent
    det_auto = create_pi_detector(onnx_path, backend="auto")
    assert det_auto.backend_name == "ncnn"


def test_box_smoother_hysteresis_min_hits_deadzone_and_area_filter() -> None:
    smoother = BoxSmoother(
        window_size=4,
        max_missed=3,
        iou_threshold=0.30,
        min_hits=3,
        acquire_conf=0.45,
        deadzone_px=4.0,
        ema_alpha=0.25,
        max_area_frac=0.45,
    )
    frame_shape = (480, 640)

    # Low-conf (<0.45) detection must NOT acquire a new track, nor giant box (>0.45 frame area)
    low = DetectionBox(0, "Pliers", 0.35, (100.0, 100.0, 200.0, 200.0))
    giant = DetectionBox(0, "Pliers", 0.90, (0.0, 0.0, 600.0, 400.0))
    assert smoother.update([low, giant], frame_shape=frame_shape) == []

    # High-conf detection needs min_hits=3 consecutive frames before appearing
    hi = DetectionBox(0, "Pliers", 0.60, (100.0, 100.0, 200.0, 200.0))
    assert smoother.update([hi], frame_shape=frame_shape) == []
    assert smoother.update([hi], frame_shape=frame_shape) == []
    out3 = smoother.update([hi], frame_shape=frame_shape)
    assert len(out3) == 1

    # Small <=4px jitter stays frozen inside deadzone; lower-conf (0.35) continues locked track
    jitter = DetectionBox(0, "Pliers", 0.35, (102.0, 101.0, 202.0, 201.0))
    out4 = smoother.update([jitter], frame_shape=frame_shape)
    assert len(out4) == 1
    assert out4[0].xyxy == (100.0, 100.0, 200.0, 200.0)


def test_abc_row_to_yolo_boxes_filters_only_pliers() -> None:
    boxes = abc_row_to_yolo_boxes(
        object_names=["Rachet", "Pliers", "Screwdriver", "pliers"],
        boxes_xywh=[[10, 10, 50, 50], [100, 100, 200, 100], [20, 20, 30, 80], [300, 200, 100, 100]],
        img_w=1000,
        img_h=500,
    )
    assert len(boxes) == 2
    assert boxes[0][0] == 0
    assert boxes[0][1:] == (0.2, 0.3, 0.2, 0.2)
    assert boxes[1][1:] == (0.35, 0.5, 0.1, 0.2)
