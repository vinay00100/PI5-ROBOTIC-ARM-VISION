"""Tests for strict YOLO26n enforcement and separated inference timing."""

from __future__ import annotations

import numpy as np
import pytest

from tools_det.train import validate_yolo26n_weights
from tools_det.export_bench import summarize_latencies_ms
from tools_det.infer import BoxSmoother, DetectionBox, enhance_dark_frame, resolve_video_source


def test_resolve_video_source_handles_dev_video_and_indices() -> None:
    assert resolve_video_source("/dev/video2") == 2
    assert resolve_video_source("0") == 0
    assert resolve_video_source(2) == 2
    assert resolve_video_source("clip.mp4") == "clip.mp4"


def test_validate_yolo26n_rejects_other_yolo_models() -> None:
    assert validate_yolo26n_weights("yolo26n.pt") == "yolo26n.pt"
    assert validate_yolo26n_weights("/tmp/runs/yolo26n_tools/weights/best.pt").endswith("best.pt")

    for forbidden in ("yolo11n.pt", "yolo26s.pt", "yolov8n.pt", "yolo26n-seg.pt", "yolo26n-pose.pt"):
        with pytest.raises(ValueError, match="YOLO26n"):
            validate_yolo26n_weights(forbidden)


def test_summarize_latencies_separates_stages_and_computes_fps() -> None:
    summary = summarize_latencies_ms(
        preprocess_ms=[1.0, 1.0, 1.0],
        inference_ms=[4.0, 5.0, 6.0],
        postprocess_ms=[1.0, 1.0, 1.0],
    )
    assert summary["inference_mean_ms"] == pytest.approx(5.0)
    assert summary["total_mean_ms"] == pytest.approx(7.0)
    assert summary["model_fps"] == pytest.approx(200.0)
    assert summary["end_to_end_fps"] == pytest.approx(1000.0 / 7.0, abs=0.02)


def test_box_smoother_averages_boxes_and_survives_brief_dropout() -> None:
    smoother = BoxSmoother(window_size=4, max_missed=1, iou_threshold=0.3)

    b1 = DetectionBox(0, "Pliers", 0.60, (100.0, 100.0, 200.0, 200.0))
    b2 = DetectionBox(0, "Pliers", 0.80, (110.0, 104.0, 210.0, 204.0))
    b3 = DetectionBox(0, "Pliers", 0.70, (102.0, 98.0, 202.0, 198.0))

    smoother.update([b1])
    smoother.update([b2])
    out = smoother.update([b3])

    assert len(out) == 1
    assert out[0].confidence == pytest.approx((0.60 + 0.80 + 0.70) / 3.0, abs=1e-4)
    assert out[0].xyxy[0] == pytest.approx((100.0 + 110.0 + 102.0) / 3.0, abs=1e-4)

    # Survives 1 missed frame without blinking out, then expires after 2 consecutive misses
    held = smoother.update([])
    assert len(held) == 1
    expired = smoother.update([])
    assert expired == []


def test_enhance_dark_frame_brightens_low_light_and_leaves_bright_unchanged() -> None:
    dark = np.full((120, 160, 3), 25, dtype=np.uint8)
    dark[30:90, 50:110] = 45
    enhanced, applied = enhance_dark_frame(dark, dark_luma_threshold=95.0)
    assert applied is True
    assert enhanced.shape == dark.shape
    assert enhanced.dtype == np.uint8
    assert float(enhanced.mean()) > float(dark.mean()) + 15.0

    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    unchanged, applied_bright = enhance_dark_frame(bright, dark_luma_threshold=95.0)
    assert applied_bright is False
    assert np.array_equal(unchanged, bright)


def test_onnx_yolo_detector_decodes_predictions() -> None:
    from pathlib import Path
    import cv2
    from tools_det.ort_infer import OnnxYoloDetector

    onnx_path = Path("weights/yolo26n_pliers_real_best.onnx")
    if not onnx_path.is_file():
        pytest.skip("ONNX weights not present")

    detector = OnnxYoloDetector(onnx_path, class_names={0: "Pliers"}, conf_thresh=0.25)
    # Create an image and verify decode path runs cleanly on both blank and synthetic frames
    blank = np.full((480, 640, 3), 180, dtype=np.uint8)
    boxes, speed = detector.predict(blank)
    assert boxes == []
    assert speed["inference"] > 0.0

    # Test decode helper directly with a synthetic (1, 5, 2) tensor
    raw = np.zeros((1, 5, 2), dtype=np.float32)
    raw[0, :, 0] = [320.0, 240.0, 100.0, 160.0, 0.90]
    raw[0, :, 1] = [100.0, 100.0, 40.0, 40.0, 0.10]
    decoded = detector.decode_output(raw, orig_shape=(480, 640), scale=1.0, dx=0, dy=80)
    assert len(decoded) == 1
    assert decoded[0].class_name == "Pliers"
    assert decoded[0].confidence == pytest.approx(0.90, abs=1e-4)
    assert decoded[0].xyxy == pytest.approx((270.0, 80.0, 370.0, 240.0), abs=1e-3)
