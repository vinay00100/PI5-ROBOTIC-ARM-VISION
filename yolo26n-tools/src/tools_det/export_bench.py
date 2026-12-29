"""Export best YOLO26n weights to ONNX and NCNN and benchmark separated latency/FPS."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tools_det.train import validate_yolo26n_weights


def summarize_latencies_ms(
    preprocess_ms: list[float],
    inference_ms: list[float],
    postprocess_ms: list[float],
) -> dict[str, float]:
    """Compute mean/p95 latencies and separated model vs. end-to-end FPS."""
    pre = float(np.mean(preprocess_ms)) if preprocess_ms else 0.0
    inf = float(np.mean(inference_ms)) if inference_ms else 0.0
    post = float(np.mean(postprocess_ms)) if postprocess_ms else 0.0
    tot = pre + inf + post
    inf_p95 = float(np.percentile(inference_ms, 95)) if inference_ms else 0.0
    tot_arr = [a + b + c for a, b, c in zip(preprocess_ms, inference_ms, postprocess_ms)]
    tot_p95 = float(np.percentile(tot_arr, 95)) if tot_arr else 0.0
    return {
        "preprocess_mean_ms": round(pre, 3),
        "inference_mean_ms": round(inf, 3),
        "inference_p95_ms": round(inf_p95, 3),
        "postprocess_mean_ms": round(post, 3),
        "total_mean_ms": round(tot, 3),
        "total_p95_ms": round(tot_p95, 3),
        "model_fps": round(1000.0 / inf, 2) if inf > 0 else 0.0,
        "end_to_end_fps": round(1000.0 / tot, 2) if tot > 0 else 0.0,
    }


def export_yolo26n_formats(
    weights_path: str | Path,
    imgsz: int = 640,
) -> dict[str, str]:
    """Export trained YOLO26n weights to ONNX and NCNN."""
    from ultralytics import YOLO

    validated = validate_yolo26n_weights(weights_path)
    model = YOLO(validated)

    onnx_path = model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    ncnn_path = model.export(format="ncnn", imgsz=imgsz, half=False)
    return {
        "pytorch": str(Path(validated).resolve()),
        "onnx": str(Path(onnx_path).resolve()),
        "ncnn": str(Path(ncnn_path).resolve()),
    }


def benchmark_ultralytics_model(
    model_path: str | Path,
    image_paths: list[Path],
    imgsz: int = 640,
    device: str | int = "cpu",
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> dict[str, Any]:
    """Benchmark image decoding + separated preprocess / inference / postprocess latency."""
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    if not image_paths:
        raise ValueError("No benchmark images provided")

    # Preload BGR frames to separate disk/video decode time from model runtime
    decode_ms_list: list[float] = []
    frames: list[np.ndarray] = []
    for p in image_paths[: min(len(image_paths), 25)]:
        t0 = time.perf_counter()
        im = cv2.imread(str(p))
        t1 = time.perf_counter()
        if im is not None:
            frames.append(im)
            decode_ms_list.append((t1 - t0) * 1000.0)
    if not frames:
        raise RuntimeError("Failed to decode benchmark images")

    for i in range(warmup_runs):
        model.predict(
            source=frames[i % len(frames)],
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

    pre_ms: list[float] = []
    inf_ms: list[float] = []
    post_ms: list[float] = []

    for i in range(benchmark_runs):
        res = model.predict(
            source=frames[i % len(frames)],
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]
        spd = res.speed
        pre_ms.append(float(spd.get("preprocess", 0.0)))
        inf_ms.append(float(spd.get("inference", 0.0)))
        post_ms.append(float(spd.get("postprocess", 0.0)))

    stats = summarize_latencies_ms(pre_ms, inf_ms, post_ms)
    stats["image_decode_mean_ms"] = round(float(np.mean(decode_ms_list)), 3)
    stats["runs"] = benchmark_runs
    stats["device"] = str(device)
    return stats


def benchmark_video_decode_ms(video_path: str | Path, max_frames: int = 100) -> float:
    """Measure pure OpenCV video decoding latency per frame (ms) separately from inference."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    times: list[float] = []
    try:
        for _ in range(max_frames):
            t0 = time.perf_counter()
            ok, _ = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break
            times.append((t1 - t0) * 1000.0)
    finally:
        cap.release()
    return round(float(np.mean(times)), 3) if times else 0.0
