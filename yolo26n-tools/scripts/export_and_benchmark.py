#!/usr/bin/env python3
"""Export best YOLO26n weights to ONNX & NCNN and benchmark separated latency/FPS."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.export_bench import benchmark_ultralytics_model, export_yolo26n_formats


def main() -> int:
    parser = argparse.ArgumentParser(description="Export ONNX/NCNN and benchmark YOLO26n")
    parser.add_argument("--config", default="configs/project_config.json")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    exp_cfg = cfg["export"]
    imgsz = int(exp_cfg.get("imgsz", 640))
    warmup = int(args.warmup if args.warmup is not None else exp_cfg.get("warmup_runs", 10))
    runs = int(args.runs if args.runs is not None else exp_cfg.get("benchmark_runs", 100))

    weights = args.weights or str(
        Path(cfg["train"]["project"]) / cfg["train"]["name"] / "weights" / "best.pt"
    )
    test_dir = Path(cfg["dataset"]["processed_dir"]) / "images" / "test"
    image_paths = sorted(test_dir.glob("*.jpg"))
    if not image_paths:
        raise SystemExit(f"No test images found in {test_dir}")

    exported = export_yolo26n_formats(weights_path=weights, imgsz=imgsz)

    benchmarks: dict[str, dict] = {}
    if torch.cuda.is_available():
        benchmarks["pytorch_gpu"] = benchmark_ultralytics_model(
            exported["pytorch"], image_paths, imgsz=imgsz, device=0, warmup_runs=warmup, benchmark_runs=runs
        )

    for key in ("pytorch", "onnx", "ncnn"):
        benchmarks[f"{key}_cpu"] = benchmark_ultralytics_model(
            exported[key], image_paths, imgsz=imgsz, device="cpu", warmup_runs=warmup, benchmark_runs=runs
        )

    payload = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "exported_paths": exported,
        "benchmarks": benchmarks,
    }
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "deployment_benchmarks.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
