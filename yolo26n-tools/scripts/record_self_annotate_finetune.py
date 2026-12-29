#!/usr/bin/env python3
"""Record video -> extract diverse frames -> self-annotate -> review -> fine-tune -> holdout gate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.dataset import merge_webcam_samples  # noqa: E402
from tools_det.export_bench import export_yolo26n_formats  # noqa: E402
from tools_det.self_annotate import (  # noqa: E402
    extract_diverse_frames,
    record_camera_clip,
    review_self_annotations,
    self_annotate_frames,
)
from tools_det.train import train_yolo26n  # noqa: E402


def _eval_holdout(weights_path: Path, data_yaml: Path, imgsz: int, device: str | int) -> dict[str, float]:
    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="detect")
    res = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)
    box = res.box
    return {
        "precision": float(getattr(box, "mp", 0.0)),
        "recall": float(getattr(box, "mr", 0.0)),
        "map50": float(getattr(box, "map50", 0.0)),
        "map50_95": float(getattr(box, "map", 0.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record clip, self-annotate, review, fine-tune from fixed base, and gate promotion on holdout"
    )
    parser.add_argument(
        "--source",
        default="http://127.0.0.1:8080/video_feed",
        help="Prefer recording through the deployment camera/stream path (or /dev/videoN)",
    )
    parser.add_argument("--video-out", default="data/live_capture/arm_cam_clip.mp4")
    parser.add_argument("--duration", type=float, default=15.0, help="Recording length in seconds")
    parser.add_argument("--max-frames", type=int, default=45)
    parser.add_argument("--self-conf", type=float, default=0.42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--config", default="configs/pliers_config.json")
    parser.add_argument(
        "--base-weights",
        default="weights/yolo26n_pliers_best.pt",
        help="Fixed base model to fine-tune from (prevents recursive self-training drift)",
    )
    parser.add_argument("--out-weights", default="weights/yolo26n_pliers_real_best.pt")
    parser.add_argument(
        "--holdout-yaml",
        type=Path,
        default=None,
        help="Separate-session human-labeled holdout data.yaml (recommended)",
    )
    parser.add_argument("--skip-record", action="store_true", help="Use existing --video-out file")
    parser.add_argument(
        "--no-review",
        action="store_true",
        help="Skip interactive hand-review of self-annotated frames",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Promote fine-tuned weights even if holdout precision/recall drops",
    )
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds_dir = Path(cfg["dataset"]["processed_dir"])
    if not (ds_dir / "data.yaml").is_file():
        raise SystemExit(f"Missing {ds_dir / 'data.yaml'}")

    video_path = Path(args.video_out)
    if not args.skip_record:
        record_camera_clip(args.source, video_path, duration_s=args.duration)

    frames = extract_diverse_frames(video_path, max_frames=args.max_frames)
    print(f"Extracted {len(frames)} sharp, non-duplicate frames from {video_path}")

    gpu_dev: str | int = 0 if torch.cuda.is_available() else "cpu"
    imgsz = int(cfg["train"].get("imgsz", 640))
    grid_path = Path("reports/pliers_self_annotated/self_annotated_grid.jpg")
    manifest_path = Path("reports/pliers_self_annotated/review_manifest.json")
    labeled = self_annotate_frames(
        frames,
        weights_path=args.base_weights,
        conf_thresh=args.self_conf,
        device=gpu_dev,
        imgsz=imgsz,
        grid_path=grid_path,
        manifest_path=manifest_path,
    )
    print(
        f"Self-annotated {len(labeled)}/{len(frames)} frames with Pliers "
        f"(grid: {grid_path}, manifest: {manifest_path})"
    )

    if not args.no_review and os.environ.get("DISPLAY"):
        labeled = review_self_annotations(labeled)
        print(f"Kept {len(labeled)} frames after hand-review")

    if len(labeled) < 6:
        raise SystemExit(
            f"Only {len(labeled)} frames had reviewed Pliers detections (need >= 6). "
            "Hold the pliers clearly in view of the camera and retry."
        )

    counts = merge_webcam_samples(
        labeled,
        dataset_dir=ds_dir,
        val_fraction=0.20,
        train_repeat=6,
        seed=int(cfg.get("seed", 42)),
        contiguous_split=True,
    )
    print(f"Contiguously merged reviewed frames into {ds_dir}: {counts}")

    train_cfg = dict(cfg["train"])
    train_cfg["epochs"] = int(args.epochs)
    train_cfg["patience"] = max(5, int(args.epochs))
    train_cfg["name"] = "yolo26n_pliers_self"

    best_pt = train_yolo26n(
        data_yaml=ds_dir / "data.yaml",
        train_cfg=train_cfg,
        base_weights=args.base_weights,
        device=gpu_dev,
        seed=int(cfg.get("seed", 42)),
    )

    holdout_yaml = args.holdout_yaml or (ds_dir / "data.yaml")
    out_pt = Path(args.out_weights)
    baseline_pt = out_pt if out_pt.is_file() else Path(args.base_weights)

    base_metrics = _eval_holdout(baseline_pt, holdout_yaml, imgsz=imgsz, device=gpu_dev)
    cand_metrics = _eval_holdout(best_pt, holdout_yaml, imgsz=imgsz, device=gpu_dev)
    print(f"Baseline holdout ({baseline_pt.name}): {base_metrics}")
    print(f"Candidate holdout ({best_pt.name}): {cand_metrics}")

    ok_precision = cand_metrics["precision"] >= base_metrics["precision"] - 0.01
    ok_recall = cand_metrics["recall"] >= base_metrics["recall"] - 0.01
    if not (ok_precision and ok_recall) and not args.force_promote:
        cand_dir = Path("weights/candidates")
        cand_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        saved_cand = cand_dir / f"{out_pt.stem}_{stamp}.pt"
        shutil.copy2(best_pt, saved_cand)
        print(
            f"[HOLD] Candidate did not pass holdout gate (precision/recall dropped); "
            f"kept existing {out_pt} and saved candidate to {saved_cand}"
        )
        return 1

    if out_pt.is_file():
        hist_dir = out_pt.parent / "history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        shutil.copy2(out_pt, hist_dir / f"{out_pt.stem}_{stamp}.pt")
        onnx_prev = out_pt.with_suffix(".onnx")
        if onnx_prev.is_file():
            shutil.copy2(onnx_prev, hist_dir / f"{out_pt.stem}_{stamp}.onnx")

    shutil.copy2(best_pt, out_pt)
    exported = export_yolo26n_formats(out_pt, imgsz=imgsz)
    print(f"Promoted & exported weights: {exported}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
