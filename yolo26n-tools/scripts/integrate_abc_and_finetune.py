#!/usr/bin/env python3
"""Integrate ABC-iRobotics/Hand_Tools RGB dataset and fine-tune YOLO26n Pliers detector."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.abc_dataset import integrate_abc_hand_tools
from tools_det.export_bench import export_yolo26n_formats
from tools_det.train import train_yolo26n


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download ABC-iRobotics/Hand_Tools, merge Pliers RGB dataset, fine-tune YOLO26n"
    )
    parser.add_argument("--config", default="configs/pliers_config.json")
    parser.add_argument("--base-weights", default="weights/yolo26n_pliers_real_best.pt")
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds_dir = Path(cfg["dataset"]["processed_dir"])
    if not (ds_dir / "data.yaml").is_file():
        raise SystemExit(f"Missing {ds_dir / 'data.yaml'}")

    counts = integrate_abc_hand_tools(ds_dir)
    print(f"Integrated ABC-iRobotics/Hand_Tools into {ds_dir}: {counts}")

    train_cfg = dict(cfg["train"])
    train_cfg["epochs"] = int(args.epochs)
    train_cfg["patience"] = 8
    train_cfg["name"] = "yolo26n_pliers_abc"

    gpu_dev: str | int = 0 if torch.cuda.is_available() else "cpu"
    best_pt = train_yolo26n(
        data_yaml=ds_dir / "data.yaml",
        train_cfg=train_cfg,
        base_weights=args.base_weights,
        device=gpu_dev,
        seed=int(cfg.get("seed", 42)),
    )

    from ultralytics import YOLO

    test_res = YOLO(str(best_pt), task="detect").val(
        data=str(ds_dir / "data.yaml"),
        split="test",
        imgsz=int(train_cfg.get("imgsz", 640)),
        device=gpu_dev,
        verbose=False,
    )
    metrics = {
        "precision": round(float(test_res.box.mp), 4),
        "recall": round(float(test_res.box.mr), 4),
        "map50": round(float(test_res.box.map50), 4),
        "map50_95": round(float(test_res.box.map), 4),
    }
    print(f"ABC-integrated TEST metrics: {metrics}")

    out_pt = Path("weights/yolo26n_pliers_real_best.pt")
    hist_dir = out_pt.parent / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    if out_pt.is_file():
        shutil.copy2(out_pt, hist_dir / "yolo26n_pliers_real_pre_abc.pt")
    shutil.copy2(best_pt, out_pt)
    exported = export_yolo26n_formats(out_pt, imgsz=int(train_cfg.get("imgsz", 640)))
    print(f"Exported ABC fine-tuned weights: {exported}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
