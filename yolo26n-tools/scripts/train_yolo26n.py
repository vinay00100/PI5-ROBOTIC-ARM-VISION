#!/usr/bin/env python3
"""Fine-tune COCO-pretrained YOLO26n on the prepared hand-tools dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.train import train_yolo26n


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO26n on tools dataset")
    parser.add_argument("--config", default="configs/project_config.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None, help="0 for CUDA GPU or 'cpu'")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train_cfg = dict(cfg["train"])
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch is not None:
        train_cfg["batch"] = args.batch

    device: str | int
    if args.device is not None:
        device = int(args.device) if args.device.isdigit() else args.device
    else:
        device = 0 if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Using CUDA GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    else:
        print("CUDA not available; falling back to CPU.")

    data_yaml = Path(cfg["dataset"]["processed_dir"]) / "data.yaml"
    if not data_yaml.is_file():
        raise SystemExit(
            f"Missing {data_yaml}. Run `python3 scripts/prepare_dataset.py` first."
        )

    best_pt = train_yolo26n(
        data_yaml=data_yaml,
        train_cfg=train_cfg,
        base_weights=cfg["model_weights"],
        device=device,
        seed=int(cfg.get("seed", 42)),
    )
    print(f"Training complete. Best weights saved at: {best_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
