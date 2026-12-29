#!/usr/bin/env python3
"""Evaluate trained YOLO26n weights on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.evaluate import evaluate_yolo26n


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO26n on held-out test split")
    parser.add_argument("--config", default="configs/project_config.json")
    parser.add_argument("--weights", default=None, help="Path to best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    weights = args.weights or str(
        Path(cfg["train"]["project"]) / cfg["train"]["name"] / "weights" / "best.pt"
    )
    data_yaml = Path(cfg["dataset"]["processed_dir"]) / "data.yaml"
    device: str | int = (
        (int(args.device) if args.device.isdigit() else args.device)
        if args.device is not None
        else (0 if torch.cuda.is_available() else "cpu")
    )

    summary = evaluate_yolo26n(
        weights_path=weights,
        data_yaml=data_yaml,
        reports_dir="reports",
        device=device,
        split=args.split,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
