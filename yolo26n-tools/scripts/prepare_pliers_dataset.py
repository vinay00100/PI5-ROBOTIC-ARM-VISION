#!/usr/bin/env python3
"""Build a Pliers-only 360-degree + motion-blur + hard-negative YOLO dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.dataset import build_pliers_only_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Pliers-only YOLO dataset")
    parser.add_argument("--config", default="configs/pliers_config.json")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    yaml_path = build_pliers_only_dataset(
        src_dir=ds_cfg["source_processed_dir"],
        out_dir=ds_cfg["processed_dir"],
        plier_class_names=ds_cfg["plier_classes"],
        motion_blur_ratio=float(ds_cfg.get("motion_blur_ratio", 0.30)),
        negative_ratio=float(ds_cfg.get("negative_ratio", 0.35)),
        seed=int(cfg.get("seed", 42)),
    )
    stats = Path(ds_cfg["processed_dir"]) / "pliers_prep_stats.json"
    print(stats.read_text(encoding="utf-8"))
    print(f"Pliers data.yaml written to: {yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
