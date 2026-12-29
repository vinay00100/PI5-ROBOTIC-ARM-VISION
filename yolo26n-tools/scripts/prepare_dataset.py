#!/usr/bin/env python3
"""Download, inspect, deduplicate, and split the tools dataset (70:20:10) into YOLO format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools_det.dataset import (
    build_yolo_dataset,
    compute_split_class_stats,
    deduplicate_samples,
    download_hf_parquet_files,
    inspect_and_load_parquet_samples,
    split_samples,
)


def _format_audit_markdown(audit: dict, dedup: dict, split_stats: dict, cfg: dict) -> str:
    ds_cfg = cfg["dataset"]
    lines = [
        "# Dataset Inspection & Preparation Report",
        "",
        f"- **Dataset:** `{ds_cfg['hf_repo']}`",
        f"- **License:** {ds_cfg['license']}",
        f"- **Upstream Source:** {ds_cfg['upstream_source']}",
        f"- **Total Parquet Rows:** {audit['total_parquet_rows']}",
        f"- **Corrupted / Unreadable Images:** {audit['corrupted_images']}",
        f"- **Dropped Empty After Class Filter:** {audit['empty_after_class_filter']}",
        f"- **Clamped Out-of-Bounds Boxes:** {audit['clamped_boxes']}",
        f"- **Dropped Degenerate Boxes:** {audit['degenerate_boxes_dropped']}",
        f"- **Excluded Non-Tool Classes:** {', '.join(audit['excluded_classes'])}",
        "",
        "## Deduplication (Leakage Prevention)",
        f"- **Input Valid Samples:** {dedup['input_samples']}",
        f"- **Exact SHA-256 Duplicates Removed:** {dedup['exact_duplicates']}",
        f"- **Near-Duplicates (dHash) Removed:** {dedup['near_duplicates']}",
        f"- **Unique Samples Retained:** {dedup['kept_unique_samples']}",
        "",
        "## Split Summary (70:20:10)",
    ]
    for sname, sdata in split_stats["per_split"].items():
        lines.append(f"- **{sname}**: {sdata['num_images']} images")
    lines.extend(
        [
            f"- **Box Class Imbalance (max/min ratio):** {split_stats['box_imbalance_max_min_ratio']}x",
            "",
            "## Per-Class Counts (After Deduplication)",
            "",
            "| Class | Total Images | Total Boxes | Train Boxes | Val Boxes | Test Boxes |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cname in audit["active_classes"]:
        tot_img = split_stats["total_images_per_class"].get(cname, 0)
        tot_box = split_stats["total_boxes_per_class"].get(cname, 0)
        tr_b = split_stats["per_split"]["train"]["boxes_per_class"].get(cname, 0)
        va_b = split_stats["per_split"]["val"]["boxes_per_class"].get(cname, 0)
        te_b = split_stats["per_split"]["test"]["boxes_per_class"].get(cname, 0)
        lines.append(f"| `{cname}` | {tot_img} | {tot_box} | {tr_b} | {va_b} | {te_b} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare YOLO26n hand-tools dataset")
    parser.add_argument("--config", default="configs/project_config.json")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]

    parquet_paths = download_hf_parquet_files(
        hf_repo=ds_cfg["hf_repo"],
        raw_dir=ds_cfg["raw_dir"],
    )
    samples, class_names, audit = inspect_and_load_parquet_samples(
        parquet_paths=parquet_paths,
        excluded_classes=ds_cfg.get("excluded_classes", []),
    )
    unique_samples, dedup_stats = deduplicate_samples(
        samples, hamming_threshold=int(ds_cfg.get("dedup_hamming_threshold", 4))
    )

    ratios = (
        float(ds_cfg["split_ratios"]["train"]),
        float(ds_cfg["split_ratios"]["val"]),
        float(ds_cfg["split_ratios"]["test"]),
    )
    splits = split_samples(unique_samples, ratios=ratios, seed=int(cfg.get("seed", 42)))
    yaml_path = build_yolo_dataset(
        splits=splits, class_names=class_names, out_dir=ds_cfg["processed_dir"]
    )
    split_stats = compute_split_class_stats(splits, class_names)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    full_audit = {
        "audit": audit,
        "deduplication": dedup_stats,
        "splits": split_stats,
        "data_yaml": str(yaml_path),
    }
    (reports_dir / "dataset_audit.json").write_text(
        json.dumps(full_audit, indent=2), encoding="utf-8"
    )
    md = _format_audit_markdown(audit, dedup_stats, split_stats, cfg)
    (reports_dir / "dataset_audit.md").write_text(md, encoding="utf-8")

    print(md)
    print(f"YOLO data.yaml written to: {yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
