"""Evaluation module: mAP50, mAP50-95, P/R, per-class AP, confusion matrix, failure analysis."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools_det.train import validate_yolo26n_weights


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _load_gt_boxes_xyxy(
    label_path: Path, img_w: int, img_h: int
) -> list[tuple[int, np.ndarray]]:
    if not label_path.is_file():
        return []
    out: list[tuple[int, np.ndarray]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        out.append((cls_id, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return out


def plot_training_curves(results_csv: str | Path, out_png: str | Path) -> Path | None:
    """Plot train and validation box/cls/dfl loss plus mAP curves from results.csv."""
    csv_path = Path(results_csv)
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    loss_cols = [
        ("train/box_loss", "Train Box"),
        ("val/box_loss", "Val Box"),
        ("train/cls_loss", "Train Cls"),
        ("val/cls_loss", "Val Cls"),
        ("train/dfl_loss", "Train DFL"),
        ("val/dfl_loss", "Val DFL"),
    ]
    for col, label in loss_cols:
        if col in df.columns:
            axes[0].plot(df["epoch"], df[col], label=label)
    axes[0].set_title("Training & Validation Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    metric_cols = [
        ("metrics/mAP50(B)", "mAP@50"),
        ("metrics/mAP50-95(B)", "mAP@50-95"),
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
    ]
    for col, label in metric_cols:
        if col in df.columns:
            axes[1].plot(df["epoch"], df[col], label=label)
    axes[1].set_title("Validation Detection Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def generate_success_and_failure_grids(
    model: Any,
    test_images_dir: str | Path,
    test_labels_dir: str | Path,
    class_names: dict[int, str],
    out_dir: str | Path,
    conf_thresh: float = 0.25,
    max_samples: int = 8,
) -> dict[str, str]:
    """Save visual grids of correct detections vs. false-positive/missed-tool failure cases."""
    img_paths = sorted(Path(test_images_dir).glob("*.jpg"))
    lbl_root = Path(test_labels_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    correct_imgs: list[np.ndarray] = []
    failure_imgs: list[np.ndarray] = []

    for img_path in img_paths:
        if len(correct_imgs) >= max_samples and len(failure_imgs) >= max_samples:
            break
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_boxes = _load_gt_boxes_xyxy(lbl_root / f"{img_path.stem}.txt", w, h)
        pred_res = model.predict(source=im, imgsz=640, conf=conf_thresh, verbose=False)[0]
        preds = []
        if pred_res.boxes is not None and len(pred_res.boxes) > 0:
            for xyxy, cls_t, conf_t in zip(
                pred_res.boxes.xyxy.cpu().numpy(),
                pred_res.boxes.cls.cpu().numpy(),
                pred_res.boxes.conf.cpu().numpy(),
            ):
                preds.append((int(cls_t), float(conf_t), xyxy))

        # Match predictions to GT boxes at IoU >= 0.5
        matched_gt = set()
        fp_count = 0
        for p_cls, _conf, p_box in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, (g_cls, g_box) in enumerate(gt_boxes):
                if gi in matched_gt or g_cls != p_cls:
                    continue
                iou = _box_iou_xyxy(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_iou >= 0.5 and best_idx >= 0:
                matched_gt.add(best_idx)
            else:
                fp_count += 1

        fn_count = len(gt_boxes) - len(matched_gt)
        is_exact = fp_count == 0 and fn_count == 0 and len(gt_boxes) > 0

        vis = pred_res.plot()
        if not is_exact:
            # Draw GT boxes in cyan dashed/thin outline for failure inspection
            for g_cls, g_box in gt_boxes:
                x1, y1, x2, y2 = (int(round(v)) for v in g_box)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(
                    vis,
                    f"GT:{class_names.get(g_cls, str(g_cls))}",
                    (x1, max(16, y2 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2,
                )
            cv2.putText(
                vis,
                f"FP={fp_count} FN={fn_count}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
            if len(failure_imgs) < max_samples:
                failure_imgs.append(cv2.resize(vis, (480, 480)))
        else:
            if len(correct_imgs) < max_samples:
                correct_imgs.append(cv2.resize(vis, (480, 480)))

    saved: dict[str, str] = {}
    for label, frames in (("correct_detections", correct_imgs), ("failure_cases", failure_imgs)):
        if not frames:
            continue
        cols = min(4, len(frames))
        rows = (len(frames) + cols - 1) // cols
        blank = np.zeros((480, 480, 3), dtype=np.uint8)
        grid_rows = []
        for r in range(rows):
            row_items = [
                frames[r * cols + c] if (r * cols + c) < len(frames) else blank
                for c in range(cols)
            ]
            grid_rows.append(np.hstack(row_items))
        grid = np.vstack(grid_rows)
        out_path = out_root / f"{label}.jpg"
        cv2.imwrite(str(out_path), grid)
        saved[label] = str(out_path)
    return saved


def evaluate_yolo26n(
    weights_path: str | Path,
    data_yaml: str | Path,
    reports_dir: str | Path = "reports",
    device: str | int = 0,
    split: str = "test",
) -> dict[str, Any]:
    """Run full YOLO26n evaluation on the held-out test split and save plots/metrics."""
    from ultralytics import YOLO

    validated = validate_yolo26n_weights(weights_path)
    model = YOLO(validated)

    reports_root = Path(reports_dir).resolve()
    reports_root.mkdir(parents=True, exist_ok=True)
    eval_run_dir = reports_root / "eval_run"

    metrics = model.val(
        data=str(Path(data_yaml).resolve()),
        split=split,
        imgsz=640,
        device=device,
        plots=True,
        project=str(reports_root),
        name="eval_run",
        exist_ok=True,
    )

    class_names = {int(k): str(v) for k, v in model.names.items()}
    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}
    ap_indices = getattr(metrics.box, "ap_class_index", [])
    maps_arr = getattr(metrics.box, "maps", [])
    ap50_arr = getattr(metrics.box, "ap50", [])

    for pos, cls_idx in enumerate(ap_indices):
        cname = class_names.get(int(cls_idx), str(cls_idx))
        if pos < len(ap50_arr):
            per_class_ap50[cname] = round(float(ap50_arr[pos]), 4)
        if pos < len(maps_arr):
            per_class_ap50_95[cname] = round(float(maps_arr[pos]), 4)

    speed = getattr(metrics, "speed", {}) or {}
    infer_ms = float(speed.get("inference", 0.0))
    total_ms = (
        float(speed.get("preprocess", 0.0))
        + infer_ms
        + float(speed.get("postprocess", 0.0))
    )

    # Copy key Ultralytics evaluation plots (.png or .svg) directly into reports_dir
    copied_plots: dict[str, str] = {}
    for stem in (
        "confusion_matrix",
        "confusion_matrix_normalized",
        "BoxPR_curve",
        "PR_curve",
        "BoxF1_curve",
        "F1_curve",
        "BoxP_curve",
        "BoxR_curve",
    ):
        for ext in (".png", ".svg"):
            src = eval_run_dir / f"{stem}{ext}"
            if src.is_file():
                dst = reports_root / src.name
                shutil.copy2(src, dst)
                copied_plots[src.name] = str(dst)

    # Copy / plot training curves if run results.csv sits next to weights
    weights_parent = Path(validated).resolve().parents[1]
    loss_plot = plot_training_curves(
        weights_parent / "results.csv", reports_root / "training_curves.png"
    )
    if loss_plot is not None:
        copied_plots["training_curves.png"] = str(loss_plot)

    # Resolve test images/labels directory from data.yaml parent
    ds_root = Path(data_yaml).resolve().parent
    vis_paths = generate_success_and_failure_grids(
        model=model,
        test_images_dir=ds_root / "images" / split,
        test_labels_dir=ds_root / "labels" / split,
        class_names=class_names,
        out_dir=reports_root,
    )
    copied_plots.update(vis_paths)

    summary = {
        "weights": str(validated),
        "split": split,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
        "speed_ms": {k: round(float(v), 3) for k, v in speed.items()},
        "model_fps": round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0,
        "end_to_end_fps": round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
        "artifacts": copied_plots,
    }
    (reports_root / "eval_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
