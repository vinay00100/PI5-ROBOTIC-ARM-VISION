"""Training wrapper strictly enforcing YOLO26n object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def validate_yolo26n_weights(weights: str | Path) -> str:
    """Ensure only COCO-pretrained or fine-tuned YOLO26n detection weights are used."""
    raw = str(weights)
    lower = Path(raw).name.lower()
    forbidden_tokens = (
        "yolo11",
        "yolov8",
        "yolov9",
        "yolov10",
        "yolo12",
        "yolo26s",
        "yolo26m",
        "yolo26l",
        "yolo26x",
        "-seg",
        "-pose",
        "-obb",
        "-cls",
    )
    if any(tok in lower for tok in forbidden_tokens):
        raise ValueError(
            f"Only YOLO26n object detection is permitted; rejected weights '{raw}'"
        )
    if "yolo26n" not in raw.lower() and lower not in ("best.pt", "last.pt"):
        raise ValueError(
            f"Weights must be YOLO26n ('yolo26n.pt' or a trained yolo26n checkpoint), got '{raw}'"
        )
    return raw


def train_yolo26n(
    data_yaml: str | Path,
    train_cfg: dict[str, Any],
    base_weights: str = "yolo26n.pt",
    device: str | int = 0,
    seed: int = 42,
) -> Path:
    """Fine-tune COCO-pretrained YOLO26n on the prepared tools dataset."""
    from ultralytics import YOLO

    validated = validate_yolo26n_weights(base_weights)
    model = YOLO(validated)

    results = model.train(
        data=str(Path(data_yaml).resolve()),
        imgsz=int(train_cfg.get("imgsz", 640)),
        epochs=int(train_cfg.get("epochs", 100)),
        patience=int(train_cfg.get("patience", 20)),
        batch=int(train_cfg.get("batch", 16)),
        workers=int(train_cfg.get("workers", 4)),
        device=device,
        seed=seed,
        lr0=float(train_cfg.get("lr0", 0.01)),
        cos_lr=bool(train_cfg.get("cos_lr", True)),
        hsv_h=float(train_cfg.get("hsv_h", 0.015)),
        hsv_s=float(train_cfg.get("hsv_s", 0.6)),
        hsv_v=float(train_cfg.get("hsv_v", 0.4)),
        degrees=float(train_cfg.get("degrees", 15.0)),
        translate=float(train_cfg.get("translate", 0.1)),
        scale=float(train_cfg.get("scale", 0.4)),
        perspective=float(train_cfg.get("perspective", 0.0)),
        fliplr=float(train_cfg.get("fliplr", 0.5)),
        flipud=float(train_cfg.get("flipud", 0.2)),
        mosaic=float(train_cfg.get("mosaic", 1.0)),
        mixup=float(train_cfg.get("mixup", 0.0)),
        erasing=float(train_cfg.get("erasing", 0.4)),
        close_mosaic=int(train_cfg.get("close_mosaic", 10)),
        project=str(train_cfg.get("project", "runs")),
        name=str(train_cfg.get("name", "yolo26n_tools")),
        exist_ok=True,
        plots=True,
    )
    save_dir = Path(results.save_dir)
    return save_dir / "weights" / "best.pt"
