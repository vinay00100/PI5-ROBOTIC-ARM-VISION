"""Tests for dataset inspection, bbox validation, deduplication, and 70:20:10 splitting."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tools_det.dataset import (
    SampleRecord,
    build_yolo_dataset,
    compute_dhash,
    convert_xyxy_to_yolo,
    deduplicate_samples,
    hamming_distance,
    split_samples,
)


def _png_bytes(color: tuple[int, int, int], stripe: bool = False) -> bytes:
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    if stripe:
        arr[:, :32] = (255 - color[0], color[1], color[2])
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_convert_xyxy_to_yolo_clamps_and_rejects_degenerate_boxes() -> None:
    # Bbox slightly past right/bottom edge (like 641 on 640px image) gets clamped cleanly
    cx, cy, w, h, clamped = convert_xyxy_to_yolo(
        [100, 200, 645, 400], img_w=640, img_h=640
    )
    assert clamped is True
    assert cx == pytest.approx((100 + 640) / 2.0 / 640.0, abs=1e-5)
    assert cy == pytest.approx(300.0 / 640.0, abs=1e-5)
    assert w == pytest.approx(540.0 / 640.0, abs=1e-5)
    assert h == pytest.approx(200.0 / 640.0, abs=1e-5)

    # Zero-area / inverted box returns None
    assert convert_xyxy_to_yolo([300, 200, 300, 400], img_w=640, img_h=640) is None
    assert convert_xyxy_to_yolo([400, 200, 300, 400], img_w=640, img_h=640) is None


def test_deduplicate_removes_exact_and_near_duplicates() -> None:
    img_a = _png_bytes((20, 120, 210), stripe=True)
    img_a_dup = _png_bytes((22, 120, 210), stripe=True)
    # Distinct diagonal + checkerboard pattern
    arr_b = np.zeros((64, 64, 3), dtype=np.uint8)
    for r in range(64):
        for c in range(64):
            arr_b[r, c] = (240, 240, 240) if ((r // 8 + c // 8) % 2 == 0) else (10, 10, 10)
    buf_b = io.BytesIO()
    Image.fromarray(arr_b).save(buf_b, format="PNG")
    img_b = buf_b.getvalue()

    samples = [
        SampleRecord("a1", img_a, 64, 64, [(0, 0.5, 0.5, 0.4, 0.4)]),
        SampleRecord("a2", img_a_dup, 64, 64, [(0, 0.5, 0.5, 0.4, 0.4)]),
        SampleRecord("b1", img_b, 64, 64, [(1, 0.5, 0.5, 0.5, 0.3)]),
    ]
    kept, stats = deduplicate_samples(samples, hamming_threshold=4)

    assert len(kept) == 2
    assert stats["exact_duplicates"] + stats["near_duplicates"] == 1


def test_split_samples_respects_70_20_10_without_leakage(tmp_path: Path) -> None:
    samples = []
    for idx in range(40):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[(idx * 7) % 48 : ((idx * 7) % 48) + 12, (idx * 11) % 48 : ((idx * 11) % 48) + 12] = 255
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        cls_id = idx % 4
        samples.append(SampleRecord(f"img_{idx}", buf.getvalue(), 64, 64, [(cls_id, 0.5, 0.5, 0.3, 0.3)]))

    splits = split_samples(samples, ratios=(0.70, 0.20, 0.10), seed=42)
    assert len(splits["train"]) == 28
    assert len(splits["val"]) == 8
    assert len(splits["test"]) == 4

    # Verify disjoint hashes across splits
    split_hashes = {
        name: {s.sha256 for s in items} for name, items in splits.items()
    }
    assert split_hashes["train"].isdisjoint(split_hashes["val"])
    assert split_hashes["train"].isdisjoint(split_hashes["test"])
    assert split_hashes["val"].isdisjoint(split_hashes["test"])

    yaml_path = build_yolo_dataset(
        splits=splits,
        class_names=["Pliers", "Screwdriver", "Wrench", "Hammer"],
        out_dir=tmp_path / "yolo_ds",
    )
    assert yaml_path.is_file()
    assert len(list((tmp_path / "yolo_ds" / "images" / "train").glob("*.jpg"))) == 28
    assert len(list((tmp_path / "yolo_ds" / "labels" / "test").glob("*.txt"))) == 4


def test_dhash_distance_is_zero_for_identical_images() -> None:
    im = Image.fromarray(np.arange(64 * 64, dtype=np.uint8).reshape(64, 64))
    h = compute_dhash(im)
    assert hamming_distance(h, h) == 0


def test_build_pliers_only_dataset_remaps_and_adds_negatives(tmp_path: Path) -> None:
    from tools_det.dataset import build_pliers_only_dataset

    # Create a tiny source YOLO dataset with classes 0:Hammer, 1:Pliers, 2:Needle-nose pliers
    src = tmp_path / "src_yolo"
    for split in ("train", "val", "test"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        img_arr = np.full((64, 64, 3), 180, dtype=np.uint8)
        Image.fromarray(img_arr).save(src / "images" / split / f"{split}_p.jpg")
        (src / "labels" / split / f"{split}_p.txt").write_text("2 0.5 0.5 0.3 0.4\n")
        Image.fromarray(img_arr).save(src / "images" / split / f"{split}_neg.jpg")
        (src / "labels" / split / f"{split}_neg.txt").write_text("0 0.5 0.5 0.3 0.4\n")

    (src / "data.yaml").write_text(
        "names:\n  0: Hammer\n  1: Pliers\n  2: Needle-nose pliers\n",
        encoding="utf-8",
    )

    out_yaml = build_pliers_only_dataset(
        src_dir=src,
        out_dir=tmp_path / "pliers_yolo",
        plier_class_names=("Pliers", "Needle-nose pliers"),
        motion_blur_ratio=1.0,
        negative_ratio=1.0,
        seed=42,
    )
    assert out_yaml.is_file()
    # Train has original plier + motion-blurred copy + negative sample = 3 images
    train_imgs = list((tmp_path / "pliers_yolo" / "images" / "train").glob("*.jpg"))
    assert len(train_imgs) == 3
    # Plier label must be remapped to class 0, negative label must be empty
    assert (tmp_path / "pliers_yolo" / "labels" / "train" / "train_p.txt").read_text().startswith("0 ")
    assert (tmp_path / "pliers_yolo" / "labels" / "train" / "train_neg.txt").read_text().strip() == ""


def test_merge_webcam_samples_writes_repeated_train_and_val_splits(tmp_path: Path) -> None:
    from tools_det.dataset import merge_webcam_samples

    ds_dir = tmp_path / "pliers_yolo"
    for s in ("train", "val"):
        (ds_dir / "images" / s).mkdir(parents=True)
        (ds_dir / "labels" / s).mkdir(parents=True)

    items = []
    for i in range(10):
        arr = np.full((100, 100, 3), 100 + i * 10, dtype=np.uint8)
        items.append((arr, [(0, 0.5, 0.5, 0.3, 0.4)] if i < 8 else []))

    counts = merge_webcam_samples(items, dataset_dir=ds_dir, train_repeat=3, seed=42)

    assert counts["train_unique"] == 8
    assert counts["val_unique"] == 2
    assert len(list((ds_dir / "images" / "train").glob("webcam_*.jpg"))) == 24
    assert len(list((ds_dir / "images" / "val").glob("webcam_*.jpg"))) == 2


def test_synthesize_cutout_samples_produces_valid_rotated_bboxes(tmp_path: Path) -> None:
    from tools_det.dataset import synthesize_cutout_samples

    cutout = np.zeros((60, 30, 4), dtype=np.uint8)
    cutout[10:50, 8:22, :3] = (40, 120, 40)
    cutout[10:50, 8:22, 3] = 255

    bg_dir = tmp_path / "bgs"
    bg_dir.mkdir()
    for i in range(3):
        Image.fromarray(np.full((480, 640, 3), 180 - i * 20, dtype=np.uint8)).save(
            bg_dir / f"bg_{i}.jpg"
        )

    out_ds = tmp_path / "out_ds"
    stats = synthesize_cutout_samples(
        cutout_rgba=cutout,
        bg_paths=sorted(bg_dir.glob("*.jpg")),
        dataset_dir=out_ds,
        num_train=6,
        num_val=2,
        seed=42,
    )
    assert stats["train_synthesized"] == 6
    assert stats["val_synthesized"] == 2
    lbl_files = list((out_ds / "labels" / "train").glob("synth_*.txt"))
    assert len(lbl_files) == 6
    for lf in lbl_files:
        parts = lf.read_text(encoding="utf-8").strip().split()
        assert len(parts) == 5
        assert parts[0] == "0"
        vals = [float(v) for v in parts[1:]]
        assert all(0.0 < v < 1.0 for v in vals)
