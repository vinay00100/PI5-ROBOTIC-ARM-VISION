"""Dataset download, inspection, deduplication, and 70:20:10 YOLO preparation."""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps


PARQUET_FILES = [
    "data/train-00000-of-00004.parquet",
    "data/train-00001-of-00004.parquet",
    "data/train-00002-of-00004.parquet",
    "data/train-00003-of-00004.parquet",
    "data/valid-00000-of-00001.parquet",
]


@dataclass
class SampleRecord:
    """Single validated image sample with normalized YOLO bounding boxes."""

    sample_id: str
    image_bytes: bytes
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]  # (cls_id, cx, cy, w, h)
    sha256: str = field(init=False)
    dhash: int = field(init=False)

    def __post_init__(self) -> None:
        self.sha256 = hashlib.sha256(self.image_bytes).hexdigest()
        with Image.open(io.BytesIO(self.image_bytes)) as im:
            self.dhash = compute_dhash(im)


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 128-bit horizontal+vertical difference hash (dHash)."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size + 1), Image.Resampling.BILINEAR
    )
    arr = np.asarray(gray, dtype=np.int16)
    h_diff = arr[:-1, 1:] > arr[:-1, :-1]
    v_diff = arr[1:, :-1] > arr[:-1, :-1]
    bits = 0
    for val in np.concatenate([h_diff.flatten(), v_diff.flatten()]):
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Bitwise Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def convert_xyxy_to_yolo(
    bbox: Sequence[float], img_w: int, img_h: int
) -> tuple[float, float, float, float, bool] | None:
    """Convert pixel [x1, y1, x2, y2] to normalized YOLO (cx, cy, w, h, was_clamped)."""
    if img_w <= 0 or img_h <= 0 or len(bbox) != 4:
        return None
    raw_x1, raw_y1, raw_x2, raw_y2 = (float(v) for v in bbox)
    x1 = max(0.0, min(float(img_w), raw_x1))
    y1 = max(0.0, min(float(img_h), raw_y1))
    x2 = max(0.0, min(float(img_w), raw_x2))
    y2 = max(0.0, min(float(img_h), raw_y2))
    was_clamped = (
        x1 != raw_x1 or y1 != raw_y1 or x2 != raw_x2 or y2 != raw_y2
    )
    if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
        return None

    cx = ((x1 + x2) / 2.0) / float(img_w)
    cy = ((y1 + y2) / 2.0) / float(img_h)
    bw = (x2 - x1) / float(img_w)
    bh = (y2 - y1) / float(img_h)
    return (cx, cy, bw, bh, was_clamped)


def download_hf_parquet_files(
    hf_repo: str,
    raw_dir: str | Path,
    files: Sequence[str] = PARQUET_FILES,
) -> list[Path]:
    """Download public Hugging Face Parquet shards if not already cached locally."""
    out_root = Path(raw_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for rel_path in files:
        dest = out_root / Path(rel_path).name
        if dest.is_file() and dest.stat().st_size > 0:
            downloaded.append(dest)
            continue
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{rel_path}"
        tmp_dest = dest.with_suffix(".parquet.part")
        print(f"Downloading {url} -> {dest} ...")
        urllib.request.urlretrieve(url, tmp_dest)
        tmp_dest.replace(dest)
        downloaded.append(dest)
    return downloaded


def inspect_and_load_parquet_samples(
    parquet_paths: Iterable[Path],
    excluded_classes: Sequence[str] = ("Hand", "Gun"),
) -> tuple[list[SampleRecord], list[str], dict]:
    """Load Parquet shards, verify image integrity, audit classes & annotation quality."""
    excluded = {c.strip() for c in excluded_classes}
    paths = [Path(p) for p in parquet_paths]
    if not paths:
        raise ValueError("No parquet files supplied")

    schema = pq.read_schema(paths[0])
    bbox_cols = [
        name for name in schema.names if name.endswith("_bboxes")
    ]
    raw_class_names = [name[: -len("_bboxes")] for name in bbox_cols]
    kept_classes = [c for c in raw_class_names if c not in excluded]

    raw_box_counts: Counter[str] = Counter()
    raw_image_counts: Counter[str] = Counter()
    valid_box_counts: Counter[str] = Counter()
    valid_image_counts: Counter[str] = Counter()
    corrupted_images = 0
    clamped_boxes = 0
    degenerate_boxes = 0
    empty_after_filter = 0
    total_rows = 0

    preliminary: list[tuple[str, bytes, int, int, list[tuple[str, float, float, float, float]]]] = []

    needed_cols = ["image", "image_name", *bbox_cols]
    for path in paths:
        table = pq.read_table(path, columns=needed_cols)
        rows = table.to_pylist()
        for idx, row in enumerate(rows):
            total_rows += 1
            img_obj = row.get("image") or {}
            img_bytes = img_obj.get("bytes")
            if not img_bytes:
                corrupted_images += 1
                continue
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.verify()
                with Image.open(io.BytesIO(img_bytes)) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    img_w, img_h = rgb.size
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=95)
                    clean_bytes = buf.getvalue()
            except Exception:
                corrupted_images += 1
                continue

            img_boxes: list[tuple[str, float, float, float, float]] = []
            seen_raw_classes = set()
            for cls_name in raw_class_names:
                boxes_list = row.get(f"{cls_name}_bboxes") or []
                if boxes_list:
                    seen_raw_classes.add(cls_name)
                    raw_box_counts[cls_name] += len(boxes_list)
                if cls_name in excluded:
                    continue
                for box in boxes_list:
                    conv = convert_xyxy_to_yolo(box, img_w=img_w, img_h=img_h)
                    if conv is None:
                        degenerate_boxes += 1
                        continue
                    cx, cy, bw, bh, was_clamped = conv
                    if was_clamped:
                        clamped_boxes += 1
                    img_boxes.append((cls_name, cx, cy, bw, bh))

            for cls_name in seen_raw_classes:
                raw_image_counts[cls_name] += 1

            if not img_boxes:
                empty_after_filter += 1
                continue

            sample_name = row.get("image_name") or f"{path.stem}_{idx:05d}"
            preliminary.append((str(sample_name), clean_bytes, img_w, img_h, img_boxes))

    # Keep only classes that actually have >= 1 valid annotation
    present_classes = [
        cls_name
        for cls_name in kept_classes
        if any(b[0] == cls_name for item in preliminary for b in item[4])
    ]
    cls_to_id = {name: i for i, name in enumerate(present_classes)}

    samples: list[SampleRecord] = []
    for sample_name, clean_bytes, img_w, img_h, raw_boxes in preliminary:
        mapped = [
            (cls_to_id[cname], cx, cy, bw, bh) for (cname, cx, cy, bw, bh) in raw_boxes
        ]
        for cname, *_ in raw_boxes:
            valid_box_counts[cname] += 1
        for cname in {b[0] for b in raw_boxes}:
            valid_image_counts[cname] += 1
        samples.append(
            SampleRecord(
                sample_id=sample_name,
                image_bytes=clean_bytes,
                width=img_w,
                height=img_h,
                boxes=mapped,
            )
        )

    audit = {
        "total_parquet_rows": total_rows,
        "corrupted_images": corrupted_images,
        "empty_after_class_filter": empty_after_filter,
        "clamped_boxes": clamped_boxes,
        "degenerate_boxes_dropped": degenerate_boxes,
        "raw_classes": raw_class_names,
        "excluded_classes": sorted(excluded),
        "active_classes": present_classes,
        "raw_image_counts": dict(raw_image_counts),
        "raw_box_counts": dict(raw_box_counts),
        "valid_image_counts_pre_dedup": dict(valid_image_counts),
        "valid_box_counts_pre_dedup": dict(valid_box_counts),
    }
    return samples, present_classes, audit


def deduplicate_samples(
    samples: Sequence[SampleRecord],
    hamming_threshold: int = 4,
) -> tuple[list[SampleRecord], dict[str, int]]:
    """Remove exact SHA-256 and perceptual dHash duplicates to prevent split leakage."""
    seen_sha: set[str] = set()
    kept: list[SampleRecord] = []
    # Bucket dHashes by top 16 bits or exact scan (7.5k items * 1 xor is <25ms in Python)
    kept_hashes: list[int] = []
    exact_dups = 0
    near_dups = 0

    for sample in samples:
        if sample.sha256 in seen_sha:
            exact_dups += 1
            continue
        is_near = False
        if hamming_threshold >= 0:
            for prev_h in kept_hashes:
                if hamming_distance(sample.dhash, prev_h) <= hamming_threshold:
                    is_near = True
                    break
        if is_near:
            near_dups += 1
            continue
        seen_sha.add(sample.sha256)
        kept_hashes.append(sample.dhash)
        kept.append(sample)

    return kept, {
        "input_samples": len(samples),
        "kept_unique_samples": len(kept),
        "exact_duplicates": exact_dups,
        "near_duplicates": near_dups,
    }


def split_samples(
    samples: Sequence[SampleRecord],
    ratios: tuple[float, float, float] = (0.70, 0.20, 0.10),
    seed: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Stratified 70:20:10 split grouped by each image's rarest class."""
    r_train, r_val, r_test = ratios
    if abs((r_train + r_val + r_test) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    class_freq: Counter[int] = Counter()
    for s in samples:
        for b in s.boxes:
            class_freq[b[0]] += 1

    buckets: dict[int, list[SampleRecord]] = defaultdict(list)
    for s in samples:
        rarest_cls = min((b[0] for b in s.boxes), key=lambda c: class_freq[c])
        buckets[rarest_cls].append(s)

    rng = random.Random(seed)
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}

    for cls_id in sorted(buckets.keys()):
        items = list(buckets[cls_id])
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * r_train))
        n_val = int(round(n * r_val))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        elif n == 2:
            n_train, n_val = 1, 1
        else:
            n_train, n_val = 1, 0
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    for split_list in splits.values():
        rng.shuffle(split_list)
    return splits


def build_yolo_dataset(
    splits: dict[str, list[SampleRecord]],
    class_names: Sequence[str],
    out_dir: str | Path,
) -> Path:
    """Write Ultralytics YOLO directory layout (`images/`, `labels/`, `data.yaml`)."""
    root = Path(out_dir).resolve()
    for split_name, items in splits.items():
        img_dir = root / "images" / split_name
        lbl_dir = root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx, sample in enumerate(items):
            stem = f"{split_name}_{idx:05d}_{sample.sha256[:8]}"
            (img_dir / f"{stem}.jpg").write_bytes(sample.image_bytes)
            lines = [
                f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for (cls_id, cx, cy, bw, bh) in sample.boxes
            ]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_lines = [
        f"path: {root}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        yaml_lines.append(f"  {idx}: {name}")

    yaml_path = root / "data.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path


def compute_split_class_stats(
    splits: dict[str, list[SampleRecord]],
    class_names: Sequence[str],
) -> dict:
    """Compute per-split image/box counts and class imbalance ratios."""
    per_split: dict[str, dict] = {}
    total_boxes: Counter[str] = Counter()
    total_images: Counter[str] = Counter()

    for split_name, items in splits.items():
        img_counts: Counter[str] = Counter()
        box_counts: Counter[str] = Counter()
        for sample in items:
            seen = set()
            for cls_id, *_ in sample.boxes:
                cname = class_names[cls_id]
                box_counts[cname] += 1
                total_boxes[cname] += 1
                seen.add(cname)
            for cname in seen:
                img_counts[cname] += 1
                total_images[cname] += 1
        per_split[split_name] = {
            "num_images": len(items),
            "images_per_class": dict(img_counts),
            "boxes_per_class": dict(box_counts),
        }

    nonzero_boxes = [v for v in total_boxes.values() if v > 0]
    imbalance_ratio = (
        float(max(nonzero_boxes) / min(nonzero_boxes)) if nonzero_boxes else 0.0
    )
    return {
        "per_split": per_split,
        "total_images_per_class": dict(total_images),
        "total_boxes_per_class": dict(total_boxes),
        "box_imbalance_max_min_ratio": round(imbalance_ratio, 2),
    }


def _apply_motion_blur(img_bgr: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply directional linear motion blur to simulate moving-tool webcam frames."""
    import cv2

    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, mat, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img_bgr, -1, kernel)


def build_pliers_only_dataset(
    src_dir: str | Path,
    out_dir: str | Path,
    plier_class_names: Sequence[str] = (
        "Pliers",
        "Needle-nose pliers",
        "Cutting pliers",
    ),
    motion_blur_ratio: float = 0.30,
    negative_ratio: float = 0.35,
    seed: int = 42,
) -> Path:
    """Create a 1-class ('Pliers') YOLO dataset with hard negatives & motion-blur train copies."""
    import shutil
    import cv2
    import yaml

    src_root = Path(src_dir).resolve()
    out_root = Path(out_dir).resolve()
    meta = yaml.safe_load((src_root / "data.yaml").read_text(encoding="utf-8"))
    raw_names = meta["names"]
    name_map = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )
    plier_set = {c.lower() for c in plier_class_names}
    plier_ids = {cid for cid, cname in name_map.items() if cname.lower() in plier_set}

    rng = random.Random(seed)
    stats: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        dst_img_dir = out_root / "images" / split
        dst_lbl_dir = out_root / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        positives: list[tuple[Path, list[str]]] = []
        negatives: list[Path] = []

        for img_path in sorted(src_img_dir.glob("*.jpg")):
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            kept_lines: list[str] = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5 and int(parts[0]) in plier_ids:
                        kept_lines.append("0 " + " ".join(parts[1:]))
            if kept_lines:
                positives.append((img_path, kept_lines))
            else:
                negatives.append(img_path)

        blur_count = 0
        for img_path, lines in positives:
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            (dst_lbl_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            if split == "train" and rng.random() < motion_blur_ratio:
                im = cv2.imread(str(img_path))
                if im is not None:
                    blurred = _apply_motion_blur(
                        im,
                        ksize=rng.choice([7, 9, 11, 13]),
                        angle_deg=rng.uniform(0.0, 180.0),
                    )
                    blur_stem = f"{img_path.stem}_blur"
                    cv2.imwrite(str(dst_img_dir / f"{blur_stem}.jpg"), blurred)
                    (dst_lbl_dir / f"{blur_stem}.txt").write_text(
                        "\n".join(lines) + "\n", encoding="utf-8"
                    )
                    blur_count += 1

        rng.shuffle(negatives)
        max_neg = int(round(len(positives) * negative_ratio))
        chosen_negs = negatives[:max_neg]
        for neg_path in chosen_negs:
            shutil.copy2(neg_path, dst_img_dir / neg_path.name)
            (dst_lbl_dir / f"{neg_path.stem}.txt").write_text("", encoding="utf-8")

        stats[split] = {
            "positives": len(positives),
            "motion_blurred": blur_count,
            "hard_negatives": len(chosen_negs),
        }

    yaml_text = "\n".join(
        [
            f"path: {out_root}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "nc: 1",
            "names:",
            "  0: Pliers",
        ]
    ) + "\n"
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    (out_root / "pliers_prep_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return yaml_path


def merge_webcam_samples(
    samples: Sequence[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]],
    dataset_dir: str | Path,
    val_fraction: float = 0.20,
    train_repeat: int = 8,
    seed: int = 42,
    contiguous_split: bool = True,
) -> dict[str, int]:
    """Split labeled clip/webcam frames into train/val and merge into an existing YOLO dataset.

    When `contiguous_split=True` (default), frames from one sequential clip are split by
    contiguous temporal block so neighboring frames never leak across train and validation.
    """
    import cv2

    if not samples:
        raise ValueError("No webcam samples supplied")
    root = Path(dataset_dir).resolve()
    items = list(samples)
    if not contiguous_split:
        rng = random.Random(seed)
        rng.shuffle(items)

    n_val = max(1, int(round(len(items) * val_fraction))) if len(items) >= 5 else 0
    if contiguous_split and n_val > 0:
        train_items = items[:-n_val]
        val_items = items[-n_val:]
    else:
        val_items = items[:n_val]
        train_items = items[n_val:]

    def _write_pair(split: str, name: str, img_bgr: np.ndarray, boxes: list[tuple[int, float, float, float, float]]) -> None:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_dir / f"{name}.jpg"), img_bgr)
        txt = "\n".join(
            f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for (cid, cx, cy, bw, bh) in boxes
        )
        (lbl_dir / f"{name}.txt").write_text((txt + "\n") if txt else "", encoding="utf-8")

    for idx, (img_bgr, boxes) in enumerate(val_items):
        _write_pair("val", f"webcam_val_{idx:04d}", img_bgr, boxes)

    repeats = max(1, int(train_repeat))
    for idx, (img_bgr, boxes) in enumerate(train_items):
        for r in range(repeats):
            _write_pair("train", f"webcam_tr_{idx:04d}_r{r}", img_bgr, boxes)

    return {
        "train_unique": len(train_items),
        "val_unique": len(val_items),
        "train_written": len(train_items) * repeats,
    }


def synthesize_cutout_samples(
    cutout_rgba: np.ndarray,
    bg_paths: Sequence[Path],
    dataset_dir: str | Path,
    num_train: int = 600,
    num_val: int = 100,
    seed: int = 42,
    prefix: str = "synth",
) -> dict[str, int]:
    """Composite a real-tool RGBA cutout across 360-deg rotations, scales, motion blur, and backgrounds."""
    import cv2

    if cutout_rgba.ndim != 3 or cutout_rgba.shape[2] != 4:
        raise ValueError("cutout_rgba must be an HxWx4 RGBA/BGRA array")
    bgs = [Path(p) for p in bg_paths]
    if not bgs:
        raise ValueError("Need at least one background image path")

    rng = random.Random(seed)
    root = Path(dataset_dir).resolve()
    ch, cw = cutout_rgba.shape[:2]

    def _render_one(bg_bgr: np.ndarray, apply_blur_and_occlude: bool) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
        canvas = cv2.resize(bg_bgr, (640, 640))
        angle = rng.uniform(0.0, 360.0)
        scale = rng.uniform(0.85, 3.2)

        diag = int(np.ceil(np.hypot(cw, ch) * scale)) + 12
        pad_rgba = np.zeros((diag, diag, 4), dtype=np.uint8)
        ox = (diag - cw) // 2
        oy = (diag - ch) // 2
        pad_rgba[oy : oy + ch, ox : ox + cw] = cutout_rgba

        mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, scale)
        warped = cv2.warpAffine(pad_rgba, mat, (diag, diag), flags=cv2.INTER_LINEAR)

        # Jitter tool brightness/contrast (including low-light dark conditions)
        rgb = warped[:, :, :3].astype(np.float32)
        alpha_u8 = warped[:, :, 3]
        dark_scale = rng.uniform(0.35, 1.35)
        rgb = np.clip(rgb * dark_scale + rng.uniform(-18, 18), 0, 255).astype(
            np.uint8
        )
        if apply_blur_and_occlude and dark_scale < 0.70:
            canvas = np.clip(canvas.astype(np.float32) * dark_scale, 0, 255).astype(
                np.uint8
            )

        # Optional directional motion blur on the moving tool
        if apply_blur_and_occlude and rng.random() < 0.50:
            k = rng.choice([5, 7, 9, 11, 13])
            blur_ang = rng.uniform(0.0, 180.0)
            rgb = _apply_motion_blur(rgb, ksize=k, angle_deg=blur_ang)
            alpha_u8 = _apply_motion_blur(alpha_u8, ksize=k, angle_deg=blur_ang)

        ys, xs = np.where(alpha_u8 > 48)
        if len(xs) == 0 or len(ys) == 0:
            return canvas, []
        tx1, tx2 = int(xs.min()), int(xs.max())
        ty1, ty2 = int(ys.min()), int(ys.max())
        sub_rgb = rgb[ty1 : ty2 + 1, tx1 : tx2 + 1]
        sub_alpha = alpha_u8[ty1 : ty2 + 1, tx1 : tx2 + 1]
        sh, sw = sub_rgb.shape[:2]
        if sw >= 620 or sh >= 620 or sw < 12 or sh < 12:
            return canvas, []

        px = rng.randint(10, 630 - sw)
        py = rng.randint(10, 630 - sh)

        # Simulate hand/finger gripping lower handle portion (~35% of frames)
        eff_alpha = sub_alpha.copy()
        if apply_blur_and_occlude and rng.random() < 0.35:
            occ_w = rng.randint(max(8, sw // 4), max(12, sw // 2))
            occ_h = rng.randint(max(8, sh // 5), max(12, sh // 3))
            ox0 = rng.randint(0, max(0, sw - occ_w))
            oy0 = rng.randint(max(0, sh // 2), max(0, sh - occ_h))
            hand_color = np.array(
                [rng.randint(80, 150), rng.randint(105, 175), rng.randint(135, 210)],
                dtype=np.uint8,
            )
            sub_rgb[oy0 : oy0 + occ_h, ox0 : ox0 + occ_w] = hand_color
            eff_alpha[oy0 : oy0 + occ_h, ox0 : ox0 + occ_w] = 255

        a = eff_alpha.astype(np.float32)[..., None] / 255.0
        patch = canvas[py : py + sh, px : px + sw].astype(np.float32)
        canvas[py : py + sh, px : px + sw] = np.clip(
            sub_rgb.astype(np.float32) * a + patch * (1.0 - a), 0, 255
        ).astype(np.uint8)

        # Compute exact bounding box over remaining non-occluded tool mask
        wys, wxs = np.where(sub_alpha > 64)
        if len(wxs) == 0:
            return canvas, []
        bx1 = (px + int(wxs.min())) / 640.0
        by1 = (py + int(wys.min())) / 640.0
        bx2 = (px + int(wxs.max()) + 1) / 640.0
        by2 = (py + int(wys.max()) + 1) / 640.0
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        bw = max(0.01, bx2 - bx1)
        bh = max(0.01, by2 - by1)
        return canvas, [(0, cx, cy, bw, bh)]

    counts: dict[str, int] = {}
    for split, target in (("train", num_train), ("val", num_val)):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        attempts = 0
        while written < target and attempts < target * 4:
            attempts += 1
            bg = cv2.imread(str(rng.choice(bgs)))
            if bg is None:
                continue
            out_im, boxes = _render_one(bg, apply_blur_and_occlude=(split == "train"))
            if not boxes:
                continue
            stem = f"{prefix}_{split}_{written:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), out_im)
            txt = "\n".join(
                f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for (cid, cx, cy, bw, bh) in boxes
            )
            (lbl_dir / f"{stem}.txt").write_text(txt + "\n", encoding="utf-8")
            written += 1
        counts[f"{split}_synthesized"] = written
    return counts
