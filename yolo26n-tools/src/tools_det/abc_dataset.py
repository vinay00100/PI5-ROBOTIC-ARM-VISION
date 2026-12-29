"""Download and convert ABC-iRobotics/Hand_Tools (MIT) into single-class Pliers YOLO format."""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq

from tools_det.dataset import convert_xyxy_to_yolo

HF_BASE = "https://huggingface.co/datasets/ABC-iRobotics/Hand_Tools/resolve/main"
DEFAULT_CAPTURE_DIRS = tuple(f"{i:04d}" for i in range(10))


def abc_row_to_yolo_boxes(
    object_names: Sequence[str] | None,
    boxes_xywh: Sequence[Sequence[float]] | None,
    img_w: int,
    img_h: int,
    target_names: tuple[str, ...] = ("pliers",),
) -> list[tuple[int, float, float, float, float]]:
    """Filter ABC-iRobotics `object_names`/`boxes_xywh` to class `0` (Pliers) YOLO tuples."""
    if not object_names or not boxes_xywh:
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    allowed = {t.strip().lower() for t in target_names}
    for name, xywh in zip(object_names, boxes_xywh):
        if str(name).strip().lower() not in allowed or len(xywh) != 4:
            continue
        x, y, bw, bh = (float(v) for v in xywh)
        conv = convert_xyxy_to_yolo((x, y, x + bw, y + bh), img_w, img_h)
        if conv is None:
            continue
        cx, cy, nw, nh, _ = conv
        boxes.append((0, cx, cy, nw, nh))
    return boxes


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    return dest


def integrate_abc_hand_tools(
    dataset_dir: str | Path,
    raw_dir: str | Path = "data/raw/abc_hand_tools",
    capture_dirs: Sequence[str] = DEFAULT_CAPTURE_DIRS,
    max_workers: int = 4,
) -> dict[str, int]:
    """Download ABC-iRobotics/Hand_Tools Parquet shards and append Pliers YOLO labels."""
    ds_root = Path(dataset_dir)
    raw_root = Path(raw_dir)
    split_map = {"train": "train", "validation": "val", "test": "test"}

    download_jobs: list[tuple[str, str, str, Path]] = []
    for cap_id in capture_dirs:
        info_url = f"{HF_BASE}/{cap_id}/data/instance_segmentation/dataset_info.json"
        info_path = raw_root / cap_id / "dataset_info.json"
        _download_file(info_url, info_path)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for hf_split, shards in info.get("shards", {}).items():
            yolo_split = split_map.get(hf_split)
            if yolo_split is None:
                continue
            for shard_name in shards:
                url = f"{HF_BASE}/{cap_id}/data/instance_segmentation/{shard_name}"
                dest = raw_root / cap_id / shard_name
                download_jobs.append((cap_id, yolo_split, url, dest))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_file, url, dest) for _, _, url, dest in download_jobs]
        for fut in futures:
            fut.result()

    counts = {"train": 0, "val": 0, "test": 0, "pliers_boxes": 0}
    row_counter: dict[tuple[str, str], int] = {}

    for cap_id, yolo_split, _, shard_path in download_jobs:
        img_dir = ds_root / "images" / yolo_split
        lbl_dir = ds_root / "labels" / yolo_split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        tbl = pq.read_table(
            shard_path,
            columns=["image", "width", "height", "object_names", "boxes_xywh"],
        )
        images = tbl["image"].to_pylist()
        widths = tbl["width"].to_pylist()
        heights = tbl["height"].to_pylist()
        names_col = tbl["object_names"].to_pylist()
        boxes_col = tbl["boxes_xywh"].to_pylist()

        for img_obj, w, h, obj_names, boxes_xywh in zip(
            images, widths, heights, names_col, boxes_col
        ):
            idx = row_counter.get((cap_id, yolo_split), 0)
            row_counter[(cap_id, yolo_split)] = idx + 1

            raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            if not raw_bytes:
                continue
            stem = f"abc_{cap_id}_{yolo_split}_{idx:04d}"
            (img_dir / f"{stem}.jpg").write_bytes(raw_bytes)
            yolo_boxes = abc_row_to_yolo_boxes(obj_names, boxes_xywh, int(w), int(h))
            lbl_lines = [
                f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for cid, cx, cy, bw, bh in yolo_boxes
            ]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
            counts[yolo_split] += 1
            counts["pliers_boxes"] += len(yolo_boxes)

    for cache_file in (ds_root / "labels").glob("*.cache"):
        cache_file.unlink()

    return counts
