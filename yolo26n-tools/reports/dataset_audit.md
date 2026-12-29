# Dataset Inspection & Preparation Report

- **Dataset:** `akameswa/tool-safety-dataset`
- **License:** MIT
- **Upstream Source:** https://universe.roboflow.com/objectdetection-w4liy/object_detection_2-j9tgq
- **Total Parquet Rows:** 7458
- **Corrupted / Unreadable Images:** 0
- **Dropped Empty After Class Filter:** 12
- **Clamped Out-of-Bounds Boxes:** 1518
- **Dropped Degenerate Boxes:** 0
- **Excluded Non-Tool Classes:** Gun, Hand

## Deduplication (Leakage Prevention)
- **Input Valid Samples:** 7446
- **Exact SHA-256 Duplicates Removed:** 2
- **Near-Duplicates (dHash) Removed:** 789
- **Unique Samples Retained:** 6655

## Split Summary (70:20:10)
- **train**: 4657 images
- **val**: 1331 images
- **test**: 667 images
- **Box Class Imbalance (max/min ratio):** 51.56x

## Per-Class Counts (After Deduplication)

| Class | Total Images | Total Boxes | Train Boxes | Val Boxes | Test Boxes |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Wrench` | 1048 | 4111 | 2887 | 855 | 369 |
| `Adjustable spanner` | 1977 | 3121 | 2205 | 636 | 280 |
| `Screwdriver` | 2922 | 7579 | 5307 | 1543 | 729 |
| `Hammer` | 2589 | 3173 | 2227 | 638 | 308 |
| `Ratchet` | 560 | 1263 | 903 | 260 | 100 |
| `Gas wrench` | 618 | 1082 | 761 | 227 | 94 |
| `Needle-nose pliers` | 1232 | 1317 | 932 | 260 | 125 |
| `Pliers` | 1205 | 1264 | 881 | 265 | 118 |
| `Cutting pliers` | 532 | 641 | 445 | 125 | 71 |
| `Tape measure` | 500 | 527 | 362 | 111 | 54 |
| `Utility knife` | 464 | 480 | 340 | 95 | 45 |
| `Calipers` | 426 | 443 | 307 | 91 | 45 |
| `Backsaw` | 189 | 189 | 135 | 34 | 20 |
| `Drill` | 152 | 152 | 104 | 32 | 16 |
| `Handsaw` | 147 | 147 | 103 | 29 | 15 |
