# Custom Tool Detection & Edge Deployment (YOLO26n)

End-to-end object detection pipeline using **YOLO26n** (`121` fused layers, `2.39M` params, `5.4` GFLOPs) for real-time hand-tool and `Pliers` detection, fine-tuning, evaluation, and Raspberry Pi 5 edge deployment.

Full metrics, curves, and error analysis are in [reports/RESULTS_REPORT.md](reports/RESULTS_REPORT.md).

## Key ML & CS Components
- **Dataset Hygiene & Leakage Prevention (`src/tools_det/dataset.py`):** Exact **SHA-256** and **128-bit perceptual dHash** (`Hamming <= 8`) deduplication before stratified `70:20:10` splitting; out-of-bounds box clamping and non-tool class filtering.
- **Multi-Dataset Specialization (`abc_dataset.py`, `prepare_pliers_dataset.py`):** Integrates [`akameswa/tool-safety-dataset`](https://huggingface.co/datasets/akameswa/tool-safety-dataset) (MIT) and [`ABC-iRobotics/Hand_Tools`](https://huggingface.co/datasets/) (MIT), plus 360° rotation, motion-blur, and hard-negative augmentation for `Pliers`.
- **Self-Annotation & Active Fine-Tuning (`self_annotate.py`):** Extracts sharp, temporally diverse frames (Laplacian variance + temporal buckets), auto-labels with **TTA** and dark-frame fallback, writes a visual review manifest, and gates weight promotion against a holdout set.
- **Low-Latency Edge Runtime (`ort_infer.py`, `infer.py`, `stream.py`):** Zero-Ultralytics inference supporting **ONNX Runtime**, **NCNN**, and **OpenCV DNN** fallback; IoU-matched `BoxSmoother`; strided-luma `enhance_dark_frame` (gamma LUT + CLAHE); latest-frame threaded MJPEG reader.

## Benchmark Summary (`640x640`)

| Model | mAP@50 | mAP@50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| `yolo26n_tools_best` (15 classes) | **0.9846** | **0.7824** | 0.9798 | 0.9619 |
| `yolo26n_pliers_best` (`Pliers`) | **0.9856** | **0.6946** | 0.9814 | 0.9618 |
| `yolo26n_pliers_real_best` (`Pliers`, real-world) | **0.9830** | **0.7170** | 0.9664 | 0.9745 |

## Pipeline Usage

1. **Install dependencies**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
2. **Download, deduplicate, and split (70:20:10)**
   ```bash
   .venv/bin/python scripts/prepare_dataset.py
   ```
3. **Train YOLO26n on GPU**
   ```bash
   .venv/bin/python scripts/train_yolo26n.py
   ```
4. **Evaluate on held-out test split**
   ```bash
   .venv/bin/python scripts/evaluate_yolo26n.py
   ```
5. **Export to ONNX & NCNN and benchmark separated latency**
   ```bash
   .venv/bin/python scripts/export_and_benchmark.py
   ```
6. **Self-annotate live video & fine-tune**
   ```bash
   .venv/bin/python scripts/record_self_annotate_finetune.py --help
   ```
7. **Run inference or stream**
   ```bash
   .venv/bin/python scripts/detect_tools.py --source path/to/image_or_video --weights weights/yolo26n_pliers_real_best.pt --save out.jpg
   .venv/bin/python scripts/watch_pi_stream.py --url http://<PI_IP>:8090/video_feed
   ```

> Trained weights (`*.pt`, `*.onnx`, `*_ncnn_model/`), datasets (`data/`), training runs (`runs/`), and ARM wheels (`pi_wheels/`) are gitignored.
