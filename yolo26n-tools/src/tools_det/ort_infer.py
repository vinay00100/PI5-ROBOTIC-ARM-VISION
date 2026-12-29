"""Lightweight standalone ONNX Runtime / NCNN / OpenCV DNN detector for Raspberry Pi 5."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from tools_det.infer import DetectionBox


class _BaseYoloDetector:
    """Shared letterbox preprocessing, NMS decoding, and separated stage timing."""

    backend_name: str = "base"

    def __init__(
        self,
        class_names: dict[int, str] | None = None,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
    ) -> None:
        self.class_names = class_names or {0: "Pliers"}
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self._canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = frame_bgr.shape[:2]
        scale = min(self.imgsz / float(w), self.imgsz / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self._canvas.fill(114)
        dx = (self.imgsz - nw) // 2
        dy = (self.imgsz - nh) // 2
        self._canvas[dy : dy + nh, dx : dx + nw] = resized
        blob = cv2.dnn.blobFromImage(
            self._canvas, scalefactor=1.0 / 255.0, swapRB=True, crop=False
        )
        return blob, scale, dx, dy

    def decode_output(
        self,
        raw_out: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        dx: int,
        dy: int,
    ) -> list[DetectionBox]:
        """Decode (1, 4+nc, N) tensor into NMS-filtered DetectionBoxes in original pixels."""
        preds = raw_out[0] if raw_out.ndim == 3 else raw_out
        expected_cols = 4 + len(self.class_names)
        if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
            preds = preds.T  # -> (N, 4 + nc)
        elif preds.shape[1] != expected_cols and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(preds)), cls_ids]

        keep = confs >= self.conf_thresh
        if not np.any(keep):
            return []

        filtered = preds[keep]
        kept_confs = confs[keep]
        kept_cls = cls_ids[keep]

        # Convert cx, cy, w, h -> x, y, w, h in original frame pixels
        h_orig, w_orig = orig_shape[:2]
        cx = (filtered[:, 0] - dx) / scale
        cy = (filtered[:, 1] - dy) / scale
        bw = filtered[:, 2] / scale
        bh = filtered[:, 3] / scale
        x1 = np.clip(cx - 0.5 * bw, 0.0, float(w_orig))
        y1 = np.clip(cy - 0.5 * bh, 0.0, float(h_orig))
        x2 = np.clip(cx + 0.5 * bw, 0.0, float(w_orig))
        y2 = np.clip(cy + 0.5 * bh, 0.0, float(h_orig))

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, kept_confs.tolist(), self.conf_thresh, self.iou_thresh
        )
        if len(indices) == 0:
            return []

        results: list[DetectionBox] = []
        for idx in np.asarray(indices).flatten():
            cid = int(kept_cls[idx])
            results.append(
                DetectionBox(
                    class_id=cid,
                    class_name=self.class_names.get(cid, str(cid)),
                    confidence=float(kept_confs[idx]),
                    xyxy=(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])),
                )
            )
        return results

    def _run_raw(self, blob: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(
        self, frame_bgr: np.ndarray
    ) -> tuple[list[DetectionBox], dict[str, float]]:
        """Run preprocessing, backend inference, and NMS postprocessing with separated timing."""
        t0 = time.perf_counter()
        blob, scale, dx, dy = self._preprocess(frame_bgr)
        t1 = time.perf_counter()
        raw_out = self._run_raw(blob)
        t2 = time.perf_counter()
        boxes = self.decode_output(raw_out, frame_bgr.shape[:2], scale, dx, dy)
        t3 = time.perf_counter()

        speed = {
            "preprocess": (t1 - t0) * 1000.0,
            "inference": (t2 - t1) * 1000.0,
            "postprocess": (t3 - t2) * 1000.0,
        }
        return boxes, speed


class OnnxYoloDetector(_BaseYoloDetector):
    """Zero-PyTorch YOLO26n ONNX detector backed by onnxruntime (or cv2.dnn fallback)."""

    def __init__(
        self,
        onnx_path: str | Path,
        class_names: dict[int, str] | None = None,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        threads: int = 2,
    ) -> None:
        super().__init__(
            class_names=class_names,
            imgsz=imgsz,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )
        self.onnx_path = str(onnx_path)
        self._session = None
        self._input_name = "images"
        self._net = None

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(threads))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = True
            opts.enable_mem_pattern = True
            # Disable thread spin-waiting to minimize Pi 5 idle/under-voltage power draw
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self._session = ort.InferenceSession(
                self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.backend_name = "onnxruntime"
        except ImportError:
            self._net = cv2.dnn.readNetFromONNX(self.onnx_path)
            self.backend_name = "cv2.dnn"

    def _run_raw(self, blob: np.ndarray) -> np.ndarray:
        if self._session is not None:
            return self._session.run(None, {self._input_name: blob})[0]
        assert self._net is not None
        self._net.setInput(blob)
        return self._net.forward()


class NcnnYoloDetector(_BaseYoloDetector):
    """Lightweight NCNN YOLO26n detector for Raspberry Pi 5 CPU inference."""

    backend_name = "ncnn"

    def __init__(
        self,
        ncnn_dir: str | Path,
        class_names: dict[int, str] | None = None,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        threads: int = 2,
        input_name: str = "in0",
        output_name: str = "out0",
    ) -> None:
        super().__init__(
            class_names=class_names,
            imgsz=imgsz,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )
        import ncnn

        model_dir = Path(ncnn_dir)
        param_path = model_dir / "model.ncnn.param"
        bin_path = model_dir / "model.ncnn.bin"
        if not param_path.is_file() or not bin_path.is_file():
            raise FileNotFoundError(
                f"Expected model.ncnn.param and model.ncnn.bin inside {model_dir}"
            )

        self._ncnn = ncnn
        self._input_name = input_name
        self._output_name = output_name
        self._net = ncnn.Net()
        self._net.opt.num_threads = max(1, int(threads))
        self._net.opt.use_vulkan_compute = False
        self._net.opt.lightmode = True
        self._net.load_param(str(param_path))
        self._net.load_model(str(bin_path))

    def _run_raw(self, blob: np.ndarray) -> np.ndarray:
        with self._net.create_extractor() as ex:
            ex.input(self._input_name, self._ncnn.Mat(blob, batch_index=0).clone())
            _, out0 = ex.extract(self._output_name)
            return np.asarray(out0.numpy(batch_index=0))


def _resolve_ncnn_dir(weights_path: Path) -> Path | None:
    if weights_path.is_dir() and (weights_path / "model.ncnn.param").is_file():
        return weights_path
    sibling = weights_path.with_name(f"{weights_path.stem}_ncnn_model")
    if sibling.is_dir() and (sibling / "model.ncnn.param").is_file():
        return sibling
    return None


def create_pi_detector(
    weights_path: str | Path,
    backend: str = "auto",
    class_names: dict[int, str] | None = None,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    threads: int = 2,
) -> _BaseYoloDetector:
    """Create NCNN or ONNX detector; `auto` prefers NCNN when available & exported."""
    mode = backend.strip().lower()
    if mode not in ("auto", "onnx", "ncnn"):
        raise ValueError(f"Unsupported backend: {backend}")

    path = Path(weights_path)
    ncnn_dir = _resolve_ncnn_dir(path)

    if mode in ("auto", "ncnn") and ncnn_dir is not None:
        try:
            return NcnnYoloDetector(
                ncnn_dir=ncnn_dir,
                class_names=class_names,
                imgsz=imgsz,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                threads=threads,
            )
        except ImportError:
            if mode == "ncnn":
                raise
    elif mode == "ncnn":
        raise FileNotFoundError(f"No NCNN model directory found for {path}")

    onnx_path = path if path.suffix == ".onnx" else path.with_suffix(".onnx")
    return OnnxYoloDetector(
        onnx_path=onnx_path,
        class_names=class_names,
        imgsz=imgsz,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        threads=threads,
    )
