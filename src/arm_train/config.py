"""Configuration dataclasses and JSON loader for the pick-and-place system."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraConfig:
    """Camera capture settings."""

    device: str | int = "/dev/video2"
    width: int = 640
    height: int = 480
    fps: int = 30
    warmup_frames: int = 10
    calibration_file: str = "config/camera_intrinsics.npz"


@dataclass(frozen=True)
class DetectorConfig:
    """OpenCV segmentation and contour filtering parameters."""

    threshold_mode: str = "auto"  # "auto" (Otsu + edge/adaptive), "otsu", "adaptive"
    blur_kernel: int = 5
    adaptive_block_size: int = 35
    adaptive_c: int = 7
    morph_kernel: int = 5
    morph_open_iters: int = 1
    morph_close_iters: int = 2
    min_area_px: int = 1200
    max_area_ratio: float = 0.05
    border_margin_px: int = 0
    min_aspect_ratio: float = 1.25
    assume_dark_object: bool = True
    max_shape_distance: float = 0.35
    template_file: str = "config/tool_template.json"
    roi: tuple[int, int, int, int] | None = None  # (x, y, w, h) workspace crop


@dataclass(frozen=True)
class GraspConfig:
    """Geometric grasp point estimation parameters."""

    sample_steps: int = 40
    edge_trim_ratio: float = 0.15
    max_jaw_width_mm: float = 42.0
    min_jaw_width_mm: float = 3.0
    prefer_narrow_handle: bool = True
    angle_convention: str = "perpendicular"  # "perpendicular" or "aligned"


@dataclass(frozen=True)
class CalibrationConfig:
    """Camera-to-robot coordinate transformation settings."""

    homography_file: str = "config/homography.json"
    mm_per_pixel_fallback: float = 0.45


@dataclass(frozen=True)
class LinkLengthsConfig:
    """Physical link lengths (center-to-center in mm) for xArm UNO / 1S."""

    base_height: float = 80.0
    upper_arm: float = 120.0
    forearm: float = 110.0
    wrist_to_tip: float = 130.0


@dataclass(frozen=True)
class ServoCalibration:
    """Mapping from joint angle (degrees) to Hiwonder bus-servo pulse units (0-1000)."""

    center: int = 500
    scale: float = 1000.0 / 240.0
    min_pos: int = 100
    max_pos: int = 900


def _default_servo_calibration() -> dict[int, ServoCalibration]:
    return {
        6: ServoCalibration(center=500, scale=4.1667, min_pos=100, max_pos=900),
        5: ServoCalibration(center=500, scale=4.1667, min_pos=120, max_pos=880),
        4: ServoCalibration(center=500, scale=-4.1667, min_pos=120, max_pos=880),
        3: ServoCalibration(center=500, scale=-4.1667, min_pos=50, max_pos=950),
        2: ServoCalibration(center=500, scale=4.1667, min_pos=100, max_pos=900),
        1: ServoCalibration(center=500, scale=1.0, min_pos=150, max_pos=750),
    }


@dataclass(frozen=True)
class ArmConfig:
    """Hiwonder xArm UNO control and pick-and-place motion settings."""

    backend: str = "dry_run"  # "dry_run", "xarm_usb", "xarm_serial"
    port: str = "USB"
    baudrate: int = 115200
    move_duration_ms: int = 900
    settle_delay_s: float = 0.25
    home_pose_mm: tuple[float, float, float] = (0.0, 165.0, 75.0)
    place_pose_mm: tuple[float, float, float] = (130.0, 110.0, 20.0)
    approach_height_mm: float = 75.0
    pick_z_mm: float = 12.0
    lift_z_mm: float = 85.0
    gripper_open_pos: int = 200
    gripper_closed_pos: int = 650
    link_lengths_mm: LinkLengthsConfig = field(default_factory=LinkLengthsConfig)
    servo_calibration: dict[int, ServoCalibration] = field(
        default_factory=_default_servo_calibration
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Multi-frame gating before sending pick commands."""

    stability_frames: int = 5
    max_position_jitter_px: float = 10.0
    max_angle_jitter_deg: float = 8.0


@dataclass(frozen=True)
class SystemConfig:
    """Top-level system configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_fields = {f_name: raw[f_name] for f_name in cls.__dataclass_fields__ if f_name in raw}
    return cls(**valid_fields)


def load_config(path: str | Path | None = None) -> SystemConfig:
    """Load configuration from a JSON file, falling back to defaults."""
    if path is None:
        return SystemConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    arm_raw = dict(data.get("arm", {}))
    links = _merge_dataclass(LinkLengthsConfig, arm_raw.pop("link_lengths_mm", None))

    servo_raw = arm_raw.pop("servo_calibration", None)
    servo_cal = _default_servo_calibration()
    if servo_raw:
        servo_cal = {
            int(sid): _merge_dataclass(ServoCalibration, cfg)
            for sid, cfg in servo_raw.items()
        }

    for vec_key in ("home_pose_mm", "place_pose_mm"):
        if vec_key in arm_raw:
            arm_raw[vec_key] = tuple(float(v) for v in arm_raw[vec_key])

    arm_cfg = ArmConfig(
        **{k: v for k, v in arm_raw.items() if k in ArmConfig.__dataclass_fields__},
        link_lengths_mm=links,
        servo_calibration=servo_cal,
    )
    det_raw = dict(data.get("detector") or {})
    if det_raw.get("roi") is not None:
        det_raw["roi"] = tuple(int(v) for v in det_raw["roi"])

    return SystemConfig(
        camera=_merge_dataclass(CameraConfig, data.get("camera")),
        detector=_merge_dataclass(DetectorConfig, det_raw),
        grasp=_merge_dataclass(GraspConfig, data.get("grasp")),
        calibration=_merge_dataclass(CalibrationConfig, data.get("calibration")),
        arm=arm_cfg,
        pipeline=_merge_dataclass(PipelineConfig, data.get("pipeline")),
    )
