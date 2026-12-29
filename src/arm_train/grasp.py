"""Stage 3: Geometric grasp point and orientation estimation for hand tools."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from arm_train.config import GraspConfig
from arm_train.detector import DetectedTool, normalize_axis_angle


@dataclass(frozen=True)
class GraspPlan:
    """Estimated 2D grasp point, gripper angle, jaw width, and safety status."""

    point_px: tuple[float, float]
    gripper_angle_deg: float  # Jaw closing direction in [-90, 90) degrees
    tool_angle_deg: float
    width_px: float
    width_mm: float
    segment_count: int
    score: float
    valid: bool
    reason: str = "ok"


def _rasterize_contour_mask(contour: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Rasterize a single contour into a compact binary mask with (x0, y0) origin."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = 4
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    local_mask = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    shifted = contour - np.array([[[x0, y0]]], dtype=contour.dtype)
    cv2.drawContours(local_mask, [shifted], -1, 255, thickness=-1)
    return local_mask, (x0, y0)


def _contiguous_runs(values: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive index ranges (start, end) of True runs in a 1D boolean array."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(values):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(values) - 1))
    return runs


class GraspEstimator:
    """Find a stable grasp waist along a tool's major axis using mask cross-sections."""

    def __init__(
        self,
        config: GraspConfig | None = None,
        mm_per_pixel: float = 0.45,
    ) -> None:
        self.config = config or GraspConfig()
        self.mm_per_pixel = float(mm_per_pixel)

    def estimate(
        self,
        tool: DetectedTool,
        mask: np.ndarray | None = None,
        mm_per_pixel: float | None = None,
    ) -> GraspPlan:
        """Compute a safe parallel-jaw grasp point and angle from tool geometry."""
        scale = float(mm_per_pixel) if mm_per_pixel is not None else self.mm_per_pixel
        if mask is None:
            local_mask, (ox, oy) = _rasterize_contour_mask(tool.contour)
        else:
            local_mask = mask
            ox, oy = 0, 0

        mh, mw = local_mask.shape[:2]
        theta = math.radians(tool.orientation_deg)
        u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        v = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        center = np.array(tool.center_px, dtype=np.float64)

        pts = tool.contour.reshape(-1, 2).astype(np.float64) - center
        proj_u = pts @ u
        proj_v = pts @ v
        s_min, s_max = float(proj_u.min()), float(proj_u.max())
        t_min, t_max = float(proj_v.min()) - 2.0, float(proj_v.max()) + 2.0

        span = max(s_max - s_min, 1.0)
        trim = min(max(self.config.edge_trim_ratio, 0.0), 0.4) * span
        s_start = s_min + trim
        s_end = s_max - trim
        if s_end <= s_start:
            s_start, s_end = s_min, s_max

        steps = max(5, int(self.config.sample_steps))
        s_samples = np.linspace(s_start, s_end, steps)
        t_samples = np.arange(math.floor(t_min), math.ceil(t_max) + 1.0, 1.0)

        if self.config.angle_convention == "aligned":
            gripper_angle = normalize_axis_angle(tool.orientation_deg)
        else:
            gripper_angle = normalize_axis_angle(tool.orientation_deg + 90.0)

        best_candidate: GraspPlan | None = None
        observed_widths_mm: list[float] = []

        for s in s_samples:
            # Vectorized sampling along perpendicular line at offset s
            coords = center + s * u + np.outer(t_samples, v)
            xs = np.rint(coords[:, 0]).astype(int) - ox
            ys = np.rint(coords[:, 1]).astype(int) - oy
            in_bounds = (xs >= 0) & (xs < mw) & (ys >= 0) & (ys < mh)
            fg = np.zeros(len(t_samples), dtype=bool)
            fg[in_bounds] = local_mask[ys[in_bounds], xs[in_bounds]] > 0

            runs = _contiguous_runs(fg)
            if not runs:
                continue

            seg_count = len(runs)
            for r0, r1 in runs:
                width_px = float(r1 - r0 + 1)
                width_mm = width_px * scale
                observed_widths_mm.append(width_mm)

                if (
                    width_mm < self.config.min_jaw_width_mm
                    or width_mm > self.config.max_jaw_width_mm
                ):
                    continue

                t_mid = 0.5 * (t_samples[r0] + t_samples[r1])
                grasp_xy = center + s * u + t_mid * v

                # Verify the midpoint is genuinely on foreground material
                gx_i = int(round(grasp_xy[0])) - ox
                gy_i = int(round(grasp_xy[1])) - oy
                if not (0 <= gx_i < mw and 0 <= gy_i < mh and local_mask[gy_i, gx_i] > 0):
                    continue

                seg_penalty = 0.0 if seg_count == 1 else 2.0
                balance_penalty = abs(float(s)) / max(0.5 * span, 1.0)
                width_norm = width_mm / max(self.config.max_jaw_width_mm, 1e-6)
                width_penalty = (
                    width_norm if self.config.prefer_narrow_handle else (1.0 - width_norm)
                )
                score = seg_penalty + balance_penalty + 0.4 * width_penalty

                candidate = GraspPlan(
                    point_px=(float(grasp_xy[0]), float(grasp_xy[1])),
                    gripper_angle_deg=gripper_angle,
                    tool_angle_deg=tool.orientation_deg,
                    width_px=width_px,
                    width_mm=width_mm,
                    segment_count=seg_count,
                    score=float(score),
                    valid=True,
                    reason="ok",
                )
                if best_candidate is None or candidate.score < best_candidate.score:
                    best_candidate = candidate

        if best_candidate is not None:
            return best_candidate

        fallback_width_px = float(tool.width_px)
        fallback_width_mm = fallback_width_px * scale
        min_obs = min(observed_widths_mm) if observed_widths_mm else fallback_width_mm
        return GraspPlan(
            point_px=tool.center_px,
            gripper_angle_deg=gripper_angle,
            tool_angle_deg=tool.orientation_deg,
            width_px=fallback_width_px,
            width_mm=fallback_width_mm,
            segment_count=0,
            score=float("inf"),
            valid=False,
            reason=(
                f"No cross-section within jaw limits "
                f"[{self.config.min_jaw_width_mm:.1f}, {self.config.max_jaw_width_mm:.1f}] mm "
                f"(min observed ~{min_obs:.1f} mm)"
            ),
        )


def draw_grasp_overlay(
    frame: np.ndarray,
    tool: DetectedTool,
    grasp: GraspPlan,
) -> np.ndarray:
    """Render tool contour, grasp point, and parallel-jaw gripper footprint."""
    vis = frame.copy()
    cv2.drawContours(vis, [tool.contour], -1, (0, 200, 0), 2)

    gx, gy = int(round(grasp.point_px[0])), int(round(grasp.point_px[1]))
    color = (0, 255, 255) if grasp.valid else (0, 0, 255)
    cv2.circle(vis, (gx, gy), 6, color, -1)

    # Draw the two parallel gripper jaws opening along gripper_angle_deg
    jaw_rad = math.radians(grasp.gripper_angle_deg)
    open_dir = np.array([math.cos(jaw_rad), math.sin(jaw_rad)], dtype=np.float64)
    jaw_dir = np.array([-math.sin(jaw_rad), math.cos(jaw_rad)], dtype=np.float64)
    half_open = max(0.5 * grasp.width_px + 6.0, 12.0)
    half_jaw = 12.0
    center = np.array([gx, gy], dtype=np.float64)

    cv2.line(
        vis,
        tuple(np.int32(np.round(center - half_open * open_dir))),
        tuple(np.int32(np.round(center + half_open * open_dir))),
        color,
        2,
    )
    for sign in (-1.0, 1.0):
        jaw_center = center + sign * half_open * open_dir
        p1 = tuple(np.int32(np.round(jaw_center - half_jaw * jaw_dir)))
        p2 = tuple(np.int32(np.round(jaw_center + half_jaw * jaw_dir)))
        cv2.line(vis, p1, p2, color, 3)

    status = (
        f"GRASP ({gx},{gy}) w={grasp.width_mm:.1f}mm ang={grasp.gripper_angle_deg:+.1f}deg"
        if grasp.valid
        else f"INVALID GRASP: {grasp.reason}"
    )
    cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return vis
