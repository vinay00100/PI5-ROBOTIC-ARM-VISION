"""Official Hiwonder ArmPi-FPV dimensions, kinematics, and pick-only motion planning.

Geometry, DH limits, pulse maps, and pick sequence match Hiwonder's repository:
  - src/armpi_fpv_descrption/urdf/armpi_fpv.urdf
  - src/armpi_fpv_kinematics/src/armpi_fpv_kinematics/transform.py
  - src/armpi_fpv_kinematics/scripts/search_kinematics_solutions_node.py
  - src/object_sorting/scripts/sorting.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import acos, atan2, cos, degrees, hypot, pi, radians, sin
from typing import Any, Callable, Mapping, Sequence

from arm_train.detector import normalize_axis_angle
from arm_train.kinematics import ReachabilityError

# Exact physical link lengths from Hiwonder ArmPi-FPV URDF & transform.py (mm)
BASE_LINK_1_MM = 28.505
BASE_LINK_2_MM = 36.100
BASE_HEIGHT_MM = BASE_LINK_1_MM + BASE_LINK_2_MM  # 64.605 mm
LINK1_MM = 100.480
LINK2_MM = 94.714
LINK3_MM = 50.710
TOOL_LINK_MM = 112.600
WRIST_TO_TIP_MM = LINK3_MM + TOOL_LINK_MM  # 163.310 mm
CAMERA_OFFSET_FROM_WRIST_MM = (0.0, -42.169, 46.483)

PULSE_PER_DEG = 1000.0 / 240.0  # F = 1000/240.0 from Hiwonder sorting.py

# Exact servo pulse <-> degree maps from transform.py:
# (pulse_min, pulse_max, pulse_mid, angle_min, angle_max, angle_mid)
JOINT_MAPS: dict[int, tuple[int, int, int, float, float, float]] = {
    6: (0, 1000, 500, -120.0, 120.0, 0.0),    # joint1: Base Yaw
    5: (0, 1000, 500, 30.0, -210.0, -90.0),   # joint2: Shoulder
    4: (0, 1000, 500, -120.0, 120.0, 0.0),    # joint3: Elbow
    3: (0, 1000, 500, 30.0, -210.0, -90.0),   # joint4: Wrist Pitch
    2: (0, 1000, 500, -120.0, 120.0, 0.0),    # joint5: Wrist Roll
}

# Soft joint angle limits (deg) matching transform.py
JOINT_LIMITS_DEG: dict[int, tuple[float, float]] = {
    6: (-120.2, 120.2),
    5: (-180.2, 0.2),
    4: (-120.2, 120.2),
    3: (-200.2, 20.2),
    2: (-120.2, 120.2),
}

# Safe tucked carry posture from Hiwonder sorting.py (IDs 2..5)
SAFE_CARRY_PULSES: dict[int, int] = {2: 500, 3: 80, 4: 825, 5: 625}
GRIPPER_MIN_PULSE = 300
GRIPPER_MAX_PULSE = 640  # Physical closed hard stop on ArmPi-FPV gripper is ~652

# Maximum radius (mm) from base at which a near-straight-down grasp pitch (>= -80 deg)
# stays reachable without forcing the wrist into a shallow "skim" angle that only
# catches the top surface of the tool instead of straddling it.
MAX_STRAIGHT_DOWN_REACH_MM = 175.0

# Hand-over pose: arm extended forward toward the person sitting in front of the
# arm at a comfortable hand height (FK: y=+140 mm forward, z=+140 mm above table,
# wrist pitch ~-40 deg so the gripper faces up toward the person).
# Verified by test_handover_pose_reachable_by_fk (z > 100 mm above table, y > 120 mm forward).
HANDOVER_POSE_PULSES: dict[int, int] = {6: 500, 5: 569, 4: 683, 3: 927, 2: 500}


def clamp_target_within_reach(
    x_mm: float,
    y_mm: float,
    max_radius_mm: float = MAX_STRAIGHT_DOWN_REACH_MM,
) -> tuple[float, float]:
    """Clamp ``(x, y)`` so ``hypot(x, y) <= max_radius_mm`` while preserving direction.

    Keeps pick targets inside the straight-down reach envelope so the IK solver can
    always solve a near-vertical wrist pitch instead of a shallow skim that only
    grazes the tool's top surface.
    """
    r = hypot(x_mm, y_mm)
    if r <= 1e-9:
        return (0.0, 0.0)
    limit = float(max_radius_mm)
    if r <= limit:
        return (float(x_mm), float(y_mm))
    scale = limit / r
    return (x_mm * scale, y_mm * scale)


def compute_handover_reach_error(
    current_pulses: Mapping[int, int],
    target_pulses: Mapping[int, int],
    tol_pulse: int = 30,
) -> bool:
    """Return True when every servo in ``target_pulses`` is within ``tol_pulse``
    of the corresponding current position (arm has reached the hand-over pose)."""
    for sid, tgt in target_pulses.items():
        cur = int(current_pulses.get(sid, tgt))
        if abs(cur - int(tgt)) > int(tol_pulse):
            return False
    return True


def verify_grasp_grip(
    gripper_pos: int,
    closed_pulse: int,
    stall_window_pulse: int = 60,
) -> bool:
    """Return True when the gripper is holding something firm: its readback is
    within ``stall_window_pulse`` of ``closed_pulse`` (object resists full close)."""
    return abs(int(gripper_pos) - int(closed_pulse)) <= int(stall_window_pulse)


def verify_pliers_picked(
    gripper_pos: int | None,
    closed_pulse: int = 620,
    open_pulse: int = 300,
    min_stall_margin: int = 26,
) -> tuple[bool, str]:
    """Verify whether the gripper actually picked up an object vs closed empty or stayed open.

    On the ArmPi-FPV, closing empty reaches ``~closed_pulse`` (within ``min_stall_margin``),
    whereas gripping a handle stalls at least ``min_stall_margin`` pulses short of ``closed_pulse``.
    """
    if gripper_pos is None:
        return (False, "no_servo_readback")
    pos = int(gripper_pos)
    if pos <= int(open_pulse) + 40:
        return (False, f"gripper_still_open({pos})")
    if pos >= int(closed_pulse) - int(min_stall_margin):
        return (False, f"closed_empty({pos}>={int(closed_pulse) - int(min_stall_margin)})")
    return (True, f"holding_handle({pos})")


def interpolate_scurve_joint_steps(
    start_pulses: Mapping[int, int],
    target_pulses: Mapping[int, int],
    total_duration_ms: int,
    step_ms: int = 160,
) -> list[tuple[dict[int, int], int, float]]:
    """Build minimum-jerk quintic S-curve micro-steps for smooth servo motion.

    Uses ``s(u) = 10u^3 - 15u^4 + 6u^5`` and overlaps intermediate command durations
    (``1.35 * step_ms``) so LX-16A servos blend velocity smoothly without stopping
    between waypoints. Returns ``(targets_dict, cmd_duration_ms, wait_seconds)``.
    """
    tot_ms = max(int(step_ms), int(total_duration_ms))
    n_steps = max(1, int(round(tot_ms / max(60, int(step_ms)))))
    dt_ms = tot_ms / n_steps
    if n_steps == 1:
        return [({int(k): int(v) for k, v in target_pulses.items()}, tot_ms, tot_ms / 1000.0)]

    steps: list[tuple[dict[int, int], int, float]] = []
    keys = list(target_pulses.keys())
    for idx in range(1, n_steps + 1):
        u = idx / n_steps
        s = (10.0 * u**3) - (15.0 * u**4) + (6.0 * u**5)
        if idx == n_steps:
            pulses_i = {int(k): int(target_pulses[k]) for k in keys}
            cmd_dur = max(80, int(round(dt_ms)))
        else:
            pulses_i = {}
            for k in keys:
                p0 = float(start_pulses.get(k, target_pulses[k]))
                p1 = float(target_pulses[k])
                pulses_i[int(k)] = int(round(p0 + s * (p1 - p0)))
            cmd_dur = max(100, int(round(dt_ms * 1.35)))
        steps.append((pulses_i, cmd_dur, dt_ms / 1000.0))
    return steps


def pulse_to_deg(servo_id: int, pulse: float, direction: int = 1) -> float:
    """Convert Hiwonder servo pulse (0..1000) to joint angle (deg) via transform.py."""
    pmin, pmax, pmid, amin, amax, amid = JOINT_MAPS[servo_id]
    eff_pulse = float(pulse) if direction >= 0 else (2.0 * pmid - float(pulse))
    return ((eff_pulse - pmid) / (pmax - pmin)) * (amax - amin) + amid


def deg_to_pulse(servo_id: int, angle_deg: float, direction: int = 1) -> int:
    """Convert joint angle (deg) to clamped integer servo pulse (0..1000)."""
    pmin, pmax, pmid, amin, amax, amid = JOINT_MAPS[servo_id]
    raw = ((float(angle_deg) - amid) / (amax - amin)) * (pmax - pmin) + pmid
    if direction < 0:
        raw = 2.0 * pmid - raw
    return int(round(max(pmin, min(pmax, raw))))


def forward_kinematics_mm(
    pulses: Mapping[int, int],
    servo_direction: Mapping[int, int] | None = None,
) -> dict[str, float]:
    """Compute ArmPi-FPV end-effector (x, y, z mm, pitch, roll deg) from pulses {6..2}."""
    dirs = servo_direction or {}
    yaw = radians(pulse_to_deg(6, pulses[6], direction=int(dirs.get(6, 1))))
    t1 = radians(-pulse_to_deg(5, pulses[5], direction=int(dirs.get(5, 1))))
    t2 = t1 - radians(pulse_to_deg(4, pulses[4], direction=int(dirs.get(4, 1))))
    pitch = t2 + radians(pulse_to_deg(3, pulses[3], direction=int(dirs.get(3, 1))) + 90.0)

    r = LINK1_MM * cos(t1) + LINK2_MM * cos(t2) + WRIST_TO_TIP_MM * cos(pitch)
    z = BASE_HEIGHT_MM + LINK1_MM * sin(t1) + LINK2_MM * sin(t2) + WRIST_TO_TIP_MM * sin(pitch)

    x = r * sin(yaw)
    y = r * cos(yaw)
    return {
        "x": round(x, 2),
        "y": round(y, 2),
        "z": round(z, 2),
        "pitch": round(degrees(pitch), 2),
        "roll": round(pulse_to_deg(2, pulses[2], direction=int(dirs.get(2, 1))), 2),
    }


@dataclass(frozen=True)
class IKSolution:
    """Valid ArmPi-FPV inverse-kinematics solution in degrees and servo pulses."""

    angles_deg: dict[int, float]
    pulses: dict[int, int]
    pitch_deg: float
    total_delta: int


def _solve_planar_candidates(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    pitch_deg: float,
    roll_deg: float,
) -> list[dict[int, float]]:
    """Return all valid joint-angle candidates {6..2} for one exact pitch angle."""
    yaw_deg = degrees(atan2(x_mm, y_mm)) if hypot(x_mm, y_mm) > 1e-6 else 0.0
    r_target = hypot(x_mm, y_mm)
    pitch_rad = radians(pitch_deg)

    # Try normal forward reach (+r) and reversed yaw (-r) when base permits
    yaw_branches = [(yaw_deg, r_target)]
    rev_yaw = yaw_deg - 180.0 if yaw_deg > 0.0 else yaw_deg + 180.0
    if JOINT_LIMITS_DEG[6][0] <= rev_yaw <= JOINT_LIMITS_DEG[6][1]:
        yaw_branches.append((rev_yaw, -r_target))

    valid: list[dict[int, float]] = []
    for y_deg, r_signed in yaw_branches:
        if not (JOINT_LIMITS_DEG[6][0] <= y_deg <= JOINT_LIMITS_DEG[6][1]):
            continue
        r_wrist = r_signed - WRIST_TO_TIP_MM * cos(pitch_rad)
        z_wrist = z_mm - BASE_HEIGHT_MM - WRIST_TO_TIP_MM * sin(pitch_rad)
        d = hypot(r_wrist, z_wrist)
        if d < abs(LINK1_MM - LINK2_MM) + 1e-5 or d > (LINK1_MM + LINK2_MM) - 1e-5:
            continue

        cos_q2 = max(
            -1.0,
            min(1.0, (LINK1_MM * LINK1_MM + d * d - LINK2_MM * LINK2_MM) / (2.0 * LINK1_MM * d)),
        )
        cos_inner = max(
            -1.0,
            min(1.0, (LINK1_MM * LINK1_MM + LINK2_MM * LINK2_MM - d * d) / (2.0 * LINK1_MM * LINK2_MM)),
        )
        alpha = atan2(z_wrist, r_wrist)
        beta = acos(cos_q2)
        inner = acos(cos_inner)

        # Elbow-up and elbow-down planar branches matching forward_kinematics_mm
        for t1, elbow_delta in ((alpha + beta, pi - inner), (alpha - beta, -(pi - inner))):
            t2 = t1 - elbow_delta
            j5_deg = -degrees(t1)
            j4_deg = degrees(t1 - t2)
            j3_deg = degrees(pitch_rad - t2) - 90.0
            j2_deg = normalize_axis_angle(roll_deg - y_deg)

            cand = {6: y_deg, 5: j5_deg, 4: j4_deg, 3: j3_deg, 2: j2_deg}
            if all(
                JOINT_LIMITS_DEG[sid][0] <= cand[sid] <= JOINT_LIMITS_DEG[sid][1]
                for sid in (6, 5, 4, 3, 2)
            ):
                valid.append(cand)
    return valid


def search_kinematics_solutions(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    target_pitch_deg: float = -90.0,
    pitch_range: tuple[float, float] = (-105.0, -35.0),
    roll_deg: float = 0.0,
    resolution: float = 1.0,
    current_pulses: Mapping[int, int] | None = None,
    servo_direction: Mapping[int, int] | None = None,
) -> IKSolution:
    """Hiwonder SearchKinematicsSolutionsNode solver: sweeps pitch range & picks min pulse delta."""
    ref = dict(current_pulses or {6: 500, 5: 625, 4: 825, 3: 80, 2: 500})
    dirs = servo_direction or {}
    lo, hi = min(pitch_range), max(pitch_range)
    step = max(0.25, float(resolution))

    # Build pitch candidates radiating outward from target_pitch_deg
    pitches: list[float] = []
    if lo <= target_pitch_deg <= hi:
        pitches.append(float(target_pitch_deg))
    offset = step
    while (target_pitch_deg - offset) >= lo - 1e-6 or (target_pitch_deg + offset) <= hi + 1e-6:
        if lo - 1e-6 <= (target_pitch_deg + offset) <= hi + 1e-6:
            pitches.append(float(target_pitch_deg + offset))
        if lo - 1e-6 <= (target_pitch_deg - offset) <= hi + 1e-6:
            pitches.append(float(target_pitch_deg - offset))
        offset += step

    for pitch in pitches:
        cands = _solve_planar_candidates(x_mm, y_mm, z_mm, pitch, roll_deg)
        if not cands:
            continue
        best: IKSolution | None = None
        for angles in cands:
            pulses = {
                sid: deg_to_pulse(sid, angles[sid], direction=int(dirs.get(sid, 1)))
                for sid in (6, 5, 4, 3, 2)
            }
            delta = sum(abs(pulses[sid] - int(ref.get(sid, 500))) for sid in (6, 5, 4, 3, 2))
            if best is None or delta < best.total_delta:
                best = IKSolution(
                    angles_deg=angles,
                    pulses=pulses,
                    pitch_deg=round(pitch, 2),
                    total_delta=delta,
                )
        if best is not None:
            return best

    raise ReachabilityError(
        f"Target ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm is unreachable within "
        f"ArmPi-FPV limits and pitch_range={pitch_range}"
    )


def interpolate_linear_z_trajectory(
    x_mm: float,
    y_mm: float,
    z_start_mm: float,
    z_end_mm: float,
    num_steps: int = 4,
    target_pitch_deg: float = -88.0,
    pitch_range: tuple[float, float] = (-110.0, -25.0),
    roll_deg: float = 0.0,
    resolution: float = 1.0,
    current_pulses: Mapping[int, int] | None = None,
    servo_direction: Mapping[int, int] | None = None,
    start_pitch_deg: float | None = None,
) -> list[IKSolution]:
    """Solve chained IK waypoints along a straight vertical (x, y, z_start -> z_end) path."""
    steps = max(1, int(num_steps))
    ref = dict(current_pulses or {6: 500, **SAFE_CARRY_PULSES, 2: 500})
    if start_pitch_deg is None:
        start_sol = search_kinematics_solutions(
            x_mm,
            y_mm,
            z_start_mm,
            target_pitch_deg=target_pitch_deg,
            pitch_range=pitch_range,
            roll_deg=roll_deg,
            resolution=resolution,
            current_pulses=ref,
            servo_direction=servo_direction,
        )
        p_start = start_sol.pitch_deg
    else:
        p_start = float(start_pitch_deg)

    end_sol = search_kinematics_solutions(
        x_mm,
        y_mm,
        z_end_mm,
        target_pitch_deg=target_pitch_deg,
        pitch_range=pitch_range,
        roll_deg=roll_deg,
        resolution=resolution,
        current_pulses=ref,
        servo_direction=servo_direction,
    )
    p_end = end_sol.pitch_deg
    lo, hi = min(pitch_range), max(pitch_range)

    waypoints: list[IKSolution] = []
    for idx in range(1, steps + 1):
        frac = idx / float(steps)
        z_cur = float(z_start_mm) + frac * (float(z_end_mm) - float(z_start_mm))
        p_cur = p_start + frac * (p_end - p_start)
        best_sol: IKSolution | None = None
        if idx < steps:
            for dp in (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0):
                p_try = p_cur + dp
                if not (lo - 1e-6 <= p_try <= hi + 1e-6):
                    continue
                try:
                    cand = search_kinematics_solutions(
                        x_mm,
                        y_mm,
                        z_cur,
                        target_pitch_deg=p_try,
                        pitch_range=(max(lo, p_try - 0.5), min(hi, p_try + 0.5)),
                        roll_deg=roll_deg,
                        resolution=resolution,
                        current_pulses=ref,
                        servo_direction=servo_direction,
                    )
                except ReachabilityError:
                    continue
                if best_sol is None or cand.total_delta < best_sol.total_delta:
                    best_sol = cand
        if best_sol is None:
            best_sol = search_kinematics_solutions(
                x_mm,
                y_mm,
                z_cur,
                target_pitch_deg=p_end if idx == steps else p_cur,
                pitch_range=pitch_range,
                roll_deg=roll_deg,
                resolution=resolution,
                current_pulses=ref,
                servo_direction=servo_direction,
            )
        waypoints.append(best_sol)
        ref = dict(best_sol.pulses)
    return waypoints


def read_hardware_positions(client: Any) -> dict[int, int]:
    """Read actual servo encoders via ``read_all()`` when supported, else ``get_positions()``."""
    read_fn = getattr(client, "read_all", None)
    if callable(read_fn):
        return {int(k): int(v) for k, v in read_fn().items()}
    return {int(k): int(v) for k, v in client.get_positions().items()}


def wait_for_servo_settle(
    client: Any,
    targets: Mapping[int, int],
    timeout_s: float = 0.6,
    poll_interval_s: float = 0.05,
    tol_pulse: int = 16,
) -> tuple[bool, dict[int, int]]:
    """Poll servo readback until commanded joints settle within tol_pulse or timeout."""
    import time

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    last_pos: dict[int, int] = {}
    while True:
        try:
            last_pos = dict(client.get_positions())
        except Exception:
            last_pos = {}
        if last_pos and all(
            abs(int(last_pos.get(sid, tgt)) - int(tgt)) <= int(tol_pulse)
            for sid, tgt in targets.items()
            if sid in last_pos
        ):
            return (True, last_pos)
        if time.monotonic() >= deadline:
            return (False, last_pos)
        time.sleep(max(0.005, float(poll_interval_s)))


@dataclass(frozen=True)
class PickStep:
    """Single synchronized servo command step in the ArmPi-FPV pick sequence."""

    name: str
    targets: dict[int, int]
    duration_ms: int
    pause_s: float


@dataclass(frozen=True)
class PickPlan:
    """Validated pick-only trajectory (no place/drop) for grabbing the pliers."""

    x_mm: float
    y_mm: float
    z_mm: float
    grasp_angle_deg: float
    approach_sol: IKSolution
    grasp_sol: IKSolution
    lift_sol: IKSolution
    steps: list[PickStep]


@dataclass(frozen=True)
class PickConfig:
    """Tunable physical & timing settings for picking pliers with ArmPi-FPV."""

    approach_z_mm: float = 45.0
    lift_z_mm: float = 75.0
    target_pitch_deg: float = -88.0
    pitch_range: tuple[float, float] = (-110.0, -30.0)
    gripper_open_pulse: int = 320
    gripper_closed_pulse: int = 620
    approach_duration_ms: int = 1300
    descend_duration_ms: int = 1000
    roll_duration_ms: int = 450
    grasp_duration_ms: int = 450
    lift_duration_ms: int = 750
    carry_duration_ms: int = 1100
    servo_trim: dict[int, int] = field(default_factory=dict)
    servo_direction: dict[int, int] = field(default_factory=dict)


class ArmPiFPVPickPlanner:
    """Generates a pre-validated Hiwonder sorting.py-style pick-only plan for pliers."""

    def __init__(self, config: PickConfig | None = None) -> None:
        self.config = config or PickConfig()

    def _apply_trim(self, targets: Mapping[int, int]) -> dict[int, int]:
        out: dict[int, int] = {}
        for sid, pulse in targets.items():
            trimmed = int(pulse) + int(self.config.servo_trim.get(sid, 0))
            if sid == 1:
                out[sid] = max(GRIPPER_MIN_PULSE, min(GRIPPER_MAX_PULSE, trimmed))
            else:
                out[sid] = max(0, min(1000, trimmed))
        return out

    def build_pick_plan(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        grasp_angle_deg: float = 0.0,
        current_pulses: Mapping[int, int] | None = None,
    ) -> PickPlan:
        cfg = self.config
        cur = dict(current_pulses or {6: 500, **SAFE_CARRY_PULSES, 1: cfg.gripper_open_pulse})

        # Pre-validate all three Cartesian waypoints before commanding any servo
        approach_sol = search_kinematics_solutions(
            x_mm,
            y_mm,
            z_mm + cfg.approach_z_mm,
            target_pitch_deg=cfg.target_pitch_deg,
            pitch_range=cfg.pitch_range,
            roll_deg=grasp_angle_deg,
            current_pulses=cur,
            servo_direction=cfg.servo_direction,
        )
        grasp_sol = search_kinematics_solutions(
            x_mm,
            y_mm,
            z_mm,
            target_pitch_deg=cfg.target_pitch_deg,
            pitch_range=cfg.pitch_range,
            roll_deg=grasp_angle_deg,
            current_pulses=approach_sol.pulses,
            servo_direction=cfg.servo_direction,
        )
        lift_sol = search_kinematics_solutions(
            x_mm,
            y_mm,
            z_mm + cfg.lift_z_mm,
            target_pitch_deg=cfg.target_pitch_deg,
            pitch_range=cfg.pitch_range,
            roll_deg=grasp_angle_deg,
            current_pulses=grasp_sol.pulses,
            servo_direction=cfg.servo_direction,
        )

        roll_pulse = deg_to_pulse(
            2, grasp_sol.angles_deg[2], direction=int(cfg.servo_direction.get(2, 1))
        )
        pre_close = max(GRIPPER_MIN_PULSE, cfg.gripper_closed_pulse - 80)

        # Follow Hiwonder sorting.py pick ordering (no place step)
        steps = [
            PickStep(
                name="open_and_aim_base",
                targets=self._apply_trim({1: cfg.gripper_open_pulse, 6: approach_sol.pulses[6]}),
                duration_ms=700,
                pause_s=0.25,
            ),
            PickStep(
                name="approach_above",
                targets=self._apply_trim(
                    {
                        2: approach_sol.pulses[2],
                        3: approach_sol.pulses[3],
                        4: approach_sol.pulses[4],
                        5: approach_sol.pulses[5],
                    }
                ),
                duration_ms=cfg.approach_duration_ms,
                pause_s=0.25,
            ),
            PickStep(
                name="descend_to_grasp",
                targets=self._apply_trim(
                    {
                        6: grasp_sol.pulses[6],
                        3: grasp_sol.pulses[3],
                        4: grasp_sol.pulses[4],
                        5: grasp_sol.pulses[5],
                    }
                ),
                duration_ms=cfg.descend_duration_ms,
                pause_s=0.30,
            ),
            PickStep(
                name="align_wrist_roll",
                targets=self._apply_trim({2: roll_pulse}),
                duration_ms=cfg.roll_duration_ms,
                pause_s=0.20,
            ),
            PickStep(
                name="pre_close_gripper",
                targets=self._apply_trim({1: pre_close}),
                duration_ms=cfg.grasp_duration_ms,
                pause_s=0.20,
            ),
            PickStep(
                name="close_gripper",
                targets=self._apply_trim({1: cfg.gripper_closed_pulse}),
                duration_ms=cfg.grasp_duration_ms,
                pause_s=0.35,
            ),
            PickStep(
                name="lift_plier",
                targets=self._apply_trim(
                    {3: lift_sol.pulses[3], 4: lift_sol.pulses[4], 5: lift_sol.pulses[5]}
                ),
                duration_ms=cfg.lift_duration_ms,
                pause_s=0.25,
            ),
            PickStep(
                name="carry_retract",
                targets=self._apply_trim(SAFE_CARRY_PULSES),
                duration_ms=cfg.carry_duration_ms,
                pause_s=0.30,
            ),
        ]

        return PickPlan(
            x_mm=x_mm,
            y_mm=y_mm,
            z_mm=z_mm,
            grasp_angle_deg=grasp_angle_deg,
            approach_sol=approach_sol,
            grasp_sol=grasp_sol,
            lift_sol=lift_sol,
            steps=steps,
        )


@dataclass(frozen=True)
class PlierPose:
    """Estimated pliers grasp center and orientation extracted inside a YOLO bbox."""

    grasp_px: tuple[float, float]
    major_axis_deg: float  # [-90, 90) in image coordinates (+x right, +y down)
    roll_deg: float        # [-90, 90) perpendicular jaw roll (+ clockwise left-up/right-down)
    box_points: list[tuple[int, int]]


@dataclass(frozen=True)
class GripperLaneSpec:
    """Camera-space Gripper Tips Lane corridor and hover-to-grasp landing target."""

    left_tip_x: float = 172.0
    right_tip_x: float = 420.0
    tips_y: float = 446.0
    target_x: float = 296.0
    target_y: float = 414.0
    tol_px: float = 18.0
    hover_forward_px: float = 32.0
    zero_axis_deg: float = -90.0


@dataclass(frozen=True)
class TrackedGripperLane:
    """Live tracked left/right gripper tips and projected forward line lane."""

    left_tip_px: tuple[float, float]
    right_tip_px: tuple[float, float]
    midpoint_px: tuple[float, float]
    forward_unit: tuple[float, float]
    lane_axis_deg: float
    lane_width_px: float
    target_px: tuple[float, float]
    target_x: float
    target_y: float
    tol_px: float = 20.0
    visual_lock_left: bool = False
    visual_lock_right: bool = False


def predict_gripper_tips_px(
    id1_pulse: float,
    id2_pulse: float,
    id2_dir: int = 1,
    pivot_px: tuple[float, float] = (296.0, 446.0),
    open_half_width_px: float = 124.0,
    zero_axis_deg: float = -90.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Predict camera pixel positions (left_tip, right_tip) from live ID1 & ID2 servo pulses."""
    open_frac = max(0.0, min(1.0, (GRIPPER_MAX_PULSE - float(id1_pulse)) / (GRIPPER_MAX_PULSE - GRIPPER_MIN_PULSE)))
    closed_half_w = 12.0
    half_w = closed_half_w + max(10.0, float(open_half_width_px) - closed_half_w) * open_frac
    y_local = -9.0 * (1.0 - open_frac)  # Closed tips swing slightly higher (-y)
    base_tilt_deg = normalize_axis_angle(float(zero_axis_deg) + 90.0)
    roll_rad = radians(base_tilt_deg + pulse_to_deg(2, id2_pulse, direction=id2_dir))
    c, s = cos(roll_rad), sin(roll_rad)
    px, py = pivot_px
    lx = px + (-half_w) * c - y_local * s
    ly = py + (-half_w) * s + y_local * c
    rx = px + half_w * c - y_local * s
    ry = py + half_w * s + y_local * c
    return (float(lx), float(ly)), (float(rx), float(ry))


def _find_tip_in_window(
    frame_bgr: Any,
    pred_px: tuple[float, float],
    rx: int = 26,
    ry: int = 22,
) -> tuple[float, float] | None:
    """Locate visible gripper pad/pivot feature inside a small ROI around predicted tip."""
    import cv2
    import numpy as np

    h, w = frame_bgr.shape[:2]
    cx0, cy0 = int(round(pred_px[0])), int(round(pred_px[1]))
    if cx0 < 25 or cx0 > w - 25 or cy0 < 300 or cy0 > h + 8:
        return None
    x1, y1 = max(0, cx0 - rx), max(0, cy0 - ry)
    x2, y2 = min(w, cx0 + rx), min(h, cy0 + ry)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None

    patch = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    # Dark rubber jaw pad enclosing a bright metallic pivot screw (morph-close isolates internal holes)
    dark = (gray < 80).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    dark_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k)
    screw = ((gray > 130) & (hsv[:, :, 1] < 85) & (dark_closed > 0) & (dark == 0)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(screw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, float, float] | None = None
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if 8.0 <= area <= 420.0:
            m = cv2.moments(cnt)
            if m["m00"] > 0:
                tx = x1 + float(m["m10"] / m["m00"])
                ty = y1 + float(m["m01"] / m["m00"])
                dist = hypot(tx - pred_px[0], ty - pred_px[1])
                if best is None or dist < best[2]:
                    best = (tx, ty, dist)
    if best is not None:
        return (best[0], best[1])
    return None


def calibrate_zero_reference_lane(
    frame_bgr: Any,
    base_spec: GripperLaneSpec | None = None,
) -> GripperLaneSpec:
    """Measure live open-zero gripper tips (ID2=500, ID1=300) and label the reference forward lane."""
    spec = base_spec or GripperLaneSpec()
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return spec

    nom_l = (float(spec.left_tip_x), float(spec.tips_y))
    nom_r = (float(spec.right_tip_x), float(spec.tips_y))
    vis_l = _find_tip_in_window(frame_bgr, nom_l, rx=32, ry=24)
    vis_r = _find_tip_in_window(frame_bgr, nom_r, rx=32, ry=24)

    pivot_x = 0.5 * (spec.left_tip_x + spec.right_tip_x)
    if vis_l is not None and vis_r is not None:
        lx, ly = vis_l
        rx, ry = vis_r
    elif vis_l is not None:
        lx, ly = vis_l
        rx, ry = (2.0 * pivot_x - lx), ly
    elif vis_r is not None:
        rx, ry = vis_r
        lx, ly = (2.0 * pivot_x - rx), ry
    else:
        return spec

    span = rx - lx
    tips_y = 0.5 * (ly + ry)
    if span < 180.0 or span > 290.0 or abs(ly - ry) > 35.0 or tips_y < 415.0:
        return spec

    zero_axis_deg = normalize_axis_angle(degrees(atan2(-(rx - lx), ry - ly)))
    target_x = 0.5 * (lx + rx)
    target_y = tips_y - float(spec.hover_forward_px)
    return GripperLaneSpec(
        left_tip_x=round(lx, 1),
        right_tip_x=round(rx, 1),
        tips_y=round(tips_y, 1),
        target_x=round(target_x, 1),
        target_y=round(target_y, 1),
        tol_px=float(spec.tol_px),
        hover_forward_px=float(spec.hover_forward_px),
        zero_axis_deg=round(zero_axis_deg, 2),
    )


def compute_matched_roll_from_zero_lane(
    plier_axis_deg: float,
    zero_lane: GripperLaneSpec,
) -> float:
    """Compute wrist roll rotation needed from zero-reference lane to match pliers orientation."""
    return normalize_axis_angle(float(plier_axis_deg) - float(zero_lane.zero_axis_deg))


def compute_parallax_hover_px(
    pitch_deg: float,
    z_mm: float,
    base_hover_px: float = 32.0,
) -> float:
    """Scale forward hover pixel offset from wrist-camera geometry as pitch/z vary."""
    cam_along_mm = float(WRIST_TO_TIP_MM) + float(CAMERA_OFFSET_FROM_WRIST_MM[1])
    cam_perp_mm = abs(float(CAMERA_OFFSET_FROM_WRIST_MM[2]))
    ref_sin = max(0.35, -sin(radians(-75.0)))
    ref_cam_h = max(45.0, 83.0 + cam_along_mm * ref_sin)
    ref_proj = cam_perp_mm / (ref_sin * ref_sin)

    cur_sin = max(0.35, -sin(radians(float(pitch_deg))))
    cur_cam_h = max(45.0, float(z_mm) + cam_along_mm * cur_sin)
    cur_proj = cam_perp_mm / (cur_sin * cur_sin)

    scale = (cur_proj / cur_cam_h) / (ref_proj / ref_cam_h)
    return round(max(24.0, min(88.0, float(base_hover_px) * scale)), 2)


def smooth_axis_angles_deg(angles_deg: Sequence[float]) -> float:
    """Compute 180-deg-periodic axial mean of recent roll/axis angles in [-90, 90) deg."""
    vals = [float(a) for a in angles_deg]
    if not vals:
        return 0.0
    if len(vals) == 1:
        return normalize_axis_angle(vals[0])
    sx = sum(cos(radians(2.0 * a)) for a in vals)
    sy = sum(sin(radians(2.0 * a)) for a in vals)
    if abs(sx) <= 1e-9 and abs(sy) <= 1e-9:
        return normalize_axis_angle(vals[-1])
    return normalize_axis_angle(0.5 * degrees(atan2(sy, sx)))


def track_gripper_tips_and_lane(
    frame_bgr: Any,
    id1_pulse: float,
    id2_pulse: float,
    id2_dir: int = 1,
    lane_spec: GripperLaneSpec | None = None,
    prev_lane: TrackedGripperLane | None = None,
) -> TrackedGripperLane:
    """Track left/right gripper tips during open/close/roll and project their forward line lane."""
    spec = lane_spec or GripperLaneSpec()
    open_half_w = 0.5 * abs(float(spec.right_tip_x) - float(spec.left_tip_x))
    pred_l, pred_r = predict_gripper_tips_px(
        id1_pulse,
        id2_pulse,
        id2_dir=id2_dir,
        pivot_px=(0.5 * (spec.left_tip_x + spec.right_tip_x), spec.tips_y),
        open_half_width_px=open_half_w,
        zero_axis_deg=float(spec.zero_axis_deg),
    )

    allow_visual = (frame_bgr is not None) and (abs(float(id2_pulse) - 500.0) <= 30.0) and (float(id1_pulse) <= 450.0)
    vis_l = _find_tip_in_window(frame_bgr, pred_l) if allow_visual else None
    vis_r = _find_tip_in_window(frame_bgr, pred_r) if allow_visual else None
    if vis_l is not None and hypot(vis_l[0] - pred_l[0], vis_l[1] - pred_l[1]) > 26.0:
        vis_l = None
    if vis_r is not None and hypot(vis_r[0] - pred_r[0], vis_r[1] - pred_r[1]) > 26.0:
        vis_r = None

    l_raw = (0.65 * vis_l[0] + 0.35 * pred_l[0], 0.65 * vis_l[1] + 0.35 * pred_l[1]) if vis_l else pred_l
    r_raw = (0.65 * vis_r[0] + 0.35 * pred_r[0], 0.65 * vis_r[1] + 0.35 * pred_r[1]) if vis_r else pred_r

    if prev_lane is not None:
        alpha = 0.55
        l_px = (alpha * l_raw[0] + (1.0 - alpha) * prev_lane.left_tip_px[0], alpha * l_raw[1] + (1.0 - alpha) * prev_lane.left_tip_px[1])
        r_px = (alpha * r_raw[0] + (1.0 - alpha) * prev_lane.right_tip_px[0], alpha * r_raw[1] + (1.0 - alpha) * prev_lane.right_tip_px[1])
    else:
        l_px, r_px = l_raw, r_raw

    mid_x = 0.5 * (l_px[0] + r_px[0])
    mid_y = 0.5 * (l_px[1] + r_px[1])
    wx = r_px[0] - l_px[0]
    wy = r_px[1] - l_px[1]
    width = max(1e-3, hypot(wx, wy))
    # Forward direction out from jaws into scene (counter-clockwise 90 deg from left->right)
    fx, fy = wy / width, -wx / width
    lane_ang = normalize_axis_angle(degrees(atan2(fy, fx)))
    # Hover-to-grasp landing point sits directly ahead of tracked wrist-roll midpoint along camera -y
    # (camera offset to wrist is in the wrist-pitch plane and does not rotate with ID2).
    tx = mid_x
    ty = mid_y - float(spec.hover_forward_px)

    return TrackedGripperLane(
        left_tip_px=(round(l_px[0], 1), round(l_px[1], 1)),
        right_tip_px=(round(r_px[0], 1), round(r_px[1], 1)),
        midpoint_px=(round(mid_x, 1), round(mid_y, 1)),
        forward_unit=(round(fx, 4), round(fy, 4)),
        lane_axis_deg=round(lane_ang, 2),
        lane_width_px=round(width, 1),
        target_px=(round(tx, 1), round(ty, 1)),
        target_x=round(tx, 1),
        target_y=round(ty, 1),
        tol_px=float(spec.tol_px),
        visual_lock_left=vis_l is not None,
        visual_lock_right=vis_r is not None,
    )


def estimate_plier_pose_in_bbox(
    frame_bgr: Any,
    xyxy: Sequence[float],
) -> PlierPose | None:
    """Extract pliers grasp center & orientation inside YOLO bbox via Sobel edge structure tensor.

    Using interior gradient tangents avoids dark off-table voids or uneven lighting merging
    into the handles while capturing both dark rubber grips and metallic jaws uniformly.
    """
    import cv2
    import numpy as np

    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    rw, rh = x2 - x1, y2 - y1
    if rw < 12 or rh < 12:
        return None

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    # Ignore outer 8% margin so tabletop boundary cuts or bottom gripper corners are suppressed
    inner = np.zeros_like(mag, dtype=bool)
    inner[int(0.08 * rh) : max(1, int(0.92 * rh)), int(0.08 * rw) : max(1, int(0.92 * rw))] = True
    vals = mag[inner]
    if vals.size == 0 or float(vals.max()) < 1e-3:
        return None

    thresh = max(12.0, float(np.percentile(vals, 82)))
    sel = inner & (mag >= thresh)
    if int(sel.sum()) < 20:
        sel = inner & (mag >= float(np.percentile(vals, 70)))
    if int(sel.sum()) < 8:
        return None

    ys, xs = np.where(sel)
    w_mag = mag[sel]
    w_sum = float(np.sum(w_mag))
    if w_sum <= 1e-6:
        return None

    cx = x1 + float(np.sum(xs * w_mag) / w_sum)
    cy = y1 + float(np.sum(ys * w_mag) / w_sum)

    # Tangent along edges is (-gy, gx); dominant eigenvector of edge tangents = tool major axis
    vx = -gy[sel]
    vy = gx[sel]
    jxx = float(np.sum(w_mag * vx * vx))
    jyy = float(np.sum(w_mag * vy * vy))
    jxy = float(np.sum(w_mag * vx * vy))
    denom = jxx - jyy
    if abs(jxy) > 1e-6 or abs(denom) > 1e-6:
        major_deg = normalize_axis_angle(degrees(0.5 * atan2(2.0 * jxy, denom)))
    else:
        major_deg = -90.0

    edge_pts = np.column_stack([xs + x1, ys + y1]).astype(np.float32)
    rect = cv2.minAreaRect(edge_pts)
    box = cv2.boxPoints(rect)

    # Vertical image pliers (-90 / +90 deg) -> roll_deg = 0 (left/right jaws straddle pliers)
    roll_deg = normalize_axis_angle(major_deg + 90.0)
    return PlierPose(
        grasp_px=(cx, cy),
        major_axis_deg=major_deg,
        roll_deg=roll_deg,
        box_points=[(int(round(p[0])), int(round(p[1]))) for p in box],
    )


@dataclass(frozen=True)
class HandleCandidate:
    """Single detected handle of a pliers tool with its own local grasp axis."""

    side: str  # "A" (t < t0) or "B" (t > t0) in tool symmetry frame
    center_px: tuple[float, float]
    axis_deg: float
    roll_deg: float
    area_px: int


@dataclass(frozen=True)
class PlierHandlesResult:
    """Both detected pliers handles and the closest selected target handle."""

    handles: list[HandleCandidate]
    selected: HandleCandidate
    whole_pose: PlierPose


def _extract_colored_and_dark_masks(
    bgr: Any,
    dark_cap: float,
    dark_drop: float,
    open_ksize: int,
    offset_xy: tuple[int, int] = (0, 0),
    frame_shape: tuple[int, int] | None = None,
    apply_edge_guards: bool = False,
    ignore_points: Sequence[tuple[float, float]] | None = None,
) -> tuple[Any, Any]:
    """Segment bright colored handles and low-brightness steel regions on a light table."""
    import cv2
    import numpy as np

    rh, rw = bgr.shape[:2]
    full_h, full_w = frame_shape if frame_shape is not None else (rh, rw)
    ox, oy = offset_xy
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    table_px = gray[(sat < 65.0) & (gray >= 115.0)]
    table_med = float(np.median(table_px)) if table_px.size >= 20 else 210.0

    colored = ((sat >= 100.0) & (val >= 115.0)).astype(np.uint8) * 255
    dark = ((sat < 100.0) | (val < 115.0)) & (gray <= min(float(dark_cap), table_med - float(dark_drop)))
    yy, xx = np.mgrid[0:rh, 0:rw]
    gx = ox + xx
    gy = oy + yy
    pad_zone = (gy >= full_h - 85) & ((gx <= 210) | (gx >= full_w - 245))
    if ignore_points:
        for px, py in ignore_points:
            fpx, fpy = float(px), float(py)
            pad_zone = pad_zone | (
                ((gx - fpx) ** 2 + (gy - fpy) ** 2 <= 52.0 ** 2)
                | ((np.abs(gx - fpx) <= 52.0) & (gy >= fpy - 30.0))
            )
    dark_u8 = (dark & (~pad_zone)).astype(np.uint8) * 255

    if apply_edge_guards:
        for m in (colored, dark_u8):
            m[:35, :] = 0
            m[max(0, rh - 18) :, :] = 0
            m[:, :70] = 0
            m[:, max(0, rw - 50) :] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, k)
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, k)

    return colored > 0, dark_u8 > 0


def detect_foreground_joint_box(
    frame_bgr: Any,
    min_area_px: float = 900.0,
    ignore_points: Sequence[tuple[float, float]] | None = None,
) -> tuple[float, float, float, float] | None:
    """Segment the full foreground tool (dark steel pivot + colored handle collars) on the table."""
    import cv2
    import numpy as np

    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    colored, dark = _extract_colored_and_dark_masks(
        frame_bgr,
        dark_cap=95.0,
        dark_drop=45.0,
        open_ksize=7,
        apply_edge_guards=True,
        ignore_points=ignore_points,
    )

    has_colored = int(colored.sum()) >= 120
    if has_colored:
        dist = cv2.distanceTransform((~colored).astype(np.uint8), cv2.DIST_L2, 5)
        fg = (colored | (dark & (dist <= 105.0))).astype(np.uint8) * 255
    else:
        fg = dark.astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    n_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(fg)
    if has_colored:
        kept = [
            i
            for i in range(1, n_f)
            if int(st_f[i, cv2.CC_STAT_AREA]) >= 300
            and int(((lbl_f == i) & colored).sum()) >= 120
        ]
    else:
        kept = [
            i
            for i in range(1, n_f)
            if int(st_f[i, cv2.CC_STAT_AREA]) >= int(min_area_px)
            and int(st_f[i, cv2.CC_STAT_TOP]) > 37
        ]
    if not kept or sum(int(st_f[i, cv2.CC_STAT_AREA]) for i in kept) < float(min_area_px):
        return None

    xs1 = [int(st_f[i, cv2.CC_STAT_LEFT]) for i in kept]
    ys1 = [int(st_f[i, cv2.CC_STAT_TOP]) for i in kept]
    xs2 = [int(st_f[i, cv2.CC_STAT_LEFT] + st_f[i, cv2.CC_STAT_WIDTH]) for i in kept]
    ys2 = [int(st_f[i, cv2.CC_STAT_TOP] + st_f[i, cv2.CC_STAT_HEIGHT]) for i in kept]
    return (
        float(max(0, min(xs1) - 18)),
        float(max(0, min(ys1) - 18)),
        float(min(w, max(xs2) + 18)),
        float(min(h, max(ys2) + 18)),
    )


def detect_foreground_handle_box(
    frame_bgr: Any,
    min_area_px: float = 900.0,
) -> tuple[float, float, float, float] | None:
    """Segment a cropped brightly colored handle (S>=95, V>=70) on the white table.

    Used only as a close-up tracking fallback after YOLO has locked onto pliers
    and the arm zooms in close enough that YOLO drops out at the bottom border.
    """
    import cv2
    import numpy as np

    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 70)).astype(np.uint8) * 255
    mask[:35, :] = 0
    mask[max(0, h - 18) :, :] = 0
    mask[:, :70] = 0
    mask[:, max(0, w - 50) :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(largest)) < float(min_area_px):
        return None
    x, y, bw, bh = cv2.boundingRect(largest)
    return (
        float(max(0, x - 18)),
        float(max(0, y - 18)),
        float(min(w, x + bw + 18)),
        float(min(h, y + bh + 18)),
    )


def _prepare_plier_roi_axes(
    frame_bgr: Any,
    xyxy: Sequence[float],
) -> dict[str, Any] | None:
    """Compute orientation-first ROI coordinates (s along tool axis toward handles, t perpendicular)."""
    import cv2
    import numpy as np

    pose = estimate_plier_pose_in_bbox(frame_bgr, xyxy)
    if pose is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    rw, rh = x2 - x1, y2 - y1
    if rw < 16 or rh < 16:
        return None

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)

    cx = float(pose.grasp_px[0]) - x1
    cy = float(pose.grasp_px[1]) - y1
    rad = radians(pose.major_axis_deg)
    ux, uy = cos(rad), sin(rad)
    vx, vy = -uy, ux

    yy, xx = np.mgrid[0:rh, 0:rw]
    dx = xx.astype(np.float64) - cx
    dy = yy.astype(np.float64) - cy
    s = dx * ux + dy * uy
    t = dx * vx + dy * vy

    half_len = 0.45 * (abs(rw * ux) + abs(rh * uy))
    half_width = max(66.0, 0.48 * (abs(rw * vx) + abs(rh * vy)))
    pos_band = (s > 0.12 * half_len) & (s < 0.85 * half_len) & (np.abs(t) <= half_width)
    neg_band = (s < -0.12 * half_len) & (s > -0.85 * half_len) & (np.abs(t) <= half_width)
    pos_sat = int((sat[pos_band] >= 100.0).sum()) if pos_band.any() else 0
    neg_sat = int((sat[neg_band] >= 100.0).sum()) if neg_band.any() else 0
    if abs(pos_sat - neg_sat) >= 40:
        if neg_sat > pos_sat:
            ux, uy = -ux, -uy
            s = -s
    else:
        # Darker half along central spine is the dark rubber-handle end vs silver steel jaws
        pos_dark = float(np.percentile(gray[pos_band], 25)) if pos_band.any() else 255.0
        neg_dark = float(np.percentile(gray[neg_band], 25)) if neg_band.any() else 255.0
        if neg_dark < pos_dark:
            ux, uy = -ux, -uy
            s = -s

    return {
        "pose": pose,
        "x1": x1,
        "y1": y1,
        "cx": cx,
        "cy": cy,
        "ux": ux,
        "uy": uy,
        "vx": vx,
        "vy": vy,
        "s": s,
        "t": t,
        "half_len": half_len,
        "half_width": half_width,
        "gray": gray,
        "sat": sat,
    }


def _find_pivot_from_metal_and_colored(
    ctx: dict[str, Any],
    roi: Any,
    frame_shape: tuple[int, int],
    ignore_points: Sequence[tuple[float, float]] | None = None,
) -> tuple[float, float] | None:
    """Locate steel pivot waist or collar junction adjacent to bright colored handle collars."""
    import cv2
    import numpy as np

    x1, y1 = int(ctx["x1"]), int(ctx["y1"])
    colored, dark_metal = _extract_colored_and_dark_masks(
        roi,
        dark_cap=75.0,
        dark_drop=65.0,
        open_ksize=5,
        offset_xy=(x1, y1),
        frame_shape=frame_shape,
        apply_edge_guards=False,
        ignore_points=ignore_points,
    )
    if int(colored.sum()) < 80 or int(dark_metal.sum()) < 40:
        return None

    dist_col = cv2.distanceTransform((~colored).astype(np.uint8), cv2.DIST_L2, 5)
    n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(dark_metal.astype(np.uint8) * 255)
    min_cc_area = 120 if any(int(st_m[i, cv2.CC_STAT_AREA]) >= 120 for i in range(1, n_m)) else 40
    pivot_metal = np.zeros_like(dark_metal)
    for i in range(1, n_m):
        if int(st_m[i, cv2.CC_STAT_AREA]) < min_cc_area:
            continue
        comp = lbl_m == i
        if float(dist_col[comp].min()) <= 95.0:
            pivot_metal |= comp
    if not pivot_metal.any():
        return None

    ux, uy = float(ctx["ux"]), float(ctx["uy"])
    s = ctx["s"]
    t = ctx["t"]
    # Orient -s toward the metal pivot end and +s toward the colored handles
    s_col_lo = float(np.percentile(s[colored], 10))
    s_col_hi = float(np.percentile(s[colored], 90))
    m_neg = int((pivot_metal & (s <= s_col_lo + 15.0)).sum())
    m_pos = int((pivot_metal & (s >= s_col_hi - 15.0)).sum())
    if m_pos > m_neg:
        ux, uy = -ux, -uy
        s = -s

    s_collar = float(np.percentile(s[colored], 5))
    band = pivot_metal & (s >= s_collar - 110.0) & (s <= s_collar + 12.0)
    if int(band.sum()) < 30:
        band = pivot_metal

    s_vals = s[band]
    s_lo, s_hi = float(np.percentile(s_vals, 5)), float(np.percentile(s_vals, 95))
    if s_hi - s_lo >= 16.0:
        step_s = max(4.0, 0.10 * (s_hi - s_lo))
        cands: list[tuple[float, float, float, int]] = []
        for idx in range(13):
            sc = s_lo + (s_hi - s_lo) * (idx / 12.0)
            m = band & (np.abs(s - sc) <= step_s)
            cnt = int(m.sum())
            if cnt < 15:
                continue
            tv = t[m]
            w_t = float(np.percentile(tv, 95) - np.percentile(tv, 5))
            t_mid = 0.5 * float(np.percentile(tv, 95) + np.percentile(tv, 5))
            cands.append((w_t, sc, t_mid, cnt))
        if len(cands) >= 5:
            max_cnt = max(c[3] for c in cands)
            handle_band = colored & (s >= s_collar + 12.0) & (s <= s_collar + 65.0)
            handle_w = (
                float(np.percentile(t[handle_band], 95) - np.percentile(t[handle_band], 5))
                if int(handle_band.sum()) >= 30
                else 0.0
            )
            best_valley: tuple[float, float, float, int] | None = None
            for k_idx in range(1, len(cands)):
                w_cur, sc_cur, _t_cur, cnt_cur = cands[k_idx]
                if cnt_cur < 0.45 * max_cnt:
                    continue
                if k_idx == len(cands) - 1 and sc_cur > s_collar + 2.0:
                    continue
                left_max = max(c[0] for c in cands[:k_idx])
                right_metal = max((c[0] for c in cands[k_idx + 1 :]), default=0.0)
                right_max = max(right_metal, handle_w if sc_cur <= s_collar + 2.0 else 0.0)
                if min(left_max, right_max) - w_cur >= 6.0:
                    if best_valley is None or w_cur < best_valley[0]:
                        best_valley = cands[k_idx]
            if best_valley is not None:
                _, sc_best, t_best, _ = best_valley
                jx = x1 + float(ctx["cx"]) + sc_best * ux + t_best * float(ctx["vx"])
                jy = y1 + float(ctx["cy"]) + sc_best * uy + t_best * float(ctx["vy"])
                return (round(jx, 1), round(jy, 1))

    py, px = np.where(band)
    return (round(x1 + float(px.mean()), 1), round(y1 + float(py.mean()), 1))


def detect_plier_joint(
    frame_bgr: Any,
    xyxy: Sequence[float],
    ignore_points: Sequence[tuple[float, float]] | None = None,
) -> PlierPose | None:
    """Check pliers orientation first, then locate the steel pivot joint / CG."""
    import cv2
    import numpy as np

    ctx = _prepare_plier_roi_axes(frame_bgr, xyxy)
    if ctx is None:
        return None
    pose: PlierPose = ctx["pose"]
    gray = ctx["gray"]
    sat = ctx["sat"]
    s = ctx["s"]
    t = ctx["t"]
    half_len = float(ctx["half_len"])
    half_width = float(ctx["half_width"])
    if half_len < 8.0:
        return pose

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1 = int(ctx["x1"]), int(ctx["y1"])
    x2 = min(w_img, int(round(float(xyxy[2]))))
    y2 = min(h_img, int(round(float(xyxy[3]))))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size > 0:
        pivot_px = _find_pivot_from_metal_and_colored(ctx, roi, (h_img, w_img), ignore_points=ignore_points)
        if pivot_px is not None:
            return PlierPose(
                grasp_px=pivot_px,
                major_axis_deg=pose.major_axis_deg,
                roll_deg=pose.roll_deg,
                box_points=pose.box_points,
            )

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_gray = float(np.median(border)) if border.size > 0 else 235.0
    fg = ((sat >= 85.0) | (np.abs(gray - bg_gray) >= 28.0)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)) > 0

    step_s = max(4.0, 0.08 * half_len)
    s_min, s_max = -0.22 * half_len, 0.35 * half_len
    n_steps = 20
    candidates: list[tuple[float, float, float]] = []  # (width_t, sc, t_mid)
    for idx in range(n_steps + 1):
        sc = s_min + (s_max - s_min) * (idx / n_steps)
        m = fg & (np.abs(s - sc) <= step_s) & (np.abs(t) <= half_width)
        if int(m.sum()) < 12:
            continue
        t_vals = t[m]
        width_t = float(np.percentile(t_vals, 95) - np.percentile(t_vals, 5))
        t_mid = float(np.median(t_vals))
        if abs(t_mid) <= 0.45 * half_width and width_t >= 3.0:
            candidates.append((width_t, sc, t_mid))

    if not candidates:
        return pose

    min_w = min(c[0] for c in candidates)
    # Among slices within 2.5px of the narrowest waist, pick the one closest to the pivot (s=0)
    near_min = [c for c in candidates if c[0] <= min_w + 2.5]
    _, sc_best, t_best = min(near_min, key=lambda c: abs(c[1]))

    jx = float(ctx["x1"]) + float(ctx["cx"]) + sc_best * float(ctx["ux"]) + t_best * float(ctx["vx"])
    jy = float(ctx["y1"]) + float(ctx["cy"]) + sc_best * float(ctx["uy"]) + t_best * float(ctx["vy"])
    return PlierPose(
        grasp_px=(round(jx, 1), round(jy, 1)),
        major_axis_deg=pose.major_axis_deg,
        roll_deg=pose.roll_deg,
        box_points=pose.box_points,
    )


@dataclass(frozen=True)
class GraspCandidate:
    """Scored grasp pose candidate along the pliers medial spine."""

    center_px: tuple[float, float]
    axis_deg: float
    roll_deg: float
    thickness_px: float
    solid_fill: float
    cg_dist_px: float
    reach_score: float
    total_score: float


def _local_spine_axis_deg(
    fg_bool: Any,
    px: int,
    py: int,
    radius_px: int = 35,
    fallback_axis_deg: float = -90.0,
) -> float:
    """Estimate local spine tangent (deg in [-90, 90)) from foreground pixels around (px, py)."""
    import numpy as np

    rh, rw = fg_bool.shape[:2]
    x1 = max(0, px - radius_px)
    y1 = max(0, py - radius_px)
    x2 = min(rw, px + radius_px + 1)
    y2 = min(rh, py + radius_px + 1)
    ys, xs = np.where(fg_bool[y1:y2, x1:x2])
    if xs.size < 16:
        return fallback_axis_deg
    gx = xs.astype(np.float64) + x1
    gy = ys.astype(np.float64) + y1
    in_disk = (gx - px) ** 2 + (gy - py) ** 2 <= float(radius_px * radius_px)
    if int(in_disk.sum()) < 16:
        return fallback_axis_deg
    gx = gx[in_disk]
    gy = gy[in_disk]
    dx = gx - float(gx.mean())
    dy = gy - float(gy.mean())
    m20 = float((dx * dx).mean())
    m02 = float((dy * dy).mean())
    m11 = float((dx * dy).mean())
    denom = m20 - m02
    if abs(m11) <= 1e-6 and abs(denom) <= 1e-6:
        return fallback_axis_deg
    # Reject nearly circular/wide pivot junctions where local PCA can flip 90 deg sideways.
    trace = m20 + m02
    disc = hypot(denom, 2.0 * m11)
    lam1 = 0.5 * (trace + disc)
    lam2 = max(1e-6, 0.5 * (trace - disc))
    if lam1 < 2.2 * lam2:
        return fallback_axis_deg
    return normalize_axis_angle(degrees(0.5 * atan2(2.0 * m11, denom)))


def _score_grasp_reach_mm(
    gx: float,
    gy: float,
    pixel_to_robot_fn: Callable[[float, float], tuple[float, float]] | None,
    preferred_max_radius_mm: float,
) -> float:
    """Score workspace reachability of image point (gx, gy) using pixel_to_robot_fn."""
    if pixel_to_robot_fn is None:
        return 0.0
    rx_mm, ry_mm = pixel_to_robot_fn(gx, gy)
    r_mm = hypot(float(rx_mm), float(ry_mm))
    ax_mm = abs(float(rx_mm))
    if r_mm <= float(preferred_max_radius_mm) and ax_mm <= 85.0:
        return 2.0
    if r_mm > 230.0 or ax_mm > 95.0:
        return -5.0 - 0.08 * max(0.0, r_mm - 230.0) - 0.08 * max(0.0, ax_mm - 95.0)
    return 0.0


def select_master_grasp(
    frame_bgr: Any,
    xyxy: Sequence[float],
    *,
    ignore_points: Sequence[tuple[float, float]] | None = None,
    mm_per_px: float = 0.45,
    pixel_to_robot_fn: Callable[[float, float], tuple[float, float]] | None = None,
    preferred_max_radius_mm: float = 215.0,
) -> PlierPose | None:
    """Select the highest-scoring solid, reachable grasp pose along the pliers medial spine."""
    import cv2
    import numpy as np

    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    rw, rh = x2 - x1, y2 - y1
    if rw < 16 or rh < 16:
        return detect_plier_joint(frame_bgr, xyxy, ignore_points=ignore_points)

    roi = frame_bgr[y1:y2, x1:x2]
    colored, dark = _extract_colored_and_dark_masks(
        roi,
        dark_cap=88.0,
        dark_drop=52.0,
        open_ksize=5,
        offset_xy=(x1, y1),
        frame_shape=(h_img, w_img),
        apply_edge_guards=False,
        ignore_points=ignore_points,
    )

    # Ideal thickness in px scaled mildly around ~22-65 px (~10-30 mm at 0.45 mm/px)
    scale_px = 0.45 / max(0.15, float(mm_per_px))
    ideal_lo = max(14.0, min(26.0, 22.0 * scale_px))
    ideal_hi = max(50.0, min(72.0, 65.0 * scale_px))
    max_thickness_px = max(72.0, min(90.0, 74.0 * scale_px))

    has_colored = int(colored.sum()) >= 60
    kept_dark = np.zeros_like(dark)
    if has_colored:
        dist_col = cv2.distanceTransform((~colored).astype(np.uint8), cv2.DIST_L2, 5)
        dt_dark = cv2.distanceTransform(dark.astype(np.uint8) * 255, cv2.DIST_L2, 5)
        n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8) * 255)
        for i in range(1, n_m):
            if int(st_m[i, cv2.CC_STAT_AREA]) < 40:
                continue
            comp = lbl_m == i
            if 2.0 * float(dt_dark[comp].max()) > 110.0 * scale_px:
                continue
            if float(dist_col[comp].min()) <= 95.0:
                kept_dark |= comp
        fg_raw = colored | kept_dark
    else:
        kept_dark = dark
        fg_raw = dark

    if int(fg_raw.sum()) < 80:
        return detect_plier_joint(frame_bgr, xyxy, ignore_points=ignore_points)

    fg_u8 = cv2.morphologyEx(fg_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    fg_bool = fg_u8 > 0
    ys_fg, xs_fg = np.where(fg_bool)
    if xs_fg.size < 80:
        return detect_plier_joint(frame_bgr, xyxy, ignore_points=ignore_points)

    cg_x, cg_y = float(xs_fg.mean()), float(ys_fg.mean())
    diag = max(60.0, hypot(float(rw), float(rh)))
    dist_map = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)

    # Anchor on steel collar/pivot junction when both dark steel and colored handles are present
    collar_px: tuple[float, float] | None = None
    if has_colored and int(kept_dark.sum()) >= 40:
        dist_to_col = cv2.distanceTransform((~colored).astype(np.uint8), cv2.DIST_L2, 5)
        collar_mask = kept_dark & (dist_to_col <= 40.0)
        if int(collar_mask.sum()) < 25:
            collar_mask = kept_dark
        cy_m, cx_m = np.where(collar_mask)
        collar_px = (float(cx_m.mean()), float(cy_m.mean()))

    fallback_pose = estimate_plier_pose_in_bbox(frame_bgr, xyxy)
    fallback_axis = fallback_pose.major_axis_deg if fallback_pose is not None else -90.0

    candidates: list[GraspCandidate] = []
    stride = 8
    for gy0 in range(0, rh, stride):
        gy1 = min(rh, gy0 + stride)
        for gx0 in range(0, rw, stride):
            gx1 = min(rw, gx0 + stride)
            cell = dist_map[gy0:gy1, gx0:gx1]
            idx_flat = int(np.argmax(cell))
            cy_rel, cx_rel = divmod(idx_flat, gx1 - gx0)
            r_px = float(cell[cy_rel, cx_rel])
            if r_px < 5.5:
                continue
            thickness_px = 2.0 * r_px
            if thickness_px > max_thickness_px:
                continue

            px = gx0 + cx_rel
            py = gy0 + cy_rel
            half_p = max(8, min(20, int(round(r_px))))
            py_a, py_b = max(0, py - half_p), min(rh, py + half_p + 1)
            px_a, px_b = max(0, px - half_p), min(rw, px + half_p + 1)
            patch_area = float((2 * half_p + 1) * (2 * half_p + 1))
            solid_fill = float(fg_bool[py_a:py_b, px_a:px_b].sum()) / patch_area
            if solid_fill < 0.72:
                continue

            axis_deg = _local_spine_axis_deg(fg_bool, px, py, radius_px=35, fallback_axis_deg=fallback_axis)
            roll_deg = normalize_axis_angle(axis_deg + 90.0)
            cg_dist_px = hypot(float(px) - cg_x, float(py) - cg_y)
            gx_glob = float(x1 + px)
            gy_glob = float(y1 + py)
            reach_score = _score_grasp_reach_mm(gx_glob, gy_glob, pixel_to_robot_fn, preferred_max_radius_mm)

            fill_term = 2.0 * (solid_fill - 0.72) / 0.28
            if ideal_lo <= thickness_px <= ideal_hi:
                mid_thick = 0.5 * (ideal_lo + ideal_hi)
                thick_term = 1.0 - 0.25 * abs(thickness_px - mid_thick) / max(1.0, 0.5 * (ideal_hi - ideal_lo))
            elif thickness_px < ideal_lo:
                thick_term = max(0.0, 0.75 * (thickness_px - 11.0) / max(1.0, ideal_lo - 11.0))
            else:
                thick_term = max(-1.5, 0.75 - 1.5 * (thickness_px - ideal_hi) / max(1.0, max_thickness_px - ideal_hi))

            cg_term = -1.6 * (cg_dist_px / diag)
            pivot_term = 0.0
            if collar_px is not None:
                d_collar = hypot(float(px) - collar_px[0], float(py) - collar_px[1])
                on_dark = 0.45 if bool(kept_dark[py, px]) else 0.0
                pivot_term = on_dark + 0.55 * max(0.0, 1.0 - d_collar / 95.0)

            total_score = fill_term + thick_term + cg_term + pivot_term + reach_score
            candidates.append(
                GraspCandidate(
                    center_px=(round(gx_glob, 1), round(gy_glob, 1)),
                    axis_deg=round(axis_deg, 2),
                    roll_deg=round(roll_deg, 2),
                    thickness_px=round(thickness_px, 2),
                    solid_fill=round(solid_fill, 4),
                    cg_dist_px=round(cg_dist_px, 2),
                    reach_score=round(reach_score, 3),
                    total_score=round(total_score, 4),
                )
            )

    if not candidates:
        return detect_plier_joint(frame_bgr, xyxy, ignore_points=ignore_points)

    best = max(candidates, key=lambda c: c.total_score)
    if fallback_pose is not None:
        box_points = fallback_pose.box_points
    else:
        pts = np.column_stack([xs_fg + x1, ys_fg + y1]).astype(np.float32)
        box_points = [(int(round(p[0])), int(round(p[1]))) for p in cv2.boxPoints(cv2.minAreaRect(pts))]

    return PlierPose(
        grasp_px=best.center_px,
        major_axis_deg=best.axis_deg,
        roll_deg=best.roll_deg,
        box_points=box_points,
    )


def detect_plier_handles(
    frame_bgr: Any,
    xyxy: Sequence[float],
    target_px: tuple[float, float] = (296.0, 412.0),
    preferred_side: str | None = None,
) -> PlierHandlesResult | None:
    """Detect left/right pliers handles separately and pick the handle closest to target_px."""
    import numpy as np

    ctx = _prepare_plier_roi_axes(frame_bgr, xyxy)
    if ctx is None:
        return None
    pose: PlierPose = ctx["pose"]
    x1, y1 = int(ctx["x1"]), int(ctx["y1"])
    gray = ctx["gray"]
    sat = ctx["sat"]
    s, t = ctx["s"], ctx["t"]
    half_len = float(ctx["half_len"])
    half_width = float(ctx["half_width"])

    # Bias toward the stiffer handle neck/throat rather than the outer flared tips
    in_zone = (s >= 0.12 * half_len) & (s <= 0.68 * half_len) & (np.abs(t) <= half_width)
    if not in_zone.any():
        return None

    colored_mask = in_zone & (sat >= 100.0)
    if int(colored_mask.sum()) >= 80:
        is_handle = colored_mask
        # Find gap t0 between colored handles (lowest saturation strip)
        best_t0, best_gap = 0.0, 1e9
        for tc in range(-22, 23, 2):
            strip_m = in_zone & (np.abs(t - tc) <= 3.0)
            if strip_m.any():
                val = float(sat[strip_m].mean())
                if val < best_gap:
                    best_gap, best_t0 = val, float(tc)
        t0 = best_t0 if best_gap < 75.0 else 0.0
    else:
        dark_thresh = min(98.0, float(np.percentile(gray[in_zone], 45)) + 14.0)
        is_handle = in_zone & (gray <= dark_thresh)
        # Find bright gap t0 between left & right handles if separated
        best_t0, best_l = 0.0, -1.0
        for tc in range(-22, 23, 2):
            strip_m = in_zone & (np.abs(t - tc) <= 3.0)
            if strip_m.any():
                val = float(gray[strip_m].mean())
                if val > best_l:
                    best_l, best_t0 = val, float(tc)
        t0 = best_t0 if best_l > dark_thresh + 14.0 else 0.0

    handles: list[HandleCandidate] = []
    for side, mask_side in (("A", is_handle & (t < t0 - 2.0)), ("B", is_handle & (t > t0 + 2.0))):
        area = int(mask_side.sum())
        if area < 60:
            continue
        ys_s, xs_s = np.where(mask_side)
        mx = float(xs_s.mean())
        my = float(ys_s.mean())
        hx = x1 + mx
        hy = y1 + my
        dxs = xs_s.astype(np.float64) - mx
        dys = ys_s.astype(np.float64) - my
        m20 = float((dxs * dxs).mean())
        m02 = float((dys * dys).mean())
        m11 = float((dxs * dys).mean())
        denom = m20 - m02
        if abs(m11) > 1e-6 or abs(denom) > 1e-6:
            ang = normalize_axis_angle(degrees(0.5 * atan2(2.0 * m11, denom)))
        else:
            ang = pose.major_axis_deg
        roll = normalize_axis_angle(ang + 90.0)
        handles.append(
            HandleCandidate(
                side=side,
                center_px=(round(hx, 1), round(hy, 1)),
                axis_deg=round(ang, 2),
                roll_deg=round(roll, 2),
                area_px=area,
            )
        )

    if not handles:
        return None

    def _score(cand: HandleCandidate) -> float:
        d = hypot(cand.center_px[0] - float(target_px[0]), cand.center_px[1] - float(target_px[1]))
        if preferred_side is not None and cand.side == preferred_side:
            d -= 35.0
        return d

    selected = min(handles, key=_score)
    return PlierHandlesResult(handles=handles, selected=selected, whole_pose=pose)


def lane_centering_step_mm(
    grasp_px: tuple[float, float],
    lane: GripperLaneSpec | TrackedGripperLane,
    gain_mm_per_px: float = 0.28,
    max_step_mm: float = 24.0,
    tol_px: float | None = None,
    yaw_deg: float = 0.0,
) -> tuple[float, float, bool]:
    """Compute robot (dx_mm, dy_mm) nudge to place grasp_px into the Gripper Tips Lane target."""
    tol = float(lane.tol_px if tol_px is None else tol_px)
    err_x = float(grasp_px[0]) - float(lane.target_x)
    err_y = float(grasp_px[1]) - float(lane.target_y)
    if abs(err_x) <= tol and abs(err_y) <= tol:
        return (0.0, 0.0, True)

    cam_right_mm = err_x * float(gain_mm_per_px)
    # Smaller image y (higher in frame) is further forward (+cam_fwd)
    cam_fwd_mm = -err_y * float(gain_mm_per_px)
    yr = radians(float(yaw_deg))
    c, s = cos(yr), sin(yr)
    raw_dx = cam_right_mm * c + cam_fwd_mm * s
    raw_dy = -cam_right_mm * s + cam_fwd_mm * c
    dx_mm = max(-max_step_mm, min(max_step_mm, raw_dx))
    dy_mm = max(-max_step_mm, min(max_step_mm, raw_dy))
    return (round(dx_mm, 2), round(dy_mm, 2), False)


def draw_lane_and_plier_hud(
    frame_bgr: Any,
    lane: GripperLaneSpec | TrackedGripperLane,
    stage: str,
    bbox: Sequence[float] | None = None,
    conf: float = 0.0,
    pose: PlierPose | None = None,
    status_line: str = "",
    handles_res: PlierHandlesResult | None = None,
) -> Any:
    """Render live Gripper Tips forward line lane, tracked tips, pliers axis, and HUD."""
    import cv2
    import numpy as np
    from math import cos as mcos, radians as mrad, sin as msin

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if isinstance(lane, TrackedGripperLane):
        lp = lane.left_tip_px
        rp = lane.right_tip_px
        mp = lane.midpoint_px
        fx, fy = lane.forward_unit
        l_tag = "VIS" if lane.visual_lock_left else "KIN"
        r_tag = "VIS" if lane.visual_lock_right else "KIN"
        w_px = lane.lane_width_px
        ang_deg = lane.lane_axis_deg
    else:
        lp = (lane.left_tip_x, lane.tips_y)
        rp = (lane.right_tip_x, lane.tips_y)
        mp = (0.5 * (lp[0] + rp[0]), 0.5 * (lp[1] + rp[1]))
        fx, fy = (0.0, -1.0)
        l_tag, r_tag = "CFG", "CFG"
        w_px = abs(rp[0] - lp[0])
        ang_deg = -90.0

    ray_len = 440.0
    l_end = (int(round(lp[0] + ray_len * fx)), int(round(lp[1] + ray_len * fy)))
    r_end = (int(round(rp[0] + ray_len * fx)), int(round(rp[1] + ray_len * fy)))
    m_end = (int(round(mp[0] + ray_len * fx)), int(round(mp[1] + ray_len * fy)))
    l_i = (int(round(lp[0])), int(round(lp[1])))
    r_i = (int(round(rp[0])), int(round(rp[1])))
    m_i = (int(round(mp[0])), int(round(mp[1])))
    tx = int(round(lane.target_x))
    ty = int(round(lane.target_y))
    tol = int(round(lane.tol_px))

    # Forward line lane extending ahead of tracked left & right gripper tips
    cv2.line(canvas, l_i, l_end, (255, 220, 0), 2)
    cv2.line(canvas, r_i, r_end, (255, 220, 0), 2)
    cv2.line(canvas, m_i, m_end, (160, 150, 0), 1)
    cv2.line(canvas, l_i, r_i, (255, 160, 40), 2)
    cv2.circle(canvas, l_i, 8, (0, 255, 120) if l_tag == "VIS" else (255, 220, 0), -1)
    cv2.circle(canvas, r_i, 8, (0, 255, 120) if r_tag == "VIS" else (255, 220, 0), -1)
    cv2.putText(canvas, f"L[{l_tag}]", (max(4, l_i[0] - 28), max(48, l_i[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 80), 1)
    cv2.putText(canvas, f"R[{r_tag}]", (min(w - 56, r_i[0] - 20), max(48, r_i[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 80), 1)
    cv2.putText(canvas, f"LANE W={w_px:.0f}px", (max(8, m_i[0] - 58), min(h - 10, m_i[1] + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 0), 2)

    in_lane = (
        pose is not None
        and abs(pose.grasp_px[0] - lane.target_x) <= lane.tol_px
        and abs(pose.grasp_px[1] - lane.target_y) <= lane.tol_px
    )
    zone_col = (0, 235, 90) if in_lane else (0, 190, 255)
    cv2.rectangle(canvas, (tx - tol, ty - tol), (tx + tol, ty + tol), zone_col, 2)
    cv2.drawMarker(canvas, (tx, ty), zone_col, cv2.MARKER_CROSS, 18, 2)

    if bbox is not None:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(
            canvas,
            f"Pliers {conf:.2f}",
            (x1, max(44, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 0),
            2,
        )

    if handles_res is not None:
        for hnd in handles_res.handles:
            is_sel = hnd.side == handles_res.selected.side
            hcol = (0, 255, 0) if is_sel else (200, 140, 40)
            hx_i, hy_i = int(round(hnd.center_px[0])), int(round(hnd.center_px[1]))
            cv2.circle(canvas, (hx_i, hy_i), 7 if is_sel else 5, hcol, -1)
            cv2.putText(
                canvas,
                "PICK" if is_sel else "ALT",
                (hx_i + 8, hy_i - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                hcol,
                1,
            )

    if pose is not None:
        if len(pose.box_points) == 4:
            cv2.drawContours(canvas, [np.array(pose.box_points, dtype=np.int32)], 0, (0, 255, 255), 1)
        gx, gy = int(round(pose.grasp_px[0])), int(round(pose.grasp_px[1]))
        arad = mrad(pose.major_axis_deg)
        jrad = mrad(pose.major_axis_deg + 90.0)
        cv2.line(
            canvas,
            (int(gx - 65 * mcos(arad)), int(gy - 65 * msin(arad))),
            (int(gx + 65 * mcos(arad)), int(gy + 65 * msin(arad))),
            (0, 255, 0),
            2,
        )
        cv2.line(
            canvas,
            (int(gx - 42 * mcos(jrad)), int(gy - 42 * msin(jrad))),
            (int(gx + 42 * mcos(jrad)), int(gy + 42 * msin(jrad))),
            (0, 0, 255),
            2,
        )
        cv2.circle(canvas, (gx, gy), 6, (0, 0, 255), -1)
        cv2.arrowedLine(canvas, (gx, gy), (tx, ty), zone_col, 2, tipLength=0.22)
        ang_err = normalize_axis_angle(pose.major_axis_deg - ang_deg)
        cv2.putText(
            canvas,
            f"axis={pose.major_axis_deg:+.1f} lane={ang_deg:+.1f} dAng={ang_err:+.1f} err=({pose.grasp_px[0]-lane.target_x:+.0f},{pose.grasp_px[1]-lane.target_y:+.0f})px",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 180),
            2,
        )

    cv2.rectangle(canvas, (0, 0), (w, 32), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"[{stage}] {status_line}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    return canvas
