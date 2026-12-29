# Master Grasp & Reach Selection Plan (Anti-Drop, Reach-Aware Pliers Picking)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate misses and mid-air drops by replacing single-point heuristic pivot guessing with a **Master Grasp Planner** that evaluates multiple candidate grasp poses along the pliers' skeleton/spine, enforces solid-metal cross-section & gripper-jaw clearance, optimizes wrist pitch/reach (`<= 215 mm` sweet spot when possible, adaptive up to `245 mm` only when needed), compensates camera-to-tip parallax kinematics, and verifies firm grip via strict stall + post-lift hardware confirmation.

**Architecture:** Split grasp synthesis into four clean, testable stages:
1. **Tool Segmentation & Spine Extraction** (light-table mask + tracked gripper-tip suppression -> connected tool mask covering dark steel pivot/jaws and red/orange handles, returning oriented local spine slices).
2. **Master Grasp Candidate Scoring (`select_master_grasp`)** (evaluates candidate centers along the tool spine near the pivot/CG and handle collars for: (a) solid material fill inside `[10 mm, 32 mm]` gripper aperture with zero hollow V-gap/bolt-hole traps, (b) CG proximity to minimize lifting torque, (c) local neck tangent angle over `[±30 px]` rather than noisy whole-bbox PCA, and (d) kinematic reachability score preferring vertical `-75°..-88°` pitch inside `125..215 mm`).
3. **Kinematic Parallax Lane Target (`compute_parallax_target_px`)** (uses exact URDF geometry `CAMERA_OFFSET_FROM_WRIST_MM = (0, -42.169, 46.483)` and `WRIST_TO_TIP_MM = 163.310` plus current `(pitch_deg, z_mm)` instead of fixed `hover_forward_px` so centering stays locked from `z = 83 mm` down to `z = 24 mm`).
4. **Two-Stage Firm-Grip Verification (`verify_pliers_picked`)** (rejects marginal edge-pinch `620–625` slips like `run_04=623` / `run_05=624` via tighter firm threshold `pos <= closed_pulse - 26`, plus re-verifies after `lift_plier` AND `carry_retract` before handing over).

**Tech Stack:** Python 3.12/3.13, OpenCV (`cv2`), NumPy, ONNX Runtime (`yolo26n_pliers_real_best.onnx`), Hiwonder ArmPi-FPV IK/FK (`src/arm_train/armpi_fpv.py`), `pytest`.

**Spec / Evidence Baseline (Observed Live Runs `01..05` in `/tmp/pick_10x/` & `/tmp/pick_snaps_cg3/`):**
- `run_01` (`False`, `closed_empty=632`): picked near table corner `(-105.0, 225.5) -> (-73.0, 239.3)` at shallow `-66°` pitch; gripper nudged tool.
- `run_02` (`False`, `closed_empty=641`): jaws closed over open V-gap next to pivot bolt.
- `run_03` (`True`, `ID1=518`, `47s`): solid cross-throat grip (`518`), lifted cleanly.
- `run_04` (`True`, `ID1=623`, `47s`): barely pinched blade tip (`623`), unstable carry.
- `run_05` (`True`, `ID1=624`, `25s`): grazed flared collar edge (`624 < 626` false pass) and **dropped back onto table during `carry_retract`**.
- `cg3` Attempt 3 (`True`, `ID1=543`): solid pivot grip (`543`), zero drop through handover.

## Global Constraints
- `yolo26n-tools/` stays detection-only (no servo control or kinematics inside `yolo26n-tools/`).
- Preserve all existing public APIs (`detect_plier_joint`, `detect_plier_handles`, `detect_foreground_handle_box`, `detect_foreground_joint_box`) and keep existing 100 offline unit tests passing.
- Maintain `stagger_s=0.07` servo staggering and Pi 5 power cap (`1500 MHz`, `wifi.powersave=2`) so `EXT5V_V >= 4.85V` with zero brownouts.
- `POST /api/read_all` (`read_hardware_positions(client)`) must always be used for pickup verification (never cached `GET /api/status`).

## Review Focus
- **Hollow V-gap / crotch trap (`run_02`):** Open cutters form a concave gap between blades and handles where contour centroid lies in air — candidate scorer must check solid-pixel occupancy inside `[±jaw_half_thickness]` at the grasp line and reject gaps (`fill_ratio < 0.72`).
- **Marginal edge-pinch false positives (`run_04=623`, `run_05=624` drop):** Threshold `closed - 14` (`626`) accepts edge grazes that drop during retract — must require firm stall (`pos <= closed - 26`, i.e. `<= 614` for `closed=640`, plus post-carry second read check `abs(post_lift - post_carry) <= 18`).
- **Whole-bbox PCA roll oscillation (`run_01`, `run_05`):** Asymmetric curved handles swing PCA axis by `25–40°` between frames — local spine tangent within `±35 px` of selected grasp point must supply `roll_deg`.
- **Edge-of-workspace shallow skim (`run_01` at `(-105, 239)`):** If pivot center is at extreme radius (`r > 215 mm`) or side (`|x| > 85 mm`) while the neck/collar lies inside vertical reach (`r <= 210 mm, pitch <= -75°`), prefer the highest-scoring **reachable** neck/collar candidate rather than forcing a `-64°` skim.
- **Gripper-finger self-occlusion during `mid_hover`:** Suppress tracked `(left_tip_px, right_tip_px)` and maintain `compute_parallax_target_px(pitch, z_mm)` so centering does not drift when descending from `z = 83 mm` to `z = 24 mm`.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `src/arm_train/armpi_fpv.py` | Candidate generation along tool spine, solid-fill/thickness/CG/reach scoring (`select_master_grasp`), local tangent roll estimation, kinematic parallax target (`compute_parallax_target_px`), tightened `verify_pliers_picked` |
| `scripts/pick_plier.py` | Wire `select_master_grasp` into `LiveVisionSession._pose_from_handles`, pass live `(pitch_deg, z_mm)` parallax target into `LANE_CENTER`/`MID_HOVER`, perform two-stage lift + carry `read_hardware_positions` verification |
| `config/armpi_fpv_pick.json` | Firm grip stall margin (`firm_grip_margin_pulses: 26`), reachable preferred radius (`215.0 mm`), hard max radius (`245.0 mm`) |
| `tests/test_armpi_fpv.py` | Unit tests for hollow V-gap rejection, solid pivot/neck selection, local tangent roll accuracy, parallax target shift vs `(pitch, z)`, firm grip verification rejecting `623/624` |
| `tests/test_handover_and_reach.py` | Tests for two-stage post-carry drop detection and reachable-candidate preference over shallow-pitch edge points |

---

### Task 1: Solid-Section & Spine-Tangent Master Grasp Scorer

**Files:**
- Modify: `src/arm_train/armpi_fpv.py`
- Test: `tests/test_armpi_fpv.py`

**Interfaces:**
- Produces:
  - `GraspCandidate(center_px: tuple[float, float], axis_deg: float, roll_deg: float, thickness_px: float, solid_fill: float, cg_dist_px: float, reach_score: float, total_score: float)`
  - `select_master_grasp(frame_bgr: Any, xyxy: Sequence[float], *, ignore_points: Sequence[tuple[float, float]] | None = None, mm_per_px: float = 0.45, pixel_to_robot_fn: Callable[[float, float], tuple[float, float]] | None = None, preferred_max_radius_mm: float = 215.0) -> PlierPose | None`

- [ ] **Step 1: Write failing tests in `tests/test_armpi_fpv.py`**
  - `test_select_master_grasp_rejects_hollow_v_gap_and_picks_solid_pivot_neck`: synthetic open V-shears whose centroid sits in the empty V notch; assert `select_master_grasp` picks on solid metal cross-section (solid dark steel around pivot or sturdy neck, NOT the empty white V notch) and `roll_deg` matches the local spine perpendicular within `12°`.
  - `test_select_master_grasp_prefers_in_reach_neck_over_out_of_reach_tip`: mock `pixel_to_robot_fn` placing the far jaw at `(0, 248)` and the sturdy pivot/collar neck at `(0, 185)`; assert `select_master_grasp` selects the `(0, 185)` candidate.

- [ ] **Step 2: Run pytest to verify RED**
  - Run: `/home/vinay/.t3/projects/arm-train/yolo26n-tools/.venv/bin/python3 -m pytest -q tests/test_armpi_fpv.py -k select_master_grasp`
  - Expected: FAIL (`ImportError: cannot import name 'select_master_grasp'`).

- [ ] **Step 3: Implement `select_master_grasp` in `src/arm_train/armpi_fpv.py`**
  - Reuse `_extract_colored_and_dark_masks(..., ignore_points=ignore_points)` and `cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)` (the distance transform peak ridge directly locates solid thick cross-sections and gives `radius_px` = half-thickness at every pixel while assigning `0` to hollow V-gaps!).
  - Sample top medial-axis ridge / spine slice candidates across the steel pivot & handle collar zone (`min_thickness_px <= thickness_px <= max_jaw_px`, local patch fill `>= 0.72`).
  - Compute local orientation (`axis_deg`) from `±35 px` foreground pixels around each candidate rather than whole-bbox PCA.
  - Score each candidate by: solid fill + proximity to tool CG / steel pivot + optimal jaw thickness (~14–28 mm) + workspace vertical reach (`r <= 215 mm` bonus, `r > 235 mm` steep penalty).
  - Return `PlierPose` preserving existing interface so callers drop in seamlessly.

- [ ] **Step 4: Run tests to verify GREEN & benchmark on real `/tmp/pick_10x/run_01..05` frames**
  - Run `pytest -q tests/test_armpi_fpv.py` and run offline overlay visualization check against `run_01..05` snapshots.

---

### Task 2: Kinematic Camera-to-Tip Parallax Compensation

**Files:**
- Modify: `src/arm_train/armpi_fpv.py`
- Modify: `scripts/pick_plier.py`
- Test: `tests/test_armpi_fpv.py`

**Interfaces:**
- Produces: `compute_parallax_hover_px(pitch_deg: float, z_mm: float, base_hover_px: float = 32.0, pixels_per_mm_at_ref: float = 2.2) -> float`
- Consumes: `CAMERA_OFFSET_FROM_WRIST_MM`, `WRIST_TO_TIP_MM` already in `src/arm_train/armpi_fpv.py`.

- [ ] **Step 1: Write failing test `test_compute_parallax_hover_px_compensates_shallow_pitch_and_low_z`**
  - Assert that as height `z_mm` lowers (`83 mm -> 24 mm`) or pitch becomes shallower (`-88° -> -66°`), `hover_forward_px` scales up smoothly within safe pixel bounds `[20.0, 95.0]` rather than dropping to `6.0`.

- [ ] **Step 2: Run pytest to verify RED**, implement `compute_parallax_hover_px` from wrist/camera transform geometry, wire into `LANE_CENTER` and `MID_HOVER` in `scripts/pick_plier.py`, verify GREEN.

---

### Task 3: Firm-Grip Verification (`<= 614`) + Post-Carry Re-Verify (Zero Silent Drops)

**Files:**
- Modify: `src/arm_train/armpi_fpv.py`
- Modify: `scripts/pick_plier.py`
- Modify: `config/armpi_fpv_pick.json`
- Test: `tests/test_armpi_fpv.py`, `tests/test_handover_and_reach.py`

**Interfaces:**
- Modifies `verify_pliers_picked(positions, closed_pulse=..., open_pulse=..., min_object_margin=26)` (configurable via `PickConfig`).

- [ ] **Step 1: Write failing tests**
  - `verify_pliers_picked({1: 623}, closed_pulse=640, open_pulse=300, empty_margin=26)` returns `False` (`run_04=623`, `run_05=624` edge grazes rejected instead of falsely passing and dropping!).
  - `verify_pliers_picked({1: 543}, closed_pulse=640, open_pulse=300, empty_margin=26)` and `{1: 586}` return `True`.
  - In `tests/test_handover_and_reach.py`: simulate pliers stalling at `610` after `lift_plier` then slipping to `635` during `carry_retract`; verify second `read_hardware_positions(client)` catches the drop and returns `(False, ...)` instead of handing over an empty gripper!

- [ ] **Step 2: Run pytest to verify RED**, implement `empty_margin=26` + post-carry verification check in `scripts/pick_plier.py`, verify GREEN across all tests.

---

### Task 4: Wire `select_master_grasp`, Sync to Pi, & Run Verified 10-Trial Benchmark

**Files:**
- Modify: `scripts/pick_plier.py`
- Test: `tests/test_handover_and_reach.py`

- [ ] **Step 1: Update `LiveVisionSession._pose_from_handles`** to invoke `select_master_grasp` first (passing `_pixel_to_robot_mm` reach converter & `ignore_points=(lane.left_tip_px, lane.right_tip_px)`), falling back cleanly to `detect_plier_joint` / `estimate_plier_pose_in_bbox`.
- [ ] **Step 2: Run full offline suite** (`tests`, `pi_arm_vision/tests`, `yolo26n-tools/tests`) locally -> verify 100% pass.
- [ ] **Step 3: Sync to Pi & run `~/arm-train/pi_check.sh`** -> verify 100% pass on Pi + check `EXT5V_V >= 4.85V`.
- [ ] **Step 4: Run the 10-trial live benchmark (`/tmp/run_10x.sh`)**, inspecting `summary.csv` and per-run failure snapshots cleanly to confirm catch rate and zero false drops.
