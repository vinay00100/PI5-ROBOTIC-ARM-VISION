# Hand Gesture Robotic Arm Control

Webcam-based hand gesture teleoperation interface for the Hiwonder xArm stack.

## Overview
Uses classical **OpenCV contour-based skin segmentation (HSV)**, morphological denoising, **convex hull & convexity defects** finger counting, and centroid tracking to map laptop webcam hand gestures to robotic arm servo commands. Includes an in-memory `dry-run` client for safe testing without hardware.

## Gesture Mapping
- **Hand left / right:** Adjusts wrist roll (`ID 6` / horizontal axis)
- **Hand up / down:** Adjusts arm pitch (`ID 3` / vertical axis)
- **Open fist (all fingers open):** Closes gripper
- **Close fist:** Opens gripper
- **Thumb up:** Picks up object
- **Thumb down:** Releases object
- **Open hand (4+ fingers):** Fully opens gripper

## Installation & Usage

```bash
pip install -e .

# Dry-run mode (simulates arm, no hardware needed)
hand-gesture --dry-run

# Live hardware mode (connects to armpi-web on port 8080)
hand-gesture

# Alternate webcam index
hand-gesture --camera-index 1
```
