#!/usr/bin/env python3
"""Hand gesture control for robotic arm using laptop webcam.

Uses a minimal arm client based on the hardware stack.
"""

from __future__ import annotations

import sys
import argparse
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np

# Minimal arm client - dry-run mode only
class DryRunArmClient:
    """In-memory mock arm client for detect-only or hardware-free testing."""
    def __init__(self, initial=None):
        self._home = {6: 500, 5: 500, 4: 500, 3: 500, 2: 500, 1: 550}
        self._pos = dict(initial or self._home)
    
    def get_positions(self):
        return dict(self._pos)
    
    def move(self, servo_id, pos, duration_ms=160):
        clamped = max(0, min(1000, int(pos)))
        self._pos[servo_id] = clamped
        return clamped
    
    def move_many(self, targets, duration_ms=160):
        applied = {}
        for sid, pos in targets.items():
            applied[sid] = self.move(sid, pos, duration_ms)
        return applied
    
    def home(self, duration_ms=1000):
        self._pos = dict(self._home)

class ArmWorker:
    """Simple arm worker for dry-run."""
    def __init__(self, arm, move_duration_ms=160):
        self._arm = arm
        self._pending = None
        self._gen = 0
        self._stop_event = type('E', (), {'is_set': lambda self: False})()
        self._busy = False
        self._positions = arm.get_positions()
        self._positions_valid = True
        self._connected = True
    
    def start(self):
        pass
    
    def submit(self, targets, gen):
        self._arm.move_many(targets, 160)
        self._positions = self._arm.get_positions()
        return True
    
    def cancel(self):
        pass
    
    def stop(self):
        pass
    
    def is_connected(self):
        return self._connected
    
    def snapshot(self):
        return (self._gen, self._busy, 0.0, False, self._positions_valid, self._positions)


# ---- Hand gesture detection (contour-based, no extra deps) ----

def find_hand_contour(frame):
    """Find the largest hand-like contour in the frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 2000:
        return None
    return largest

def get_hand_center(contour):
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return (frame.shape[1] // 2, frame.shape[0] // 2)
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)

def get_hand_bbox(contour, frame_shape):
    x, y, w, h = cv2.boundingRect(contour)
    h_img = frame_shape[0]
    w_img = frame_shape[1]
    pad = 20
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    return (x1, y1, x2, y2)

def detect_fingers(contour):
    if contour is None or cv2.contourArea(contour) < 2000:
        return 0
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return 0
    if defects is None:
        return 0
    finger_count = 0
    for i in range(defects.shape[0]):
        s = int(defects[i, 0, 0])
        e = int(defects[i, 0, 1])
        f = int(defects[i, 0, 2])
        d = int(defects[i, 0, 3])
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])
        a = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
        b = math.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
        c = math.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
        if b * c != 0:
            angle = math.acos((b**2 + c**2 - a**2) / (2 * b * c))
        else:
            angle = 0
        if angle <= math.pi / 2 and d > 10000:
            finger_count += 1
    return finger_count

# ---- Arm control helpers ----

class ArmController:
    def __init__(self, use_dry_run=True):
        self.use_dry_run = use_dry_run
        # Use local DryRunArmClient (defined earlier in this file)
        self.arm = DryRunArmClient(initial={6: 500, 5: 500, 4: 500, 3: 500, 2: 500, 1: 550})
        self.worker = ArmWorker(arm=self.arm, move_duration_ms=160)
        self.worker.start()
    
    def move_smooth(self, targets, status_line=""):
        self._gen = getattr(self, '_gen', 0) + 1
        self.arm.move_many(targets, duration_ms=160)
    
    def home(self):
        self._gen = getattr(self, '_gen', 0) + 1
        self.arm.home(duration_ms=1000)
    
    def get_positions(self):
        return self.arm.get_positions()
    
    def stop(self):
        self.worker.stop()

# ---- Main control loop ----

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hand gesture control for robotic arm (laptop webcam)"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulate arm moves (no hardware needed)")
    parser.add_argument("--arm-url", default="http://127.0.0.1:8080",
                        help="Arm HTTP URL (for real hardware)")
    parser.add_argument("--camera-index", type=int, default=0,
                        help="Laptop webcam index")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Hand Gesture Robotic Arm Control")
    print("=" * 60)
    print("Gestures:")
    print("  - Move hand left/right  -> wrist roll adjustment")
    print("  - Move hand closer/farther -> arm pitch adjustment")
    print("  - Open fist           -> gripper close")
    print("  - Close fist          -> gripper open")
    print("  - Thumb up            -> Pick object")
    print("  - Thumb down          -> Release object")
    print("  - 'Q' or 'Esc'        -> Quit")
    print()
    
    controller = ArmController(use_dry_run=args.dry_run)
    
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Error: Cannot open camera index {args.camera_index}")
        return 1
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    fps_buffer = deque(maxlen=10)
    last_gesture_time = 0
    gesture_cooldown = 0.5
    
    try:
        while True:
            t_loop = time.monotonic()
            
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Lost frame, retrying...")
                time.sleep(0.1)
                continue
            
            frame = cv2.flip(frame, 1)
            h_img, w_img = frame.shape[:2]
            
            hand_contour = find_hand_contour(frame)
            current_gesture = ""
            
            if hand_contour is not None:
                cx, cy = get_hand_center(hand_contour)
                x1, y1, x2, y2 = get_hand_bbox(hand_contour, frame.shape)
                
                cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                finger_count = detect_fingers(hand_contour)
                
                if time.monotonic() - last_gesture_time > gesture_cooldown:
                    if finger_count >= 1 and current_gesture != "pick":
                        current_gesture = "pick"
                        last_gesture_time = time.monotonic()
                        print("Pick gesture detected")
                        try:
                            controller.move_smooth({1: 300, 2: 500, 6: 500}, "Gripper open position")
                        except Exception as e:
                            print(f"Move error: {e}")
                    elif finger_count >= 4 and current_gesture != "gripper_open":
                        current_gesture = "gripper_open"
                        last_gesture_time = time.monotonic()
                        print("Open hand -> gripper opening")
                        try:
                            controller.move_smooth({1: 300}, "Gripper fully open")
                        except Exception as e:
                            print(f"Move error: {e}")
                    elif finger_count == 0 and current_gesture != "gripper_close":
                        current_gesture = "gripper_close"
                        last_gesture_time = time.monotonic()
                        print("Fist -> gripper closing")
                        try:
                            controller.move_smooth({1: 550}, "Gripper closed position")
                        except Exception as e:
                            print(f"Move error: {e}")
                
                # Continuous movement based on hand position
                hand_x_ratio = cx / w_img
                id6_target = int(500 + (hand_x_ratio - 0.5) * 500 / 0.5)
                id6_target = max(0, min(1000, id6_target))
                
                hand_y_ratio = cy / h_img
                id3_target = int(500 + (hand_y_ratio - 0.5) * 200 / 0.5)
                id3_target = max(0, min(1000, id3_target))
                
                try:
                    controller.move_smooth({3: id3_target, 6: id6_target}, 
                                          f"Hand control: ID3={id3_target}, ID6={id6_target}")
                except Exception as e:
                    print(f"Move error: {e}")
                
                cv2.putText(frame, f"Fingers: {finger_count}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Hand X: {hand_x_ratio:.2f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, f"Hand Y: {hand_y_ratio:.2f}", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                cv2.putText(frame, "No hand detected - move hand in view", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            fps = 1.0 / max(time.monotonic() - t_loop, 0.001)
            fps_buffer.append(fps)
            mean_fps = sum(fps_buffer) / len(fps_buffer) if fps_buffer else 0
            
            cv2.putText(frame, f"FPS: {mean_fps:.1f}", (10, h_img - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.imshow("Hand Gesture Robotic Arm", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                print("Resetting arm to home position...")
                controller.home()
            elif key == ord('d'):
                args.dry_run = not args.dry_run
                print(f"Toggled to {'dry-run' if args.dry_run else 'hardware mode'}")
                controller = ArmController(use_dry_run=args.dry_run)
    
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        controller.stop()
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
