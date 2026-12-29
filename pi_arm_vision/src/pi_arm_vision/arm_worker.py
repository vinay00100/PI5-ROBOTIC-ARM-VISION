"""Background arm I/O worker with generation-based cancellation and settle tracking."""

from __future__ import annotations

import threading
import time
from typing import Any

from pi_arm_vision.arm_client import ArmClient


class ArmWorker(threading.Thread):
    """Owns all blocking HTTP arm calls off the detection loop."""

    def __init__(self, arm: ArmClient, move_duration_ms: int = 160) -> None:
        super().__init__(daemon=True)
        self._arm = arm
        self.move_duration_ms = int(move_duration_ms)
        self._cond = threading.Condition()
        self._io_lock = threading.Lock()
        self._pending: tuple[int, dict[int, int]] | None = None
        self._gen: int = 0
        self._busy: bool = False
        self._done_at: float = 0.0
        self._failed: bool = False
        self._positions: dict[int, int] = {}
        self._positions_valid: bool = False
        self._connected: bool = False
        self._stop_event = threading.Event()

    def stop(self) -> None:
        with self._cond:
            self._stop_event.set()
            self._gen += 1
            self._pending = None
            self._cond.notify_all()

    def snapshot(self) -> tuple[int, bool, float, bool, bool, dict[int, int]]:
        """Return (gen, busy, done_at, failed, positions_valid, positions_copy)."""
        with self._cond:
            return (
                self._gen,
                self._busy,
                self._done_at,
                self._failed,
                self._positions_valid,
                dict(self._positions),
            )

    def is_connected(self) -> bool:
        with self._cond:
            return self._connected

    def refresh_positions(self) -> bool:
        """Read `/api/status` from the arm; clears `failed` only on success."""
        with self._io_lock:
            try:
                pos = self._arm.get_positions()
            except RuntimeError:
                with self._cond:
                    self._failed = True
                    self._connected = False
                    self._positions_valid = False
                return False

        with self._cond:
            self._positions = dict(pos)
            self._positions_valid = bool(pos)
            self._failed = False
            self._connected = True
        return self._positions_valid

    def submit(self, targets: dict[int, int], gen: int) -> bool:
        """Queue target servo positions if `gen` has not been cancelled."""
        if not targets:
            return False
        with self._cond:
            if gen != self._gen or self._stop_event.is_set():
                return False
            self._positions.update({int(k): int(v) for k, v in targets.items()})
            self._pending = (gen, dict(targets))
            self._busy = True
            self._cond.notify_all()
        return True

    def cancel(self) -> None:
        """Invalidate queued/in-flight moves and wait for any active HTTP call to finish."""
        with self._cond:
            self._gen += 1
            self._pending = None
            self._busy = False
            self._cond.notify_all()
        with self._io_lock:
            with self._cond:
                self._done_at = time.monotonic()

    def home_safe(self, duration_ms: int = 1000) -> bool:
        """Cancel pending centering, execute `/api/home`, and re-read `/api/status`."""
        self.cancel()
        with self._io_lock:
            try:
                self._arm.home(duration_ms=duration_ms)
            except RuntimeError:
                with self._cond:
                    self._failed = True
                    self._connected = False
                    self._positions_valid = False
                return False
        ok = self.refresh_positions()
        with self._cond:
            self._done_at = time.monotonic()
        return ok

    def run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: self._pending is not None or self._stop_event.is_set()
                )
                if self._stop_event.is_set():
                    return
                assert self._pending is not None
                (gen, targets), self._pending = self._pending, None

            failed = False
            connected = True
            try:
                for sid, pulse in targets.items():
                    with self._io_lock:
                        if gen != self._gen or self._stop_event.is_set():
                            break
                        applied = self._arm.move(
                            int(sid), int(pulse), duration_ms=self.move_duration_ms
                        )
                        with self._cond:
                            self._positions[int(sid)] = int(applied)
                if gen == self._gen and not self._stop_event.is_set():
                    time.sleep(max(0.0, self.move_duration_ms / 1000.0))
            except RuntimeError:
                failed = True
                connected = False

            with self._cond:
                self._done_at = time.monotonic()
                if failed:
                    self._failed = True
                    self._connected = False
                    self._positions_valid = False
                else:
                    self._connected = connected
                self._busy = self._pending is not None
                self._cond.notify_all()
