"""HTTP and dry-run arm clients compatible with Hiwonder armpi-web (port 8080)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol


class ArmClient(Protocol):
    def get_positions(self) -> dict[int, int]: ...
    def move(self, servo_id: int, pos: int, duration_ms: int = 160) -> int: ...
    def move_many(self, targets: dict[int, int], duration_ms: int = 160) -> dict[int, int]: ...
    def home(self, duration_ms: int = 1000) -> None: ...


class HttpArmClient:
    """Zero-dependency HTTP client speaking to `lx_bridge/web_app.py` on port 8080."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 0.6) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.last_error: str = ""

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                self.last_error = ""
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            self.last_error = str(exc)
            raise RuntimeError(f"Arm API request failed ({path}): {exc}") from exc

    def get_positions(self) -> dict[int, int]:
        status = self._request("GET", "/api/status")
        return {int(j["id"]): int(j["pos"]) for j in status.get("joints", [])}

    def read_all(self) -> dict[int, int]:
        status = self._request("POST", "/api/read_all", {})
        return {int(j["id"]): int(j["pos"]) for j in status.get("joints", [])}

    def move(self, servo_id: int, pos: int, duration_ms: int = 160) -> int:
        res = self._request(
            "POST",
            "/api/move",
            {"id": int(servo_id), "pos": int(pos), "duration_ms": int(duration_ms)},
        )
        return int(res.get("pos", pos))

    def move_many(self, targets: dict[int, int], duration_ms: int = 160) -> dict[int, int]:
        applied: dict[int, int] = {}
        for sid, pos in targets.items():
            applied[int(sid)] = self.move(int(sid), int(pos), duration_ms=duration_ms)
        return applied

    def home(self, duration_ms: int = 1000) -> None:
        self._request("POST", "/api/home", {"duration_ms": int(duration_ms)})


class DryRunArmClient:
    """In-memory mock arm client for detect-only or hardware-free testing."""

    def __init__(self, initial: dict[int, int] | None = None) -> None:
        self._home = {6: 500, 5: 500, 4: 500, 3: 500, 2: 500, 1: 550}
        self._pos = dict(initial or self._home)

    def get_positions(self) -> dict[int, int]:
        return dict(self._pos)

    def move(self, servo_id: int, pos: int, duration_ms: int = 160) -> int:
        del duration_ms
        clamped = max(0, min(1000, int(pos)))
        self._pos[int(servo_id)] = clamped
        return clamped

    def move_many(self, targets: dict[int, int], duration_ms: int = 160) -> dict[int, int]:
        return {int(sid): self.move(int(sid), int(pos), duration_ms) for sid, pos in targets.items()}

    def home(self, duration_ms: int = 1000) -> None:
        del duration_ms
        self._pos = dict(self._home)
