"""Persistent ADB shell bridge with landscape/portrait physical screen scaling."""

from __future__ import annotations

import atexit
import re
import subprocess
import threading
from typing import Optional, Tuple


class ADBBridge:
    """Low-latency Android touch controller over a persistent `adb shell` pipe."""

    _WM_SIZE_RE = re.compile(r"(\d+)\s*x\s*(\d+)")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._touch_active: bool = False
        self._last_x: int = 0
        self._last_y: int = 0

        # Physical device dimensions normalized into long/short edges.
        self._phys_long: Optional[int] = None
        self._phys_short: Optional[int] = None

        atexit.register(self.close)

    # ------------------------------------------------------------------
    # Connection & Device Inspection
    # ------------------------------------------------------------------
    @staticmethod
    def get_device_state() -> str:
        """Return 'device', 'unauthorized', or 'none' from `adb devices`."""
        try:
            res = subprocess.run(
                ["adb", "devices"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return "none"

        lines = res.stdout.strip().splitlines()[1:]
        found_unauthorized = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                if parts[1] == "device":
                    return "device"
                if parts[1] == "unauthorized":
                    found_unauthorized = True
        return "unauthorized" if found_unauthorized else "none"

    def is_device_connected(self) -> bool:
        """Return True if an authorized Android device is in 'device' state."""
        return self.get_device_state() == "device"

    def query_screen_size(self) -> Optional[Tuple[int, int]]:
        """Query `adb shell wm size` and store (phys_long, phys_short)."""
        try:
            res = subprocess.run(
                ["adb", "shell", "wm", "size"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

        matches = self._WM_SIZE_RE.findall(res.stdout)
        if not matches:
            return None

        # Prefer the last line (Override size if present, else Physical size).
        w_str, h_str = matches[-1]
        w, h = int(w_str), int(h_str)
        if w <= 0 or h <= 0:
            return None

        self._phys_long = max(w, h)
        self._phys_short = min(w, h)
        return (self._phys_long, self._phys_short)

    def set_physical_screen_size(self, width: int, height: int) -> None:
        """Explicitly set physical screen size (useful for tests or overrides)."""
        if width > 0 and height > 0:
            self._phys_long = max(width, height)
            self._phys_short = min(width, height)

    def map_frame_to_device(
        self, frame_x: float, frame_y: float, frame_w: int, frame_h: int
    ) -> Tuple[int, int]:
        """Scale scrcpy frame coordinates to physical Android touchscreen pixels.

        `adb shell wm size` reports portrait dimensions (e.g., 1260x2800) while
        DJI Fly runs in landscape. Mapping the frame's long edge to `phys_long`
        and short edge to `phys_short` prevents inverted/skewed axes.
        """
        if frame_w <= 0 or frame_h <= 0:
            return (int(round(frame_x)), int(round(frame_y)))

        if self._phys_long is None or self._phys_short is None:
            return (
                max(0, min(frame_w - 1, int(round(frame_x)))),
                max(0, min(frame_h - 1, int(round(frame_y)))),
            )

        if frame_w >= frame_h:
            dev_w = self._phys_long
            dev_h = self._phys_short
        else:
            dev_w = self._phys_short
            dev_h = self._phys_long

        scale_x = dev_w / float(frame_w)
        scale_y = dev_h / float(frame_h)

        dev_x = int(round(frame_x * scale_x))
        dev_y = int(round(frame_y * scale_y))
        dev_x = max(0, min(dev_w - 1, dev_x))
        dev_y = max(0, min(dev_h - 1, dev_y))
        return (dev_x, dev_y)

    # ------------------------------------------------------------------
    # Persistent Shell Pipe & Motion Events
    # ------------------------------------------------------------------
    def _ensure_shell_locked(self) -> bool:
        """Open persistent `adb shell` pipe if not already alive (caller holds lock)."""
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            self._proc = subprocess.Popen(
                ["adb", "shell"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return True
        except (FileNotFoundError, subprocess.SubprocessError):
            self._proc = None
            return False

    def _write_cmd_locked(self, cmd: str) -> bool:
        """Write a single command line to the persistent ADB shell pipe."""
        if not self._ensure_shell_locked():
            return False
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            self._proc = None
            return False

    def send_touch_down(self, x: int, y: int) -> bool:
        """Send Android 11+ `motionevent DOWN` at physical (x, y)."""
        with self._lock:
            ok = self._write_cmd_locked(f"input touchscreen motionevent DOWN {x} {y}\n")
            if ok:
                self._touch_active = True
                self._last_x = x
                self._last_y = y
            return ok

    def send_touch_move(
        self,
        frame_x: float,
        frame_y: float,
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> Tuple[bool, int, int]:
        """Scale frame coords (if frame_w/h > 0) and send DOWN or MOVE."""
        if frame_w > 0 and frame_h > 0:
            dev_x, dev_y = self.map_frame_to_device(frame_x, frame_y, frame_w, frame_h)
        else:
            dev_x, dev_y = int(round(frame_x)), int(round(frame_y))

        with self._lock:
            action = "MOVE" if self._touch_active else "DOWN"
            ok = self._write_cmd_locked(
                f"input touchscreen motionevent {action} {dev_x} {dev_y}\n"
            )
            if ok:
                self._touch_active = True
                self._last_x = dev_x
                self._last_y = dev_y
            return (ok, dev_x, dev_y)

    def release_touch(self) -> bool:
        """Send `motionevent UP` at the last touched coordinate to hover safely."""
        with self._lock:
            if not self._touch_active:
                return True
            ok = self._write_cmd_locked(
                f"input touchscreen motionevent UP {self._last_x} {self._last_y}\n"
            )
            self._touch_active = False
            return ok

    @property
    def is_touch_active(self) -> bool:
        with self._lock:
            return self._touch_active

    def close(self) -> None:
        """Release any active touch and terminate the persistent ADB shell."""
        self.release_touch()
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write("exit\n")
                        self._proc.stdin.flush()
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except (OSError, subprocess.SubprocessError):
                    if self._proc is not None:
                        self._proc.kill()
                finally:
                    self._proc = None
