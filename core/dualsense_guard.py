"""100 Hz Sony DualSense emergency override listener via pygame."""

from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

# Avoid requiring a Cocoa/X11 window for pygame joystick polling in a worker thread.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402


class DualSenseGuard:
    """Polls DualSense analog sticks at 100 Hz and triggers 0ms override on movement."""

    # Left stick (0, 1) and Right stick (2, 3) on DualSense / SDL2 mapping.
    _ANALOG_AXES = (0, 1, 2, 3)

    def __init__(
        self,
        on_override_triggered: Optional[Callable[[], None]] = None,
        deadzone: float = 0.15,
        poll_hz: int = 100,
    ) -> None:
        self._on_override = on_override_triggered
        self.deadzone = deadzone
        self.poll_interval = 1.0 / max(1, poll_hz)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._joystick: Optional[pygame.joystick.JoystickType] = None
        self._connected: bool = False
        self._override_latched: bool = False
        self._lock = threading.Lock()

    def set_override_callback(self, callback: Callable[[], None]) -> None:
        self._on_override = callback

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def start(self) -> None:
        """Start the 100 Hz background DualSense polling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="DualSenseGuardThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background polling thread cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        try:
            pygame.joystick.quit()
        except Exception:
            pass

    def _init_joystick(self) -> None:
        if not pygame.get_init():
            pygame.init()
        if not pygame.joystick.get_init():
            pygame.joystick.init()

    def _refresh_joystick(self) -> None:
        count = pygame.joystick.get_count()
        if count <= 0:
            with self._lock:
                self._connected = False
            self._joystick = None
            return

        if self._joystick is None or not self._joystick.get_init():
            js = pygame.joystick.Joystick(0)
            js.init()
            self._joystick = js
        with self._lock:
            self._connected = True

    def _poll_loop(self) -> None:
        try:
            self._init_joystick()
        except Exception:
            return

        last_scan = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            try:
                pygame.event.pump()
                if (now - last_scan) >= 0.5:
                    self._refresh_joystick()
                    last_scan = now

                if self._joystick is not None and self._joystick.get_init():
                    num_axes = self._joystick.get_numaxes()
                    moved = False
                    for axis_idx in self._ANALOG_AXES:
                        if axis_idx < num_axes:
                            val = abs(self._joystick.get_axis(axis_idx))
                            if val > self.deadzone:
                                moved = True
                                break

                    if moved and not self._override_latched:
                        self._override_latched = True
                        if self._on_override is not None:
                            self._on_override()
                    elif not moved:
                        self._override_latched = False
            except Exception:
                with self._lock:
                    self._connected = False
                self._joystick = None

            time.sleep(self.poll_interval)
