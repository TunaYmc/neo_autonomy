"""100 Hz Sony DualSense emergency override listener & 50 Hz Mode-2 manual passthrough."""

from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional, Tuple

# Avoid requiring a Cocoa/X11 window for pygame joystick polling in a worker thread.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402


class DualSenseGuard:
    """Polls DualSense at 100 Hz for 0ms override and 50 Hz for Mode-2 passthrough."""

    # Left stick (0, 1) and Right stick (2, 3) on DualSense / SDL2 mapping.
    _ANALOG_AXES = (0, 1, 2, 3)

    def __init__(
        self,
        on_override_triggered: Optional[Callable[[], None]] = None,
        on_manual_sticks: Optional[Callable[[float, float, float, float, bool], None]] = None,
        deadzone: float = 0.12,
        manual_deadzone: float = 0.10,
        poll_hz: int = 100,
    ) -> None:
        self._on_override = on_override_triggered
        self._on_manual_sticks = on_manual_sticks
        self.deadzone = deadzone
        self.manual_deadzone = manual_deadzone
        self.poll_interval = 1.0 / max(1, poll_hz)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._joystick: Optional[pygame.joystick.JoystickType] = None
        self._connected: bool = False
        self._override_latched: bool = False
        self._override_pending: bool = False
        self._autonomous_active: bool = False
        self._manual_was_active: bool = False
        self._latest_axes: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._latest_manual_active: bool = False
        self._lock = threading.Lock()

    def set_override_callback(self, callback: Callable[[], None]) -> None:
        self._on_override = callback

    def set_manual_sticks_callback(
        self, callback: Callable[[float, float, float, float, bool], None]
    ) -> None:
        self._on_manual_sticks = callback

    def set_autonomous_active(self, active: bool) -> None:
        with self._lock:
            self._autonomous_active = active
            if active:
                self._manual_was_active = False

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def get_latest_sticks(self) -> Tuple[float, float, float, float, bool]:
        """Return latest filtered (lx, ly, rx, ry, is_active) safely for UI HUD."""
        with self._lock:
            lx, ly, rx, ry = self._latest_axes
            return (lx, ly, rx, ry, self._latest_manual_active)

    def consume_override_event(self) -> bool:
        """Return True once if an override occurred since last poll."""
        with self._lock:
            if self._override_pending:
                self._override_pending = False
                return True
            return False

    @staticmethod
    def apply_manual_deadzone(value: float, deadzone: float = 0.10) -> float:
        """Return 0.0 inside deadzone, otherwise pass normalized [-1.0, 1.0] value."""
        if abs(value) <= deadzone:
            return 0.0
        return max(-1.0, min(1.0, value))

    def process_stick_sample(
        self, raw_axes: Tuple[float, float, float, float]
    ) -> Tuple[bool, Tuple[float, float, float, float], bool]:
        """Override ONLY on Right Stick (> 0.12); Left Stick stays cooperative during flight.

        Returns `(override_fired, (lx, ly, rx, ry), is_active_manual)`.
        """
        override_fired = False
        with self._lock:
            auto_active = self._autonomous_active

        # Right stick axes (2, 3) trigger immediate override into MANUAL mode
        right_moved = any(abs(raw_axes[idx]) > self.deadzone for idx in (2, 3))
        if auto_active and right_moved:
            if not self._override_latched:
                self._override_latched = True
                override_fired = True
                with self._lock:
                    self._autonomous_active = False
        elif not right_moved:
            self._override_latched = False

        lx, ly, rx, ry = (
            self.apply_manual_deadzone(v, self.manual_deadzone) for v in raw_axes
        )
        is_active_manual = any(v != 0.0 for v in (lx, ly, rx, ry))
        with self._lock:
            self._latest_axes = (lx, ly, rx, ry)
            self._latest_manual_active = is_active_manual
            if override_fired:
                self._override_pending = True
        return (override_fired, (lx, ly, rx, ry), is_active_manual)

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
        # Initialize only pygame.joystick (never pygame.init/display) to avoid creating SDL2 HWNDs on Windows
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
        tick = 0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            tick += 1
            try:
                pygame.event.pump()
                if (now - last_scan) >= 0.5:
                    self._refresh_joystick()
                    last_scan = now

                if self._joystick is not None and self._joystick.get_init():
                    num_axes = self._joystick.get_numaxes()
                    raw = tuple(
                        self._joystick.get_axis(idx) if idx < num_axes else 0.0
                        for idx in self._ANALOG_AXES
                    )
                    override_fired, (lx, ly, rx, ry), is_manual = self.process_stick_sample(
                        (raw[0], raw[1], raw[2], raw[3])
                    )

                    if override_fired and self._on_override is not None:
                        self._on_override()

                    # Passthrough at ~50 Hz (every 2nd tick of 100 Hz loop) or immediately on override
                    with self._lock:
                        auto_now = self._autonomous_active

                    if not auto_now and (override_fired or tick % 2 == 0):
                        if is_manual:
                            self._manual_was_active = True
                            if self._on_manual_sticks is not None:
                                self._on_manual_sticks(lx, ly, rx, ry, True)
                        elif self._manual_was_active:
                            self._manual_was_active = False
                            if self._on_manual_sticks is not None:
                                self._on_manual_sticks(0.0, 0.0, 0.0, 0.0, False)
            except Exception:
                with self._lock:
                    self._connected = False
                self._joystick = None

            time.sleep(self.poll_interval)
