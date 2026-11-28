"""Non-blocking Turkish voice pilot assistant using macOS `say`."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from typing import Optional


class TTSNarrator:
    """Speaks concise Turkish flight prompts in the background without blocking UI."""

    def __init__(self, enabled: bool = True, cooldown_sec: float = 2.0) -> None:
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec
        self._lock = threading.Lock()
        self._last_msg: str = ""
        self._last_ts: float = 0.0
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.stop_current()

    def stop_current(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass
                self._proc = None

    def speak(self, text: str, force: bool = False) -> None:
        """Speak `text` asynchronously via macOS `say` (no-op on non-macOS)."""
        if not self.enabled or not text:
            return

        now = time.monotonic()
        with self._lock:
            if (
                not force
                and text == self._last_msg
                and (now - self._last_ts) < self.cooldown_sec
            ):
                return
            self._last_msg = text
            self._last_ts = now

            if sys.platform != "darwin":
                return

            if self._proc is not None and self._proc.poll() is None:
                if not force:
                    return
                try:
                    self._proc.terminate()
                except OSError:
                    pass

            try:
                self._proc = subprocess.Popen(
                    ["say", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (FileNotFoundError, subprocess.SubprocessError):
                self._proc = None
