"""Cross-platform non-blocking Turkish voice assistant (macOS `say` & Windows `pyttsx3`)."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from typing import Optional


class TTSNarrator:
    """Speaks concise Turkish prompts asynchronously without blocking UI."""

    def __init__(self, enabled: bool = True, cooldown_sec: float = 2.0) -> None:
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec
        self._lock = threading.Lock()
        self._last_msg: str = ""
        self._last_ts: float = 0.0
        self._proc: Optional[subprocess.Popen[bytes]] = None

        # Windows single-thread COM/SAPI5 worker queue
        self._win_queue: Optional[queue.Queue[Optional[str]]] = None
        self._win_thread: Optional[threading.Thread] = None
        if sys.platform == "win32":
            self._win_queue = queue.Queue(maxsize=8)
            self._win_thread = threading.Thread(
                target=self._windows_tts_worker,
                name="WindowsTTSWorker",
                daemon=True,
            )
            self._win_thread.start()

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

    def _windows_tts_worker(self) -> None:
        """Initialize pyttsx3 once inside a dedicated daemon thread for SAPI5 safety."""
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
        except Exception:
            return

        assert self._win_queue is not None
        while True:
            msg = self._win_queue.get()
            if msg is None:
                break
            try:
                engine.say(msg)
                engine.runAndWait()
            except Exception:
                pass

    def speak(self, text: str, force: bool = False) -> None:
        """Speak `text` asynchronously on macOS (`say`) or Windows (`pyttsx3`)."""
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

            if sys.platform == "darwin":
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
            elif sys.platform == "win32" and self._win_queue is not None:
                try:
                    if force:
                        while not self._win_queue.empty():
                            self._win_queue.get_nowait()
                    self._win_queue.put_nowait(text)
                except queue.Full:
                    pass
