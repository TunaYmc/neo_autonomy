"""Video acquisition via live scrcpy (macOS Quartz + mss) or looping Demo Video."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Dict, Optional, Tuple

import cv2
import mss
import numpy as np

if sys.platform == "darwin":
    try:
        import Quartz  # type: ignore
    except ImportError:
        Quartz = None
else:
    Quartz = None


class ScrcpyManager:
    """Manages live scrcpy window capture on macOS and looping demo video/image playback."""

    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(
        self,
        window_title: str = "DJI_NEO_FEED",
        max_size: int = 1280,
        bitrate: str = "4M",
    ) -> None:
        self.window_title = window_title
        self.max_size = max_size
        self.bitrate = bitrate

        self._scrcpy_proc: Optional[subprocess.Popen[bytes]] = None
        self._sct: Optional[mss.mss] = None

        # Demo media mode state (video or static image)
        self._demo_mode: bool = False
        self._demo_cap: Optional[cv2.VideoCapture] = None
        self._demo_image: Optional[np.ndarray] = None
        self._demo_path: Optional[str] = None
        self._demo_fps: float = 30.0
        self._last_demo_frame_ts: float = 0.0

    # ------------------------------------------------------------------
    # Mode Switching
    # ------------------------------------------------------------------
    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    @property
    def demo_path(self) -> Optional[str]:
        return self._demo_path

    def start_live_scrcpy(self) -> bool:
        """Launch `scrcpy` subprocess for Nothing Phone 3 mirror."""
        self.stop_demo_video()
        if self._scrcpy_proc is not None and self._scrcpy_proc.poll() is None:
            return True

        cmd = [
            "scrcpy",
            "--max-size",
            str(self.max_size),
            "--video-bit-rate",
            self.bitrate,
            "--no-audio",
            "--window-title",
            self.window_title,
        ]
        try:
            self._scrcpy_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except (FileNotFoundError, subprocess.SubprocessError):
            self._scrcpy_proc = None
            return False

    def stop_live_scrcpy(self) -> None:
        """Terminate running scrcpy process if active."""
        if self._scrcpy_proc is not None:
            try:
                self._scrcpy_proc.terminate()
                self._scrcpy_proc.wait(timeout=1.5)
            except (OSError, subprocess.SubprocessError):
                self._scrcpy_proc.kill()
            finally:
                self._scrcpy_proc = None

    def start_demo_media(self, media_path: str) -> bool:
        """Open a demo video (.mp4/.mov/.avi/.mkv) or image (.jpg/.png/.webp) for testing."""
        self.stop_live_scrcpy()
        self.stop_demo_video()

        ext = os.path.splitext(media_path)[1].lower()
        if ext in self._IMAGE_EXTS:
            img = cv2.imread(media_path)
            if img is None or img.size == 0:
                return False
            self._demo_image = img
            self._demo_fps = 30.0
            self._demo_path = media_path
            self._demo_mode = True
            self._last_demo_frame_ts = 0.0
            return True

        cap = cv2.VideoCapture(media_path)
        if not cap.isOpened():
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        self._demo_fps = fps if fps and fps > 1.0 else 30.0
        self._demo_cap = cap
        self._demo_path = media_path
        self._demo_mode = True
        self._last_demo_frame_ts = 0.0
        return True

    def start_demo_video(self, video_path: str) -> bool:
        """Backward-compatible alias for `start_demo_media`."""
        return self.start_demo_media(video_path)

    def stop_demo_video(self) -> None:
        """Release demo video/image capture and exit demo mode."""
        self._demo_mode = False
        self._demo_path = None
        self._demo_image = None
        if self._demo_cap is not None:
            self._demo_cap.release()
            self._demo_cap = None

    # ------------------------------------------------------------------
    # macOS Quartz Window Bounds Lookup
    # ------------------------------------------------------------------
    def find_scrcpy_window_bounds(self) -> Optional[Dict[str, int]]:
        """Locate the scrcpy window on macOS using Quartz CGWindowListCopyWindowInfo."""
        if Quartz is None:
            return None

        window_list = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID,
        )
        if not window_list:
            return None

        for win in window_list:
            name = win.get("kCGWindowName", "") or ""
            owner = win.get("kCGWindowOwnerName", "") or ""
            if self.window_title in name or (
                owner.lower() == "scrcpy" and name == self.window_title
            ):
                bounds = win.get("kCGWindowBounds")
                if not bounds:
                    continue
                left = int(bounds.get("X", 0))
                top = int(bounds.get("Y", 0))
                width = int(bounds.get("Width", 0))
                height = int(bounds.get("Height", 0))
                if width > 50 and height > 50:
                    return {
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height,
                    }
        return None

    # ------------------------------------------------------------------
    # Frame Acquisition
    # ------------------------------------------------------------------
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (ok, bgr_frame) from either Demo Video or live scrcpy window."""
        if self._demo_mode:
            return self._read_demo_frame()
        return self._read_scrcpy_frame()

    def _read_demo_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        # Pace playback smoothly according to video/image FPS.
        now = time.perf_counter()
        min_interval = 1.0 / min(self._demo_fps, 60.0)
        elapsed = now - self._last_demo_frame_ts
        if self._last_demo_frame_ts > 0 and elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        if self._demo_image is not None:
            self._last_demo_frame_ts = time.perf_counter()
            return (True, self._demo_image.copy())

        if self._demo_cap is None:
            return (False, None)

        ok, frame = self._demo_cap.read()
        if not ok or frame is None:
            # Loop back to the start of the video.
            self._demo_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._demo_cap.read()
            if not ok or frame is None:
                return (False, None)

        self._last_demo_frame_ts = time.perf_counter()
        return (True, frame)

    def _read_scrcpy_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        bounds = self.find_scrcpy_window_bounds()
        if bounds is None:
            return (False, None)

        if self._sct is None:
            self._sct = mss.mss()

        try:
            raw = self._sct.grab(bounds)
            # mss returns BGRA; convert to BGR for OpenCV/YOLO.
            bgra = np.asarray(raw, dtype=np.uint8)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            return (True, bgr)
        except Exception:
            return (False, None)

    def close(self) -> None:
        """Clean up scrcpy, demo video, and mss resources."""
        self.stop_demo_video()
        self.stop_live_scrcpy()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
