"""FrameSource abstraction and desktop/demo implementations (no Qt)."""

from __future__ import annotations

import time
from typing import Optional, Protocol, Tuple

import numpy as np

from core.desktop_workers import CaptureWorker
from core.scrcpy_manager import ScrcpyManager


class FrameSource(Protocol):
    """Protocol for live or demo video frame sources."""

    @property
    def is_demo_mode(self) -> bool: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def last_frame_is_stale(self) -> bool: ...

    @property
    def last_fresh_frame_ts(self) -> float: ...

    @property
    def dropped_frames(self) -> int: ...

    def start(self) -> bool: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]: ...


class WindowCaptureSource:
    """Wraps ScrcpyManager + CaptureWorker for live window/screen capture."""

    def __init__(self, scrcpy: ScrcpyManager, capture_worker: CaptureWorker) -> None:
        self._scrcpy = scrcpy
        self._worker = capture_worker

    @property
    def is_demo_mode(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def is_running(self) -> bool:
        return self._scrcpy.is_running

    @property
    def last_frame_is_stale(self) -> bool:
        return self._scrcpy.last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._scrcpy.last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._scrcpy.dropped_frames

    def start(self) -> bool:
        self._worker.start()
        return self._scrcpy.start_live_scrcpy()

    def stop(self) -> None:
        self._scrcpy.stop_live_scrcpy()

    def close(self) -> None:
        self._worker.stop()
        self._scrcpy.close()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        return self._worker.get_latest_frame_with_ts()


class DemoVideoSource:
    """Wraps ScrcpyManager demo media reader for uploaded video/image files."""

    def __init__(self, scrcpy: ScrcpyManager) -> None:
        self._scrcpy = scrcpy

    @property
    def is_demo_mode(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def is_running(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def last_frame_is_stale(self) -> bool:
        return self._scrcpy.last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._scrcpy.last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._scrcpy.dropped_frames

    def start_file(self, file_path: str) -> bool:
        return self._scrcpy.start_demo_video(file_path)

    def start(self) -> bool:
        return self._scrcpy.is_demo_mode

    def stop(self) -> None:
        self._scrcpy.stop_demo_video()

    def close(self) -> None:
        self._scrcpy.stop_demo_video()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        ok, frame = self._scrcpy.read_frame()
        return (ok, frame, time.monotonic())
