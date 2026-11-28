"""YOLOv8n (Apple Silicon MPS / CPU) + ByteTrack vehicle detection and target lock.

Note: On first run, `ultralytics` automatically downloads `yolov8n.pt` (~6 MB)
if it is not already cached locally.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import AppConfig


def compute_inference_scale(
    orig_w: int, orig_h: int, max_width: int = 640
) -> Tuple[int, int, float, float]:
    """Return (inf_w, inf_h, scale_x, scale_y) downscaling frames wider than `max_width`."""
    if orig_w <= max_width or orig_w <= 0 or orig_h <= 0:
        return (orig_w, orig_h, 1.0, 1.0)
    ratio = max_width / float(orig_w)
    inf_w = max_width
    inf_h = max(1, int(round(orig_h * ratio)))
    return (inf_w, inf_h, orig_w / float(inf_w), orig_h / float(inf_h))


@dataclass
class Detection:
    """Single tracked vehicle bounding box."""

    track_id: int
    cls_id: int
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class TrackResult:
    """Frame tracking output including locked target, EMA-smoothed coords, and failsafe."""

    detections: List[Detection]
    locked_target: Optional[Detection]
    target_lost: bool
    missing_duration_sec: float
    smooth_cx: Optional[float] = None
    smooth_cy: Optional[float] = None
    smooth_area: Optional[float] = None


class VisionTracker:
    """Detects vehicles with YOLOv8n + ByteTrack and manages target lock & failsafe."""

    _CLASS_NAMES = {2: "Arac", 3: "Motosiklet", 7: "Kamyon"}

    def __init__(self, config: Optional[AppConfig] = None, load_model: bool = True) -> None:
        self.config = config or AppConfig()
        if sys.platform == "win32":
            torch.set_num_threads(6)
        self.device = self._select_device()
        self._model: Optional[YOLO] = None

        self.locked_track_id: Optional[int] = None
        self.target_area: Optional[float] = None
        self._last_seen_ts: Optional[float] = None
        self._last_detections: List[Detection] = []

        # Two-stage EMA smoothing state
        self.alpha_pos: float = self.config.ema_alpha_pos
        self.alpha_area: float = self.config.ema_alpha_area
        self._smooth_cx: Optional[float] = None
        self._smooth_cy: Optional[float] = None
        self._smooth_area: Optional[float] = None

        if load_model:
            self.load_model()

    @staticmethod
    def _select_device(torch_module=None) -> str:
        """Select compute device: mps (Apple Silicon) -> cuda (NVIDIA) -> cpu."""
        tm = torch if torch_module is None else torch_module
        if hasattr(tm.backends, "mps") and tm.backends.mps.is_available():
            return "mps"
        if hasattr(tm, "cuda") and tm.cuda.is_available():
            return "cuda"
        return "cpu"

    def load_model(self) -> None:
        """Load YOLOv8n weights (auto-downloaded by ultralytics on first run)."""
        if self._model is None:
            self._model = YOLO(self.config.yolo_model_path)

    def set_ema_alphas(self, alpha_pos: float, alpha_area: float) -> None:
        """Update EMA smoothing factors (lower = smoother, higher = snappier)."""
        self.alpha_pos = max(0.02, min(1.0, float(alpha_pos)))
        self.alpha_area = max(0.02, min(1.0, float(alpha_area)))

    def set_target_area_ratio(self, frame_w: int, frame_h: int, ratio_pct: int) -> None:
        """Update reference target_area as percentage (5..30%) of total frame area."""
        if frame_w > 0 and frame_h > 0 and self.locked_track_id is not None:
            clamped = max(5, min(30, int(ratio_pct)))
            self.target_area = (frame_w * frame_h) * (clamped / 100.0)

    def clear_target(self) -> None:
        """Reset locked target ID, EMA state, and failsafe timer."""
        self.locked_track_id = None
        self.target_area = None
        self._last_seen_ts = None
        self._smooth_cx = None
        self._smooth_cy = None
        self._smooth_area = None

    def select_target_at(
        self, x: float, y: float, detections: Optional[List[Detection]] = None
    ) -> Optional[Detection]:
        """Lock onto the vehicle bounding box containing (x, y)."""
        candidates = detections if detections is not None else self._last_detections
        hits = [
            det
            for det in candidates
            if det.x1 <= x <= det.x2 and det.y1 <= y <= det.y2
        ]
        if not hits:
            return None

        # Prefer the smallest box if boxes overlap, so inner vehicles win.
        chosen = min(hits, key=lambda d: d.area)
        self.locked_track_id = chosen.track_id
        self.target_area = chosen.area
        self._smooth_cx = chosen.cx
        self._smooth_cy = chosen.cy
        self._smooth_area = chosen.area
        self._last_seen_ts = time.monotonic()
        return chosen

    def update(self, frame: np.ndarray, now: Optional[float] = None) -> TrackResult:
        """Downscale >640px frames, run YOLOv8n (imgsz=480) + ByteTrack, and rescale boxes."""
        if self._model is None:
            self.load_model()
        assert self._model is not None

        orig_h, orig_w = frame.shape[:2]
        inf_w, inf_h, scale_x, scale_y = compute_inference_scale(
            orig_w, orig_h, self.config.inference_max_width_px
        )
        if inf_w != orig_w or inf_h != orig_h:
            inf_frame = cv2.resize(frame, (inf_w, inf_h), interpolation=cv2.INTER_LINEAR)
        else:
            inf_frame = frame

        results = self._model.track(
            inf_frame,
            persist=True,
            tracker=self.config.yolo_tracker,
            classes=list(self.config.yolo_classes),
            conf=self.config.yolo_conf_threshold,
            imgsz=self.config.yolo_imgsz,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
            cls_arr = boxes.cls.cpu().numpy() if boxes.cls is not None else []
            conf_arr = boxes.conf.cpu().numpy() if boxes.conf is not None else []
            id_arr = (
                boxes.id.cpu().numpy()
                if boxes.id is not None
                else np.arange(len(xyxy_arr))
            )

            for i in range(len(xyxy_arr)):
                x1, y1, x2, y2 = [float(v) for v in xyxy_arr[i]]
                x1 *= scale_x
                x2 *= scale_x
                y1 *= scale_y
                y2 *= scale_y
                cls_id = int(cls_arr[i])
                conf = float(conf_arr[i])
                track_id = int(id_arr[i])
                detections.append(
                    Detection(
                        track_id=track_id,
                        cls_id=cls_id,
                        label=self._CLASS_NAMES.get(cls_id, "Arac"),
                        conf=conf,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        return self.evaluate_detections(detections, now=now)

    def evaluate_detections(
        self, detections: List[Detection], now: Optional[float] = None
    ) -> TrackResult:
        """Match locked_track_id against detections and run 0.4s failsafe timer."""
        self._last_detections = detections
        current_ts = time.monotonic() if now is None else now

        if self.locked_track_id is None:
            return TrackResult(
                detections=detections,
                locked_target=None,
                target_lost=False,
                missing_duration_sec=0.0,
            )

        locked_target = next(
            (d for d in detections if d.track_id == self.locked_track_id),
            None,
        )

        if locked_target is not None:
            self._last_seen_ts = current_ts
            if self._smooth_cx is None or self._smooth_cy is None or self._smooth_area is None:
                self._smooth_cx = locked_target.cx
                self._smooth_cy = locked_target.cy
                self._smooth_area = locked_target.area
            else:
                ap = self.alpha_pos
                aa = self.alpha_area
                self._smooth_cx = ap * locked_target.cx + (1.0 - ap) * self._smooth_cx
                self._smooth_cy = ap * locked_target.cy + (1.0 - ap) * self._smooth_cy
                self._smooth_area = aa * locked_target.area + (1.0 - aa) * self._smooth_area

            return TrackResult(
                detections=detections,
                locked_target=locked_target,
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=self._smooth_cx,
                smooth_cy=self._smooth_cy,
                smooth_area=self._smooth_area,
            )

        if self._last_seen_ts is None:
            self._last_seen_ts = current_ts

        missing_sec = current_ts - self._last_seen_ts
        target_lost = missing_sec >= self.config.target_lost_timeout_sec
        return TrackResult(
            detections=detections,
            locked_target=None,
            target_lost=target_lost,
            missing_duration_sec=missing_sec,
        )
