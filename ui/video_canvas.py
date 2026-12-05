"""Minimal RED/DJI Transmission-style video HUD with interactive joystick radius calibration."""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from config import AppConfig
from core.pd_controller import PDOutput
from core.vision_tracker import Detection


class VideoCanvas(QWidget):
    """Minimalist 60 FPS video monitor with corner reticles, gimbal rings, and radius handle."""

    canvas_clicked = Signal(float, float, int, int)  # frame_x, frame_y, frame_w, frame_h
    canvas_roi_selected = Signal(float, float, float, float, int, int)  # x1, y1, x2, y2, fw, fh
    joystick_radius_changed = Signal(str, int)  # "LEFT" or "RIGHT", radius_px

    def __init__(
        self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()
        self.setMinimumSize(640, 420)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

        self._qimage: Optional[QImage] = None
        self._frame_ref: Optional[np.ndarray] = None
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._draw_rect: QRectF = QRectF()

        # Telemetry & FSM state
        self._current_step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._detections: List[Detection] = []
        self._locked_target: Optional[Detection] = None
        self._coasting_pt: Optional[Tuple[float, float]] = None
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._right_radius_px: int = self.config.joystick_max_radius_px
        self._left_radius_px: int = self.config.joystick_max_radius_px
        self._left_joystick_enabled: bool = True
        self._pd_output: Optional[PDOutput] = None
        self._is_tracking: bool = False
        self._is_manual_active: bool = False
        self._manual_sticks: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._calibrating_side: Optional[str] = None
        self._latency_ms: float = 0.0
        self._critical_overlay_msg: str = ""
        self._track_state: str = "LOST"
        self._blur_score: float = 100.0
        self._yaw_search_active: bool = False
        self._rth_state: str = ""
        self._rth_scan_step: int = 0
        self._rth_total_steps: int = 0
        self._pilot_capture_mode: bool = False
        self._pilot_candidate: Optional[Detection] = None
        self._pilot_rejected_candidates: List[Tuple[Detection, str]] = []
        self._pilot_home_locked: bool = False
        self._pilot_saved_flash_ts: float = 0.0
        self._rth_candidate: Optional[Detection] = None
        self._rth_candidate_reason = ""
        self._rth_candidate_confirmed = False
        self._rth_candidate_until = 0.0

        # Handle drag state for interactive radius resizing and ROI box selection
        self._dragging_radius_side: Optional[str] = None
        self._press_widget_pos: Optional[QPointF] = None
        self._drag_current_widget_pos: Optional[QPointF] = None
        self._is_dragging_roi: bool = False

        # Purposeful HUD motion state (no extra QTimer; driven by frame updates)
        self._last_locked_id: Optional[int] = None
        self._lock_flash_ts: float = 0.0
        self._disp_left_touch: Optional[Tuple[float, float]] = None
        self._disp_right_touch: Optional[Tuple[float, float]] = None

    def set_step(self, step: int) -> None:
        self._current_step = step
        self.update()

    def set_flight_mode(self, mode: str) -> None:
        self._flight_mode = mode
        self.update()

    def set_joystick_center(self, center: Optional[Tuple[float, float]]) -> None:
        self._joystick_center = center
        self.update()

    def set_left_joystick_center(self, center: Optional[Tuple[float, float]]) -> None:
        self._left_joystick_center = center
        self.update()

    def set_joystick_radii(self, left_radius: int, right_radius: int) -> None:
        self._left_radius_px = left_radius
        self._right_radius_px = right_radius
        self.update()

    def set_left_joystick_enabled(self, enabled: bool) -> None:
        self._left_joystick_enabled = enabled

    def set_tracking_active(self, active: bool) -> None:
        self._is_tracking = active
        if not active:
            self._pd_output = None
        self.update()

    def set_manual_active(self, active: bool) -> None:
        self._is_manual_active = active
        self.update()

    def set_manual_sticks(self, lx: float, ly: float, rx: float, ry: float) -> None:
        self._manual_sticks = (lx, ly, rx, ry)
        self.update()

    def set_calibrating_side(self, side: Optional[str]) -> None:
        self._calibrating_side = side
        self.update()

    def set_critical_overlay(self, message: str) -> None:
        self._critical_overlay_msg = message
        self.update()

    def set_pilot_capture_state(
        self,
        capture_mode: bool,
        candidate: Optional[Detection],
        home_locked: bool,
        flash_saved: bool = False,
        rejected_candidates: Optional[List[Tuple[Detection, str]]] = None,
    ) -> None:
        self._pilot_capture_mode = capture_mode
        self._pilot_candidate = candidate
        self._pilot_rejected_candidates = list(rejected_candidates) if rejected_candidates else []
        self._pilot_home_locked = home_locked
        if flash_saved:
            self._pilot_saved_flash_ts = time.perf_counter()
        self.update()

    def set_rth_candidate(self, candidate: Optional[Detection], reason: str = "", confirmed: bool = False, duration: float = 0.0) -> None:
        self._rth_candidate = candidate
        self._rth_candidate_reason = reason
        self._rth_candidate_confirmed = confirmed
        self._rth_candidate_until = time.monotonic() + duration if candidate is not None and duration > 0 else 0.0
        if self._rth_candidate_until:
            QTimer.singleShot(int(duration * 1000) + 1, self.update)
        self.update()

    def update_frame(
        self,
        bgr_frame: Optional[np.ndarray],
        detections: List[Detection],
        locked_target: Optional[Detection],
        pd_output: Optional[PDOutput],
        latency_ms: float = 0.0,
        coasting_pt: Optional[Tuple[float, float]] = None,
        track_state: str = "LOST",
        blur_score: float = 100.0,
        yaw_search_active: bool = False,
        rth_state: str = "",
        rth_scan_step: int = 0,
        rth_total_steps: int = 0,
    ) -> None:
        self._detections = detections
        new_locked_id = locked_target.track_id if locked_target is not None else None
        if new_locked_id is not None and new_locked_id != self._last_locked_id:
            self._lock_flash_ts = time.perf_counter()
        self._last_locked_id = new_locked_id
        self._locked_target = locked_target
        self._coasting_pt = coasting_pt
        self._pd_output = pd_output
        self._latency_ms = latency_ms
        self._track_state = track_state
        self._blur_score = blur_score
        self._yaw_search_active = yaw_search_active
        self._rth_state = rth_state
        self._rth_scan_step = rth_scan_step
        self._rth_total_steps = rth_total_steps

        if bgr_frame is not None and bgr_frame.size > 0:
            h, w = bgr_frame.shape[:2]
            bgr_fmt = getattr(QImage.Format, "Format_BGR888", None)
            if bgr_fmt is not None and bgr_frame.ndim == 3 and bgr_frame.shape[2] == 3:
                buf = bgr_frame if bgr_frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr_frame)
                self._frame_ref = buf
                self._qimage = QImage(buf.data, w, h, buf.strides[0], bgr_fmt)
            else:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                self._frame_ref = rgb
                self._qimage = QImage(
                    rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888
                )
            self._frame_w = w
            self._frame_h = h
        self.update()

    def clear_frame(self) -> None:
        self._qimage = None
        self._frame_ref = None
        self._frame_w = 0
        self._frame_h = 0
        self._detections = []
        self._rth_candidate = None
        self._locked_target = None
        self._pd_output = None
        self.update()

    # ------------------------------------------------------------------
    # Coordinate Mapping
    # ------------------------------------------------------------------
    def _compute_draw_rect(self) -> QRectF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QRectF(self.rect())
        widget_w = float(self.width())
        widget_h = float(self.height())
        scale = min(widget_w / self._frame_w, widget_h / self._frame_h)
        draw_w = self._frame_w * scale
        draw_h = self._frame_h * scale
        return QRectF(
            (widget_w - draw_w) * 0.5, (widget_h - draw_h) * 0.5, draw_w, draw_h
        )

    def _frame_to_widget(self, fx: float, fy: float) -> QPointF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QPointF(fx, fy)
        r = self._draw_rect
        return QPointF(
            r.left() + (fx / self._frame_w) * r.width(),
            r.top() + (fy / self._frame_h) * r.height(),
        )

    def _widget_to_frame(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return None
        r = self._draw_rect
        if not r.contains(wx, wy):
            return None
        return (
            ((wx - r.left()) / r.width()) * self._frame_w,
            ((wy - r.top()) / r.height()) * self._frame_h,
        )

    def _hit_test_radius_handle(self, wx: float, wy: float) -> Optional[str]:
        """Return 'LEFT' or 'RIGHT' if cursor is near the circumference resize handle."""
        if self._frame_w <= 0:
            return None
        scale = self._draw_rect.width() / float(self._frame_w)
        for side, center, rad in (
            ("LEFT", self._left_joystick_center, self._left_radius_px),
            ("RIGHT", self._joystick_center, self._right_radius_px),
        ):
            if side == "LEFT" and not self._left_joystick_enabled:
                continue
            if center is None:
                continue
            hp = self._frame_to_widget(center[0] + rad, center[1])
            dist = math.hypot(wx - hp.x(), wy - hp.y())
            if dist <= max(12.0, 10.0 * scale):
                return side
        return None

    def _nearest_calibrated_side(self, fx: float, fy: float) -> Optional[str]:
        best_side: Optional[str] = None
        best_dist = float("inf")
        for side, center in (
            ("LEFT", self._left_joystick_center),
            ("RIGHT", self._joystick_center),
        ):
            if side == "LEFT" and not self._left_joystick_enabled:
                continue
            if center is None:
                continue
            d = math.hypot(fx - center[0], fy - center[1])
            if d < best_dist:
                best_dist = d
                best_side = side
        return best_side

    # ------------------------------------------------------------------
    # Mouse & Wheel Events (Click + Drag Handle + Wheel Resize)
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._qimage is not None:
            pos = event.position()
            handle_side = self._hit_test_radius_handle(pos.x(), pos.y())
            if handle_side is not None:
                self._dragging_radius_side = handle_side
                return

            self._press_widget_pos = pos
            self._drag_current_widget_pos = pos
            self._is_dragging_roi = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_radius_side is not None and self._qimage is not None:
            mapped = self._widget_to_frame(event.position().x(), event.position().y())
            if mapped is not None:
                center = (
                    self._left_joystick_center
                    if self._dragging_radius_side == "LEFT"
                    else self._joystick_center
                )
                if center is not None:
                    new_r = int(round(math.hypot(mapped[0] - center[0], mapped[1] - center[1])))
                    new_r = max(
                        self.config.min_joystick_radius_px,
                        min(self.config.max_joystick_radius_px_limit, new_r),
                    )
                    if self._dragging_radius_side == "LEFT":
                        self._left_radius_px = new_r
                    else:
                        self._right_radius_px = new_r
                    self.joystick_radius_changed.emit(self._dragging_radius_side, new_r)
                    self.update()
            return

        if self._press_widget_pos is not None and self._qimage is not None:
            pos = event.position()
            if math.hypot(pos.x() - self._press_widget_pos.x(), pos.y() - self._press_widget_pos.y()) >= 10.0:
                self._is_dragging_roi = True
                self._drag_current_widget_pos = pos
                self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_radius_side is not None:
            self._dragging_radius_side = None
            super().mouseReleaseEvent(event)
            return

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._press_widget_pos is not None
            and self._qimage is not None
        ):
            press_pos = self._press_widget_pos
            drag_pos = self._drag_current_widget_pos
            is_roi = self._is_dragging_roi
            self._press_widget_pos = None
            self._drag_current_widget_pos = None
            self._is_dragging_roi = False

            if is_roi and drag_pos is not None:
                p1 = self._widget_to_frame(press_pos.x(), press_pos.y())
                p2 = self._widget_to_frame(drag_pos.x(), drag_pos.y())
                if p1 is not None and p2 is not None:
                    if abs(p2[0] - p1[0]) >= 20.0 and abs(p2[1] - p1[1]) >= 20.0:
                        self.canvas_roi_selected.emit(
                            min(p1[0], p2[0]),
                            min(p1[1], p2[1]),
                            max(p1[0], p2[0]),
                            max(p1[1], p2[1]),
                            self._frame_w,
                            self._frame_h,
                        )
            else:
                mapped = self._widget_to_frame(press_pos.x(), press_pos.y())
                if mapped is not None:
                    self.canvas_clicked.emit(
                        mapped[0], mapped[1], self._frame_w, self._frame_h
                    )
            self.update()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Adjust nearest calibrated joystick radius (10..500 px) via mouse wheel."""
        if self._qimage is None:
            return
        mapped = self._widget_to_frame(event.position().x(), event.position().y())
        if mapped is None:
            return
        side = self._nearest_calibrated_side(mapped[0], mapped[1])
        if side is None:
            return

        delta = 4 if event.angleDelta().y() > 0 else -4
        cur = self._left_radius_px if side == "LEFT" else self._right_radius_px
        new_r = max(
            self.config.min_joystick_radius_px,
            min(self.config.max_joystick_radius_px_limit, cur + delta),
        )
        if new_r != cur:
            if side == "LEFT":
                self._left_radius_px = new_r
            else:
                self._right_radius_px = new_r
            self.joystick_radius_changed.emit(side, new_r)
            self.update()

    # ------------------------------------------------------------------
    # Minimal HUD Rendering
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: ANN001
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0D0E11"))

        if self._qimage is None:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._draw_quick_connect_card(painter)
        else:
            self._draw_rect = self._compute_draw_rect()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self._draw_rect, self._qimage)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._draw_minimal_reticles(painter)
            self._draw_gimbal_rings(painter)
            if (
                self._is_dragging_roi
                and self._press_widget_pos is not None
                and self._drag_current_widget_pos is not None
            ):
                sel_rect = QRectF(
                    self._press_widget_pos, self._drag_current_widget_pos
                ).normalized()
                painter.setPen(QPen(QColor("#0A84FF"), 1.5, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(10, 132, 255, 25))
                painter.drawRect(sel_rect)
            self._draw_status_capsule(painter)

        # Outer 1.5px status border with subtle active tracking pulse
        now_t = time.perf_counter()
        pulse = 0.5 + 0.5 * math.sin(now_t * 4.2)
        if self._is_tracking:
            border_alpha = int(185 + 70 * pulse)
            border_pen = QPen(QColor(10, 132, 255, border_alpha), 1.5)
        else:
            border_pen = QPen(QColor(255, 255, 255, 31), 1.0)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)

        if self._critical_overlay_msg:
            self._draw_critical_overlay(painter)

    def _draw_quick_connect_card(self, painter: QPainter) -> None:
        card_w = min(500, self.width() - 48)
        card_h = 220
        x = (self.width() - card_w) * 0.5
        y = (self.height() - card_h) * 0.5
        card = QRectF(x, y, card_w, card_h)

        painter.setBrush(QColor(24, 26, 31, 224))
        painter.setPen(QPen(QColor(255, 255, 255, 20), 1))
        painter.drawRoundedRect(card, 10, 10)

        # 1.5px monochrome USB-link icon + subtle standby link pulse
        pulse = 0.5 + 0.5 * math.sin(time.perf_counter() * 3.0)
        painter.setPen(QPen(QColor("#0A84FF"), 1.5))
        painter.drawRoundedRect(QRectF(x + 24, y + 24, 18, 12), 2, 2)
        painter.drawLine(QPointF(x + 42, y + 30), QPointF(x + 50, y + 30))
        painter.setBrush(QColor(10, 132, 255, int(90 + 165 * pulse)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(card.right() - 26, y + 30), 3.5 + 1.5 * pulse, 3.5 + 1.5 * pulse)

        painter.setPen(QColor("#F5F5F7"))
        painter.setFont(QFont("SF Pro Text", 14, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(x + 58, y + 18, card_w - 82, 24),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Bağlantı Bekleniyor",
        )

        steps = [
            "1. Nothing Phone 3 cihazını USB-C kablosuyla bağlayın.",
            "2. Telefon ekranında USB Hata Ayıklama iznini onaylayın.",
            "3. Telefonu yatay çevirip DJI Fly uygulamasını açın.",
        ]
        painter.setPen(QColor("#A1A1AA"))
        painter.setFont(QFont("SF Pro Text", 12, QFont.Weight.Medium))
        for idx, line in enumerate(steps):
            painter.drawText(
                QRectF(x + 24, y + 66 + idx * 34, card_w - 48, 26),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )

        painter.setPen(QColor("#71717A"))
        painter.setFont(QFont("SF Pro Text", 11))
        painter.drawText(
            QRectF(x + 24, y + card_h - 36, card_w - 48, 22),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Çevrimdışı test için üst çubuktan Demo Video (.mp4) açabilirsiniz.",
        )

    def _draw_status_capsule(self, painter: QPainter) -> None:
        if self._rth_state:
            if self._rth_state == "STEP_SCAN":
                mode_str = f"RTH STEP_SCAN {self._rth_scan_step}/{self._rth_total_steps}"
                dot_color = QColor("#0A84FF")
            elif self._rth_state == "VISUAL_APPROACH":
                mode_str = "RTH APPROACH"
                dot_color = QColor("#FF9F0A")
            elif self._rth_state == "CLIMB_SAFE":
                mode_str = "RTH CLIMB"
                dot_color = QColor("#0A84FF")
            else:
                mode_str = f"RTH {self._rth_state}"
                dot_color = QColor("#30D158")
        elif self._is_tracking:
            if self._yaw_search_active:
                mode_str = "YAW SEARCH"
                dot_color = QColor("#0A84FF")
            elif self._track_state == "VISUAL_FALLBACK":
                mode_str = "VISUAL FALLBACK"
                dot_color = QColor("#FF9F0A")
            elif self._track_state == "KALMAN_COAST":
                mode_str = "COAST"
                dot_color = QColor("#FFD60A")
            elif (
                self._track_state == "LOCKED"
                and self._blur_score < self.config.blur_low_threshold
            ):
                mode_str = "BLUR COMP"
                dot_color = QColor("#FFB300")
            elif self._track_state == "LOCKED":
                mode_str = "LOCKED"
                dot_color = QColor("#30D158")
            else:
                mode_str = self._flight_mode
                dot_color = QColor("#0A84FF")
        elif self._is_manual_active:
            mode_str = "MANUAL"
            dot_color = QColor("#FF9F0A")
        else:
            mode_str = "STANDBY"
            dot_color = QColor("#30D158")

        text = f"{mode_str}  •  {self._latency_ms:.0f} ms"
        capsule = QRectF(
            self._draw_rect.left() + 14, self._draw_rect.top() + 14, 210, 28
        )
        painter.setBrush(QColor(24, 26, 31, 215))
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawRoundedRect(capsule, 6, 6)

        painter.setBrush(dot_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(capsule.left() + 14, capsule.center().y()), 3.5, 3.5)

        painter.setPen(QColor("#F5F5F7"))
        painter.setFont(QFont("Menlo", 11, QFont.Weight.Medium))
        painter.drawText(
            capsule.adjusted(24, 0, -8, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )

        if self._pilot_home_locked:
            home_rect = QRectF(capsule.right() + 8, capsule.top(), 116, 28)
            painter.setBrush(QColor(48, 209, 88, 38))
            painter.setPen(QPen(QColor("#30D158"), 1))
            painter.drawRoundedRect(home_rect, 6, 6)
            painter.setPen(QColor("#30D158"))
            painter.setFont(QFont("Menlo", 10, QFont.Weight.DemiBold))
            painter.drawText(home_rect, Qt.AlignmentFlag.AlignCenter, "HOME LOCKED")

    def _draw_minimal_reticles(self, painter: QPainter) -> None:
        locked_id = self._locked_target.track_id if self._locked_target else None
        now_t = time.perf_counter()
        pulse = 0.5 + 0.5 * math.sin(now_t * 5.0)
        flash_dt = now_t - self._lock_flash_ts
        flash_expand = max(0.0, (1.0 - flash_dt / 0.28)) * 10.0 if flash_dt < 0.28 else 0.0

        for det in self._detections:
            tl = self._frame_to_widget(det.x1, det.y1)
            br = self._frame_to_widget(det.x2, det.y2)
            r = QRectF(tl, br)
            is_locked = locked_id is not None and det.track_id == locked_id
            is_visual = "(Gorsel)" in det.label

            if is_locked:
                if flash_expand > 0.0:
                    r = r.adjusted(-flash_expand, -flash_expand, flash_expand, flash_expand)
                color = QColor("#FF9F0A") if is_visual else QColor(10, 132, 255, int(195 + 60 * pulse))
                width = 2.0
            else:
                color = QColor(255, 255, 255, 115)
                width = 1.0
            corner = min(14.0, r.width() * 0.25, r.height() * 0.25)

            pen_style = Qt.PenStyle.DashLine if (is_locked and is_visual) else Qt.PenStyle.SolidLine
            painter.setPen(QPen(color, width, pen_style))
            # Top-left, Top-right, Bottom-left, Bottom-right corner brackets
            painter.drawLine(QPointF(r.left(), r.top()), QPointF(r.left() + corner, r.top()))
            painter.drawLine(QPointF(r.left(), r.top()), QPointF(r.left(), r.top() + corner))
            painter.drawLine(QPointF(r.right(), r.top()), QPointF(r.right() - corner, r.top()))
            painter.drawLine(QPointF(r.right(), r.top()), QPointF(r.right(), r.top() + corner))
            painter.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.left() + corner, r.bottom()))
            painter.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.left(), r.bottom() - corner))
            painter.drawLine(QPointF(r.right(), r.bottom()), QPointF(r.right() - corner, r.bottom()))
            painter.drawLine(QPointF(r.right(), r.bottom()), QPointF(r.right(), r.bottom() - corner))

            if is_locked:
                c = self._frame_to_widget(det.cx, det.cy)
                painter.setPen(QPen(color, 1.5))
                painter.drawLine(QPointF(c.x() - 7, c.y()), QPointF(c.x() + 7, c.y()))
                painter.drawLine(QPointF(c.x(), c.y() - 7), QPointF(c.x(), c.y() + 7))

                painter.setFont(QFont("Menlo", 10, QFont.Weight.DemiBold))
                label_txt = (
                    "ROI"
                    if det.label == "ROI"
                    else f"ID {det.track_id:02d} • {det.label} • {int(round(det.conf * 100))}%"
                )
                painter.drawText(
                    QPointF(r.left(), max(16.0, r.top() - 6)),
                    label_txt,
                )

        if self._rth_candidate is not None and (not self._rth_candidate_until or time.monotonic() < self._rth_candidate_until):
            candidate = self._rth_candidate
            rect = QRectF(self._frame_to_widget(candidate.x1, candidate.y1), self._frame_to_widget(candidate.x2, candidate.y2))
            color = QColor("#30D158" if self._rth_candidate_confirmed else "#FFD60A")
            painter.setPen(QPen(color, 3.0, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            painter.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
            label = "HOME · Pilot onaylandı" if self._rth_candidate_confirmed else "Pilot adayı"
            painter.drawText(QPointF(rect.left(), max(16.0, rect.top() - 6)), f"{label} · {self._rth_candidate_reason}")

        if self._pilot_capture_mode:
            for rc, reason in self._pilot_rejected_candidates:
                r_rect = QRectF(
                    self._frame_to_widget(rc.x1, rc.y1),
                    self._frame_to_widget(rc.x2, rc.y2),
                )
                painter.setPen(QPen(QColor("#FF9F0A"), 2.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(r_rect)
                painter.setFont(QFont("Menlo", 9, QFont.Weight.DemiBold))
                painter.drawText(
                    QPointF(r_rect.left(), max(16.0, r_rect.top() - 6)),
                    reason,
                )

        if self._pilot_capture_mode and self._pilot_candidate is not None:
            pc = self._pilot_candidate
            p_rect = QRectF(
                self._frame_to_widget(pc.x1, pc.y1),
                self._frame_to_widget(pc.x2, pc.y2),
            )
            flash_active = (time.perf_counter() - self._pilot_saved_flash_ts) < 1.5
            p_color = QColor("#30D158") if flash_active else QColor("#FFD60A")
            painter.setPen(QPen(p_color, 3.0, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(p_rect)
            painter.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
            conf_pct = int(round(float(getattr(pc, "conf", 0.0)) * 100))
            painter.drawText(
                QPointF(p_rect.left(), max(16.0, p_rect.top() - 6)),
                f"PILOT ADAYI (%{conf_pct})",
            )

        if self._locked_target is None and self._coasting_pt is not None:
            cp = self._frame_to_widget(self._coasting_pt[0], self._coasting_pt[1])
            coast_pen = QPen(QColor(255, 159, 10, int(150 + 105 * pulse)), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(coast_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(cp, 16.0 + 4.0 * pulse, 16.0 + 4.0 * pulse)
            painter.drawLine(QPointF(cp.x() - 10, cp.y()), QPointF(cp.x() + 10, cp.y()))
            painter.drawLine(QPointF(cp.x(), cp.y() - 10), QPointF(cp.x(), cp.y() + 10))
            painter.setFont(QFont("Menlo", 10, QFont.Weight.DemiBold))
            painter.drawText(QPointF(cp.x() - 28, max(16.0, cp.y() - 24)), "COASTING")

    def _draw_gimbal_rings(self, painter: QPainter) -> None:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return

        scale = self._draw_rect.width() / float(self._frame_w)

        # Ghost guides in Step 2 or when explicitly calibrating a side
        show_left_ghost = (
            self._calibrating_side == "LEFT"
            or (self._current_step == 2 and self._left_joystick_center is None)
        )
        show_right_ghost = (
            self._calibrating_side == "RIGHT"
            or (self._current_step == 2 and self._joystick_center is None)
        )
        if show_left_ghost and self._left_joystick_center is None:
            self._draw_ghost_ring(
                painter,
                self._frame_w * self.config.ghost_left_joystick_center_ratio[0],
                self._frame_h * self.config.ghost_left_joystick_center_ratio[1],
                self._left_radius_px * scale,
                "Sol Çubuk",
            )
        if show_right_ghost and self._joystick_center is None:
            self._draw_ghost_ring(
                painter,
                self._frame_w * self.config.ghost_joystick_center_ratio[0],
                self._frame_h * self.config.ghost_joystick_center_ratio[1],
                self._right_radius_px * scale,
                "Sağ Çubuk",
            )

        lx, ly, rx, ry = self._manual_sticks
        outer_ring_w = (self._frame_h * self.config.joystick_outer_ring_height_ratio) * scale

        if self._left_joystick_center is not None:
            if (
                self._is_tracking
                and self._pd_output is not None
                and self._pd_output.left_touch_x is not None
                and self._pd_output.left_touch_y is not None
            ):
                l_touch: Optional[Tuple[float, float]] = (
                    float(self._pd_output.left_touch_x),
                    float(self._pd_output.left_touch_y),
                )
                l_color = QColor("#0A84FF")
            elif not self._is_tracking and (lx != 0.0 or ly != 0.0):
                l_touch = (
                    self._left_joystick_center[0] + lx * self._left_radius_px,
                    self._left_joystick_center[1] + ly * self._left_radius_px,
                )
                l_color = QColor("#FF453A")
            else:
                l_touch = None
                l_color = QColor("#0A84FF")

            self._disp_left_touch = self._lerp_pt(self._disp_left_touch, l_touch)
            self._draw_gimbal_ring(
                painter,
                self._left_joystick_center[0],
                self._left_joystick_center[1],
                self._left_radius_px * scale,
                self._disp_left_touch,
                l_color,
                outer_radius_w=outer_ring_w,
                enabled=self._left_joystick_enabled,
            )

        if self._joystick_center is not None:
            if self._is_tracking and self._pd_output is not None:
                r_touch: Optional[Tuple[float, float]] = (
                    float(self._pd_output.touch_x),
                    float(self._pd_output.touch_y),
                )
                r_color = QColor("#0A84FF")
            elif not self._is_tracking and (rx != 0.0 or ry != 0.0):
                r_touch = (
                    self._joystick_center[0] + rx * self._right_radius_px,
                    self._joystick_center[1] + ry * self._right_radius_px,
                )
                r_color = QColor("#FF453A")
            else:
                r_touch = None
                r_color = QColor("#0A84FF")

            self._disp_right_touch = self._lerp_pt(self._disp_right_touch, r_touch)
            self._draw_gimbal_ring(
                painter,
                self._joystick_center[0],
                self._joystick_center[1],
                self._right_radius_px * scale,
                self._disp_right_touch,
                r_color,
                outer_radius_w=outer_ring_w,
                enabled=True,
            )

    @staticmethod
    def _lerp_pt(
        prev: Optional[Tuple[float, float]], target: Optional[Tuple[float, float]]
    ) -> Optional[Tuple[float, float]]:
        if target is None:
            return None
        if prev is None:
            return target
        return (prev[0] + 0.40 * (target[0] - prev[0]), prev[1] + 0.40 * (target[1] - prev[1]))

    def _draw_ghost_ring(
        self, painter: QPainter, fx: float, fy: float, radius_w: float, label: str
    ) -> None:
        gp = self._frame_to_widget(fx, fy)
        painter.setPen(QPen(QColor(255, 255, 255, 90), 1.0, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(255, 255, 255, 10))
        painter.drawEllipse(gp, radius_w, radius_w)
        painter.setPen(QColor("#A1A1AA"))
        painter.setFont(QFont("SF Pro Text", 10, QFont.Weight.Medium))
        painter.drawText(
            QRectF(gp.x() - 70, gp.y() - radius_w - 22, 140, 18),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )

    def _draw_gimbal_ring(
        self,
        painter: QPainter,
        jcx: float,
        jcy: float,
        radius_w: float,
        touch_pt: Optional[Tuple[float, float]],
        stick_color: Optional[QColor] = None,
        outer_radius_w: Optional[float] = None,
        enabled: bool = True,
    ) -> None:
        jp = self._frame_to_widget(jcx, jcy)
        if outer_radius_w is not None and outer_radius_w > 0:
            outer_alpha = 45 if enabled else 18
            painter.setPen(QPen(QColor(255, 255, 255, outer_alpha), 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(jp, outer_radius_w, outer_radius_w)

        ring_alpha = 85 if enabled else 28
        painter.setPen(QPen(QColor(255, 255, 255, ring_alpha), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(jp, radius_w, radius_w)

        # Center + crosshair
        painter.drawLine(QPointF(jp.x() - 6, jp.y()), QPointF(jp.x() + 6, jp.y()))
        painter.drawLine(QPointF(jp.x(), jp.y() - 6), QPointF(jp.x(), jp.y() + 6))

        if enabled:
            # Circumference resize handle (right edge)
            hp = QPointF(jp.x() + radius_w, jp.y())
            painter.setBrush(QColor("#F5F5F7"))
            painter.setPen(QPen(QColor("#0D0E11"), 1.0))
            painter.drawEllipse(hp, 4.0, 4.0)

        # Live stick vector
        if touch_pt is not None:
            sc = stick_color or QColor("#0A84FF")
            tp = self._frame_to_widget(touch_pt[0], touch_pt[1])
            painter.setPen(QPen(sc, 1.5))
            painter.drawLine(jp, tp)
            painter.setBrush(sc)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(tp, 4.5, 4.5)

    def _draw_critical_overlay(self, painter: QPainter) -> None:
        painter.fillRect(self.rect(), QColor(255, 69, 58, 185))
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("SF Pro Text", 15, QFont.Weight.DemiBold))
        painter.drawText(
            self.rect().adjusted(32, 32, -32, -32),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._critical_overlay_msg,
        )
