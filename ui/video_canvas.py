"""Interactive 60 FPS video canvas with ghost joystick guide, telemetry, and click mapping."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from config import AppConfig
from core.pd_controller import PDOutput
from core.vision_tracker import Detection


class VideoCanvas(QWidget):
    """Displays live/demo video, vehicle boxes, ghost joystick guide, and telemetry."""

    canvas_clicked = Signal(float, float, int, int)  # frame_x, frame_y, frame_w, frame_h

    def __init__(self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()
        self.setMinimumSize(640, 420)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._qimage: Optional[QImage] = None
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._draw_rect: QRectF = QRectF()

        # Telemetry & FSM state for overlays
        self._current_step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._detections: List[Detection] = []
        self._locked_target: Optional[Detection] = None
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._pd_output: Optional[PDOutput] = None
        self._is_tracking: bool = False
        self._critical_overlay_msg: str = ""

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

    def set_tracking_active(self, active: bool) -> None:
        self._is_tracking = active
        if not active:
            self._pd_output = None
        self.update()

    def set_critical_overlay(self, message: str) -> None:
        self._critical_overlay_msg = message
        self.update()

    def update_frame(
        self,
        bgr_frame: Optional[np.ndarray],
        detections: List[Detection],
        locked_target: Optional[Detection],
        pd_output: Optional[PDOutput],
    ) -> None:
        """Store latest frame and telemetry overlays and schedule repaint."""
        self._detections = detections
        self._locked_target = locked_target
        self._pd_output = pd_output

        if bgr_frame is not None and bgr_frame.size > 0:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            # Copy buffer so numpy array can be safely garbage collected.
            self._qimage = QImage(
                rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
            ).copy()
            self._frame_w = w
            self._frame_h = h
        self.update()

    def clear_frame(self) -> None:
        self._qimage = None
        self._frame_w = 0
        self._frame_h = 0
        self._detections = []
        self._locked_target = None
        self._pd_output = None
        self.update()

    # ------------------------------------------------------------------
    # Coordinate Mapping (Widget <-> Frame Pixels)
    # ------------------------------------------------------------------
    def _compute_draw_rect(self) -> QRectF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QRectF(self.rect())

        widget_w = float(self.width())
        widget_h = float(self.height())
        scale = min(widget_w / self._frame_w, widget_h / self._frame_h)
        draw_w = self._frame_w * scale
        draw_h = self._frame_h * scale
        left = (widget_w - draw_w) * 0.5
        top = (widget_h - draw_h) * 0.5
        return QRectF(left, top, draw_w, draw_h)

    def _frame_to_widget(self, fx: float, fy: float) -> QPointF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QPointF(fx, fy)
        r = self._draw_rect
        wx = r.left() + (fx / self._frame_w) * r.width()
        wy = r.top() + (fy / self._frame_h) * r.height()
        return QPointF(wx, wy)

    def _widget_to_frame(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return None
        r = self._draw_rect
        if not r.contains(wx, wy):
            return None
        fx = ((wx - r.left()) / r.width()) * self._frame_w
        fy = ((wy - r.top()) / r.height()) * self._frame_h
        return (fx, fy)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._qimage is not None:
            pos = event.position()
            mapped = self._widget_to_frame(pos.x(), pos.y())
            if mapped is not None:
                self.canvas_clicked.emit(
                    mapped[0], mapped[1], self._frame_w, self._frame_h
                )
        super().mousePressEvent(event)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: ANN001
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0D0D0F"))

        # Subtle Apple Pro-App viewport container
        viewport = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(255, 255, 255, 20), 1))
        painter.setBrush(QColor("#121214"))
        painter.drawRoundedRect(viewport, 14, 14)

        if self._qimage is None:
            self._draw_quick_connect_card(painter)
            if self._critical_overlay_msg:
                self._draw_critical_overlay(painter)
            return

        self._draw_rect = self._compute_draw_rect()
        painter.drawImage(self._draw_rect, self._qimage)

        self._draw_detections(painter)
        self._draw_ghost_or_calibrated_joystick(painter)

        if self._critical_overlay_msg:
            self._draw_critical_overlay(painter)

    def _draw_quick_connect_card(self, painter: QPainter) -> None:
        """Draw Apple-styled 3-step onboarding sheet when no feed exists."""
        card_w = min(520, self.width() - 48)
        card_h = 300
        x = (self.width() - card_w) * 0.5
        y = (self.height() - card_h) * 0.5
        card = QRectF(x, y, card_w, card_h)

        painter.setBrush(QColor("#1C1C1E"))
        painter.setPen(QPen(QColor(255, 255, 255, 24), 1))
        painter.drawRoundedRect(card, 18, 18)

        painter.setPen(QColor("#F5F5F7"))
        painter.setFont(QFont("SF Pro Display", 17, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(x + 28, y + 24, card_w - 56, 32),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Uçuşa Hazırlık",
        )

        painter.setPen(QColor("#98989D"))
        painter.setFont(QFont("SF Pro Text", 12))
        painter.drawText(
            QRectF(x + 28, y + 54, card_w - 56, 22),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Telefonu bağladığınızda canlı kamera görüntüsü burada açılır.",
        )

        steps = [
            ("1", "Nothing Phone 3'ü USB-C ile MacBook'a takın."),
            ("2", "Ekrandaki 'USB Hata Ayıklamaya İzin Ver' onayını verin."),
            ("3", "Telefonu yatay çevirip DJI Fly uygulamasını açın."),
        ]
        for idx, (num, line) in enumerate(steps):
            row_y = y + 96 + idx * 48
            badge_rect = QRectF(x + 28, row_y + 4, 24, 24)
            painter.setBrush(QColor("#0A84FF"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(badge_rect)

            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("SF Pro Text", 11, QFont.Weight.Bold))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, num)

            painter.setPen(QColor("#E5E5EA"))
            painter.setFont(QFont("SF Pro Text", 13))
            painter.drawText(
                QRectF(x + 64, row_y, card_w - 92, 32),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )

        painter.setPen(QColor("#8E8E93"))
        painter.setFont(QFont("SF Pro Text", 11.5))
        painter.drawText(
            QRectF(x + 28, y + card_h - 42, card_w - 56, 24),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Test için üst çubuktan Demo Modu (Video / Görsel Aç) seçebilirsiniz.",
        )

    def _draw_detections(self, painter: QPainter) -> None:
        locked_id = self._locked_target.track_id if self._locked_target else None

        for det in self._detections:
            tl = self._frame_to_widget(det.x1, det.y1)
            br = self._frame_to_widget(det.x2, det.y2)
            box = QRectF(tl, br)

            if locked_id is not None and det.track_id == locked_id:
                # Apple Green precision corner brackets + subtle fill
                green = QColor("#30D158")
                painter.setBrush(QColor(48, 209, 88, 22))
                painter.setPen(QPen(QColor(48, 209, 88, 120), 1.5))
                painter.drawRoundedRect(box, 6, 6)

                corner = min(18.0, box.width() * 0.25, box.height() * 0.25)
                painter.setPen(QPen(green, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                # Top-left, top-right, bottom-left, bottom-right brackets
                for cx, cy, dx, dy in (
                    (box.left(), box.top(), 1, 1),
                    (box.right(), box.top(), -1, 1),
                    (box.left(), box.bottom(), 1, -1),
                    (box.right(), box.bottom(), -1, -1),
                ):
                    painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * corner, cy))
                    painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * corner))

                # Center reticle on locked target
                c = self._frame_to_widget(det.cx, det.cy)
                painter.setPen(QPen(green, 2))
                painter.drawLine(QPointF(c.x() - 10, c.y()), QPointF(c.x() + 10, c.y()))
                painter.drawLine(QPointF(c.x(), c.y() - 10), QPointF(c.x(), c.y() + 10))

                # Dynamic error vector line from frame center to locked target
                frame_center = self._frame_to_widget(
                    self._frame_w * 0.5, self._frame_h * 0.5
                )
                painter.setPen(QPen(QColor(48, 209, 88, 190), 1.8, Qt.PenStyle.DashLine))
                painter.drawLine(frame_center, c)

                # Pill tag above locked box
                tag_rect = QRectF(box.left(), max(8.0, box.top() - 24), 132, 20)
                painter.setBrush(QColor(28, 28, 30, 220))
                painter.setPen(QPen(green, 1))
                painter.drawRoundedRect(tag_rect, 6, 6)
                painter.setPen(QColor("#FFFFFF"))
                painter.setFont(QFont("SF Pro Text", 10, QFont.Weight.DemiBold))
                painter.drawText(
                    tag_rect,
                    Qt.AlignmentFlag.AlignCenter,
                    f"Kilitli #{det.track_id} · {det.label}",
                )
            else:
                amber = QColor("#FFD60A")
                painter.setPen(QPen(QColor(255, 214, 10, 170), 1.4))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(box, 4, 4)
                painter.setPen(amber)
                painter.setFont(QFont("SF Pro Text", 10))
                painter.drawText(
                    QPointF(box.left() + 2, max(14.0, box.top() - 5)),
                    f"#{det.track_id} {det.label}",
                )

    def _draw_ghost_or_calibrated_joystick(self, painter: QPainter) -> None:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return

        scale = self._draw_rect.width() / float(self._frame_w)
        radius_w = self.config.joystick_max_radius_px * scale

        # Step 2 Ghost Overlays before calibration
        if self._current_step == 2:
            if self._flight_mode == "CIRCLE" and self._left_joystick_center is None:
                lx = self._frame_w * self.config.ghost_left_joystick_center_ratio[0]
                ly = self._frame_h * self.config.ghost_left_joystick_center_ratio[1]
                self._draw_ghost_ring(
                    painter, lx, ly, radius_w, "Sol Joystick genellikle buradadır", "#BF5AF2"
                )
            if self._joystick_center is None:
                rx = self._frame_w * self.config.ghost_joystick_center_ratio[0]
                ry = self._frame_h * self.config.ghost_joystick_center_ratio[1]
                self._draw_ghost_ring(
                    painter, rx, ry, radius_w, "Sağ Joystick genellikle buradadır", "#0A84FF"
                )

        # Calibrated Left Joystick (CIRCLE mode)
        if self._flight_mode == "CIRCLE" and self._left_joystick_center is not None:
            ljx, ljy = self._left_joystick_center
            l_touch = (
                (float(self._pd_output.left_touch_x), float(self._pd_output.left_touch_y))
                if (
                    self._is_tracking
                    and self._pd_output is not None
                    and self._pd_output.left_touch_x is not None
                    and self._pd_output.left_touch_y is not None
                )
                else None
            )
            self._draw_calibrated_stick(
                painter, ljx, ljy, radius_w, l_touch, QColor(191, 90, 242, 200), QColor(191, 90, 242, 28)
            )

        # Calibrated Right Joystick
        if self._joystick_center is not None:
            rjx, rjy = self._joystick_center
            r_touch = (
                (float(self._pd_output.touch_x), float(self._pd_output.touch_y))
                if (self._is_tracking and self._pd_output is not None)
                else None
            )
            self._draw_calibrated_stick(
                painter, rjx, rjy, radius_w, r_touch, QColor(10, 132, 255, 200), QColor(10, 132, 255, 28)
            )

    def _draw_ghost_ring(
        self,
        painter: QPainter,
        fx: float,
        fy: float,
        radius_w: float,
        label: str,
        hex_color: str,
    ) -> None:
        gp = self._frame_to_widget(fx, fy)
        c = QColor(hex_color)
        painter.setPen(QPen(c, 2.5, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(c.red(), c.green(), c.blue(), 35))
        painter.drawEllipse(gp, radius_w, radius_w)

        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("SF Pro Display", 11, QFont.Weight.Bold))
        painter.drawText(
            QRectF(gp.x() - 130, gp.y() - radius_w - 34, 260, 28),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )

    def _draw_calibrated_stick(
        self,
        painter: QPainter,
        jcx: float,
        jcy: float,
        radius_w: float,
        touch_pt: Optional[Tuple[float, float]],
        border_color: QColor,
        fill_color: QColor,
    ) -> None:
        jp = self._frame_to_widget(jcx, jcy)
        painter.setPen(QPen(border_color, 2))
        painter.setBrush(fill_color)
        painter.drawEllipse(jp, radius_w, radius_w)

        painter.drawLine(QPointF(jp.x() - 10, jp.y()), QPointF(jp.x() + 10, jp.y()))
        painter.drawLine(QPointF(jp.x(), jp.y() - 10), QPointF(jp.x(), jp.y() + 10))

        if touch_pt is not None:
            tp = self._frame_to_widget(touch_pt[0], touch_pt[1])
            painter.setPen(QPen(QColor("#FF3B30"), 3))
            painter.drawLine(jp, tp)
            painter.setBrush(QColor("#FF3B30"))
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.drawEllipse(tp, 8, 8)

    def _draw_critical_overlay(self, painter: QPainter) -> None:
        painter.fillRect(self.rect(), QColor(255, 69, 58, 185))
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("SF Pro Display", 17, QFont.Weight.DemiBold))
        painter.drawText(
            self.rect().adjusted(36, 36, -36, -36),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._critical_overlay_msg,
        )
