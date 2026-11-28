"""Right-hand 4-stage guided wizard, live HealthGuard banner, and Safe Mode / PD controls."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig
from core.health_guard import Alert


class WizardPanel(QWidget):
    """4-step FSM wizard with live alert banner, beginner safe mode, and PD sliders."""

    recalibrate_requested = Signal()
    toggle_tracking_requested = Signal()
    safe_mode_changed = Signal(bool)
    pd_params_changed = Signal(float, float, float, float)  # kp_roll, kp_pitch, kd_scale, speed_pct
    flight_mode_changed = Signal(str)  # "FOLLOW" or "CIRCLE"
    orbit_params_changed = Signal(int, float)  # direction (+1/-1), speed_pct (0.15..0.60)

    def __init__(self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()

        self._current_step: int = 1
        self._is_tracking: bool = False
        self._blink_on: bool = False

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(450)
        self._blink_timer.timeout.connect(self._on_blink_tick)

        self._build_ui()
        self.set_step(1)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # 1. Dynamic HealthGuard Banner
        self.alert_frame = QFrame()
        self.alert_frame.setObjectName("AlertBanner")
        alert_layout = QVBoxLayout(self.alert_frame)
        alert_layout.setContentsMargins(12, 10, 12, 10)
        alert_layout.setSpacing(4)

        self.alert_title = QLabel("Sistem Başlatılıyor...")
        self.alert_title.setStyleSheet("font-weight: bold; font-size: 13px; color: #FFFFFF;")
        self.alert_body = QLabel("")
        self.alert_body.setWordWrap(True)
        self.alert_body.setStyleSheet("font-size: 12px; color: #E2E8F0;")
        alert_layout.addWidget(self.alert_title)
        alert_layout.addWidget(self.alert_body)
        root.addWidget(self.alert_frame)

        # 1b. Flight Mode Selector Card (Follow vs Circle/Orbit)
        mode_card = QFrame()
        mode_card.setStyleSheet(
            "QFrame { background: #141B29; border: 1px solid #2D3B55; border-radius: 10px; }"
        )
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.setContentsMargins(10, 8, 10, 8)
        mode_layout.setSpacing(6)

        mode_title = QLabel("Uçuş Modu Seçimi")
        mode_title.setStyleSheet("font-weight: bold; font-size: 12px; color: #38BDF8; border: none;")
        mode_layout.addWidget(mode_title)

        mode_btn_row = QHBoxLayout()
        self.follow_mode_btn = QPushButton("Takip (Follow)")
        self.follow_mode_btn.setCheckable(True)
        self.follow_mode_btn.setChecked(True)
        self.circle_mode_btn = QPushButton("Etrafında Dön (Circle)")
        self.circle_mode_btn.setCheckable(True)
        self.follow_mode_btn.clicked.connect(lambda: self._select_flight_mode("FOLLOW"))
        self.circle_mode_btn.clicked.connect(lambda: self._select_flight_mode("CIRCLE"))
        mode_btn_row.addWidget(self.follow_mode_btn)
        mode_btn_row.addWidget(self.circle_mode_btn)
        mode_layout.addLayout(mode_btn_row)

        # Circle-only controls (Direction & Orbit Speed)
        self.orbit_controls = QWidget()
        self.orbit_controls.setVisible(False)
        orbit_l = QVBoxLayout(self.orbit_controls)
        orbit_l.setContentsMargins(0, 4, 0, 0)
        orbit_l.setSpacing(6)

        dir_row = QHBoxLayout()
        self.orbit_left_btn = QPushButton("↺ Sola Dön")
        self.orbit_left_btn.setCheckable(True)
        self.orbit_right_btn = QPushButton("↻ Sağa Dön")
        self.orbit_right_btn.setCheckable(True)
        self.orbit_right_btn.setChecked(True)
        self.orbit_left_btn.clicked.connect(lambda: self._select_orbit_dir(-1))
        self.orbit_right_btn.clicked.connect(lambda: self._select_orbit_dir(1))
        dir_row.addWidget(self.orbit_left_btn)
        dir_row.addWidget(self.orbit_right_btn)
        orbit_l.addLayout(dir_row)

        self.orbit_speed_slider, self.orbit_speed_lbl = self._add_slider(
            orbit_l,
            "Dönüş Hızı (%)",
            int(self.config.orbit_min_speed_pct * 100),
            int(self.config.orbit_max_speed_pct * 100),
            int(self.config.orbit_speed_pct_default * 100),
        )
        self.orbit_speed_slider.valueChanged.connect(self._emit_orbit_params)
        mode_layout.addWidget(self.orbit_controls)
        root.addWidget(mode_card)
        self._update_mode_button_styles("FOLLOW", 1)

        # 2. Step Cards (4-Stage FSM)
        self.step1_card = self._make_step_card(
            "ADIM 1: Donanım Bağlantısı",
            "Nothing Phone 3'ü USB-C ile bağlayın ve 'USB Hata Ayıklamaya İzin Ver' onayını verin. DualSense'i MacBook'a bağlayın.",
        )
        badge_row = QHBoxLayout()
        self.phone_badge = QLabel("Telefon: Bekleniyor")
        self.ds_badge = QLabel("DualSense: Bekleniyor")
        badge_row.addWidget(self.phone_badge)
        badge_row.addWidget(self.ds_badge)
        self.step1_card.layout().addLayout(badge_row)
        root.addWidget(self.step1_card)

        self.step2_card = self._make_step_card(
            "ADIM 2: Sanal Joystick Kalibrasyonu",
            "Telefonu yatay tutun ve DJI Fly'ı açın. Sol görüntüdeki SAĞ SANAL JOYSTICK merkezine bir kez tıklayın.",
        )
        self.step2_desc_lbl = self.step2_card.findChild(QLabel, "StepDesc")
        self.recalibrate_btn = QPushButton("Sıfırla / Yeniden Kalibre Et")
        self.recalibrate_btn.setStyleSheet(
            "QPushButton { background: #1E293B; color: #E2E8F0; border: 1px solid #475569; "
            "border-radius: 6px; padding: 6px 10px; font-weight: bold; }"
            "QPushButton:hover { background: #334155; }"
        )
        self.recalibrate_btn.clicked.connect(self.recalibrate_requested.emit)
        self.step2_card.layout().addWidget(self.recalibrate_btn)
        root.addWidget(self.step2_card)

        self.step3_card = self._make_step_card(
            "ADIM 3: Kalkış ve Hedef Kilidi",
            "DualSense ile dronu 3-4 metre yüksekliğe kaldırın. Ardından sol ekranda takip edilecek arabanın üzerine tıklayın.",
        )
        root.addWidget(self.step3_card)

        self.step4_card = self._make_step_card(
            "ADIM 4: Otonom Takip Kontrolü",
            "SPACE tuşuna basarak takibi başlatın. Kontrolü devralmak için DualSense çubuğuna dokunun.",
        )
        self.start_tracking_btn = QPushButton("OTONOM TAKİBİ BAŞLAT (SPACE)")
        self.start_tracking_btn.setMinimumHeight(44)
        self.start_tracking_btn.setStyleSheet(
            "QPushButton { background: #16A34A; color: #FFFFFF; border-radius: 8px; "
            "font-size: 13px; font-weight: bold; padding: 8px; }"
            "QPushButton:hover { background: #15803D; }"
            "QPushButton:disabled { background: #334155; color: #94A3B8; }"
        )
        self.start_tracking_btn.clicked.connect(self.toggle_tracking_requested.emit)

        self.active_banner = QLabel(
            "OTONOM TAKİP AKTİF — Müdahale için DualSense çubuğuna dokunun"
        )
        self.active_banner.setWordWrap(True)
        self.active_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_banner.setVisible(False)
        self.step4_card.layout().addWidget(self.start_tracking_btn)
        self.step4_card.layout().addWidget(self.active_banner)
        root.addWidget(self.step4_card)

        root.addStretch(1)

        # 3. Beginner Safe Mode & Collapsible PD Tuning
        safe_box = QFrame()
        safe_box.setStyleSheet(
            "QFrame { background: #141B29; border: 1px solid #2D3B55; border-radius: 10px; }"
        )
        safe_layout = QVBoxLayout(safe_box)
        safe_layout.setContentsMargins(10, 10, 10, 10)
        safe_layout.setSpacing(6)

        self.safe_mode_cb = QCheckBox("Acemi Güvenli Modu (%50 Hız Kilidi)")
        self.safe_mode_cb.setChecked(self.config.safe_mode_enabled_default)
        self.safe_mode_cb.setStyleSheet(
            "QCheckBox { color: #FACC15; font-weight: bold; font-size: 12px; }"
        )
        self.safe_mode_cb.toggled.connect(self._on_safe_mode_toggled)
        safe_layout.addWidget(self.safe_mode_cb)

        self.tuning_toggle_btn = QPushButton("▸ Gelişmiş PD İnce Ayarları")
        self.tuning_toggle_btn.setCheckable(True)
        self.tuning_toggle_btn.setStyleSheet(
            "QPushButton { text-align: left; background: transparent; color: #94A3B8; "
            "border: none; font-size: 12px; font-weight: bold; padding: 2px; }"
            "QPushButton:hover { color: #E2E8F0; }"
        )
        self.tuning_toggle_btn.toggled.connect(self._on_tuning_toggled)
        safe_layout.addWidget(self.tuning_toggle_btn)

        self.tuning_container = QWidget()
        self.tuning_container.setVisible(False)
        t_layout = QVBoxLayout(self.tuning_container)
        t_layout.setContentsMargins(0, 4, 0, 0)
        t_layout.setSpacing(6)

        self.kp_roll_slider, self.kp_roll_lbl = self._add_slider(
            t_layout, "Yatay Hassasiyet (Kp Roll)", 10, 100, int(self.config.kp_roll * 100)
        )
        self.kp_pitch_slider, self.kp_pitch_lbl = self._add_slider(
            t_layout, "Mesafe Hassasiyeti (Kp Pitch)", 50, 450, int(self.config.kp_pitch)
        )
        self.kd_slider, self.kd_lbl = self._add_slider(
            t_layout, "Sönümleme (Kd %)", 0, 200, 100
        )
        self.speed_slider, self.speed_lbl = self._add_slider(
            t_layout,
            "Maksimum Hız Limiti (%)",
            20,
            100,
            int(self.config.safe_mode_speed_limit * 100),
        )
        self.speed_slider.setEnabled(not self.config.safe_mode_enabled_default)

        safe_layout.addWidget(self.tuning_container)
        root.addWidget(safe_box)

    @staticmethod
    def _make_step_card(title: str, desc: str) -> QFrame:
        card = QFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("StepTitle")
        title_lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #F8FAFC;")

        desc_lbl = QLabel(desc)
        desc_lbl.setObjectName("StepDesc")
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("font-size: 11.5px; color: #CBD5E1;")

        layout.addWidget(title_lbl)
        layout.addWidget(desc_lbl)
        return card

    def _add_slider(
        self, layout: QVBoxLayout, name: str, min_v: int, max_v: int, init_v: int
    ) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        lbl = QLabel(f"{name}: {init_v}")
        lbl.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        row.addWidget(lbl)
        layout.addLayout(row)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(init_v)
        slider.valueChanged.connect(self._emit_pd_params)
        layout.addWidget(slider)
        return slider, lbl

    # ------------------------------------------------------------------
    # Public State Updaters
    # ------------------------------------------------------------------
    def set_alert(self, alert: Alert) -> None:
        colors = {
            "ok": ("#14532D", "#22C55E"),
            "info": ("#1E3A8A", "#3B82F6"),
            "warning": ("#713F12", "#EAB308"),
            "critical": ("#7F1D1D", "#EF4444"),
        }
        bg, border = colors.get(alert.severity, ("#1E293B", "#475569"))
        self.alert_frame.setStyleSheet(
            f"#AlertBanner {{ background: {bg}; border: 2px solid {border}; border-radius: 10px; }}"
        )
        self.alert_title.setText(alert.title)
        self.alert_body.setText(alert.instruction)

    def set_hardware_badges(
        self, phone_ok: bool, dualsense_ok: bool, demo_mode: bool = False
    ) -> None:
        if demo_mode:
            self.phone_badge.setText("Demo Video: Hazır")
            self.phone_badge.setStyleSheet(
                "background: #14532D; color: #86EFAC; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 11px;"
            )
        elif phone_ok:
            self.phone_badge.setText("Telefon: Bağlı")
            self.phone_badge.setStyleSheet(
                "background: #14532D; color: #86EFAC; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 11px;"
            )
        else:
            self.phone_badge.setText("Telefon: Bağlı Değil")
            self.phone_badge.setStyleSheet(
                "background: #7F1D1D; color: #FCA5A5; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 11px;"
            )

        if dualsense_ok:
            self.ds_badge.setText("DualSense: Bağlı")
            self.ds_badge.setStyleSheet(
                "background: #14532D; color: #86EFAC; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 11px;"
            )
        else:
            self.ds_badge.setText("DualSense: Bağlı Değil")
            self.ds_badge.setStyleSheet(
                "background: #7F1D1D; color: #FCA5A5; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 11px;"
            )

    def set_step(self, step: int) -> None:
        self._current_step = step
        cards = [
            (1, self.step1_card),
            (2, self.step2_card),
            (3, self.step3_card),
            (4, self.step4_card),
        ]
        for idx, card in cards:
            if idx < step:
                # Completed
                card.setStyleSheet(
                    "QFrame { background: #0F291E; border: 1.5px solid #22C55E; border-radius: 10px; }"
                )
            elif idx == step:
                # Active
                card.setStyleSheet(
                    "QFrame { background: #172554; border: 2px solid #38BDF8; border-radius: 10px; }"
                )
            else:
                # Locked / Future
                card.setStyleSheet(
                    "QFrame { background: #0F172A; border: 1px solid #1E293B; border-radius: 10px; opacity: 0.7; }"
                )

        self.recalibrate_btn.setEnabled(step >= 2)
        self.start_tracking_btn.setEnabled(step == 4)

    def set_tracking_active(self, active: bool) -> None:
        self._is_tracking = active
        if active:
            self.start_tracking_btn.setText("TAKİBİ DURDUR (SPACE)")
            self.start_tracking_btn.setStyleSheet(
                "QPushButton { background: #CA8A04; color: #FFFFFF; border-radius: 8px; "
                "font-size: 13px; font-weight: bold; padding: 8px; }"
            )
            self.active_banner.setVisible(True)
            self._blink_timer.start()
        else:
            self.start_tracking_btn.setText("OTONOM TAKİBİ BAŞLAT (SPACE)")
            self.start_tracking_btn.setStyleSheet(
                "QPushButton { background: #16A34A; color: #FFFFFF; border-radius: 8px; "
                "font-size: 13px; font-weight: bold; padding: 8px; }"
                "QPushButton:disabled { background: #334155; color: #94A3B8; }"
            )
            self._blink_timer.stop()
            self.active_banner.setVisible(False)

    # ------------------------------------------------------------------
    # Internal Slots
    # ------------------------------------------------------------------
    def _on_blink_tick(self) -> None:
        self._blink_on = not self._blink_on
        bg = "#16A34A" if self._blink_on else "#14532D"
        self.active_banner.setStyleSheet(
            f"background: {bg}; color: #FFFFFF; font-weight: bold; font-size: 12px; "
            "padding: 8px; border-radius: 6px; border: 1px solid #4ADE80;"
        )

    def _on_tuning_toggled(self, checked: bool) -> None:
        self.tuning_container.setVisible(checked)
        self.tuning_toggle_btn.setText(
            "▾ Gelişmiş PD İnce Ayarları" if checked else "▸ Gelişmiş PD İnce Ayarları"
        )

    def _on_safe_mode_toggled(self, checked: bool) -> None:
        if checked:
            self.speed_slider.setValue(int(self.config.safe_mode_speed_limit * 100))
            self.speed_slider.setEnabled(False)
        else:
            self.speed_slider.setEnabled(True)
        self.safe_mode_changed.emit(checked)
        self._emit_pd_params()

    def _select_flight_mode(self, mode: str) -> None:
        is_circle = mode == "CIRCLE"
        self.follow_mode_btn.setChecked(not is_circle)
        self.circle_mode_btn.setChecked(is_circle)
        self.orbit_controls.setVisible(is_circle)
        if is_circle:
            self.step2_desc_lbl.setText(
                "Circle Modu için önce SOL ALT köşedeki Sol Joystick merkezine, "
                "ardından SAĞ ALT köşedeki Sağ Joystick merkezine tıklayın."
            )
        else:
            self.step2_desc_lbl.setText(
                "Telefonu yatay tutun ve DJI Fly'ı açın. Sol görüntüdeki SAĞ SANAL JOYSTICK merkezine bir kez tıklayın."
            )
        direction = 1 if self.orbit_right_btn.isChecked() else -1
        self._update_mode_button_styles(mode, direction)
        self.flight_mode_changed.emit(mode)

    def _select_orbit_dir(self, direction: int) -> None:
        self.orbit_left_btn.setChecked(direction < 0)
        self.orbit_right_btn.setChecked(direction >= 0)
        mode = "CIRCLE" if self.circle_mode_btn.isChecked() else "FOLLOW"
        self._update_mode_button_styles(mode, direction)
        self._emit_orbit_params()

    def _emit_orbit_params(self) -> None:
        direction = 1 if self.orbit_right_btn.isChecked() else -1
        pct = self.orbit_speed_slider.value() / 100.0
        self.orbit_speed_lbl.setText(f"Dönüş Hızı (%): %{self.orbit_speed_slider.value()}")
        self.orbit_params_changed.emit(direction, pct)

    def _update_mode_button_styles(self, mode: str, direction: int) -> None:
        active_css = (
            "QPushButton { background: #2563EB; color: #FFFFFF; font-weight: bold; "
            "border-radius: 6px; padding: 6px; font-size: 11.5px; }"
        )
        idle_css = (
            "QPushButton { background: #1E293B; color: #94A3B8; font-weight: bold; "
            "border: 1px solid #334155; border-radius: 6px; padding: 6px; font-size: 11.5px; }"
        )
        self.follow_mode_btn.setStyleSheet(active_css if mode == "FOLLOW" else idle_css)
        self.circle_mode_btn.setStyleSheet(active_css if mode == "CIRCLE" else idle_css)
        self.orbit_left_btn.setStyleSheet(active_css if direction < 0 else idle_css)
        self.orbit_right_btn.setStyleSheet(active_css if direction >= 0 else idle_css)

    def _emit_pd_params(self) -> None:
        kp_roll = self.kp_roll_slider.value() / 100.0
        kp_pitch = float(self.kp_pitch_slider.value())
        kd_scale = self.kd_slider.value() / 100.0
        speed_pct = self.speed_slider.value() / 100.0

        self.kp_roll_lbl.setText(f"Yatay Hassasiyet (Kp Roll): {kp_roll:.2f}")
        self.kp_pitch_lbl.setText(f"Mesafe Hassasiyeti (Kp Pitch): {int(kp_pitch)}")
        self.kd_lbl.setText(f"Sönümleme (Kd %): {self.kd_slider.value()}%")
        self.speed_lbl.setText(f"Maksimum Hız Limiti (%): %{self.speed_slider.value()}")

        self.pd_params_changed.emit(kp_roll, kp_pitch, kd_scale, speed_pct)
