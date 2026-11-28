"""macOS HIG Inspector sidebar: HealthGuard banner, Segmented Flight Mode, 4-step guide, and PD sliders."""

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

_SLIDER_QSS = """
QSlider::groove:horizontal {
    border: none;
    height: 4px;
    background: #3A3A3C;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #0A84FF;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.25);
    width: 15px;
    height: 15px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:disabled {
    background: #636366;
}
"""


class WizardPanel(QWidget):
    """4-step macOS Inspector wizard with segmented controls, Safe Mode, and PD tuning."""

    recalibrate_requested = Signal()
    toggle_tracking_requested = Signal()
    safe_mode_changed = Signal(bool)
    pd_params_changed = Signal(float, float, float, float)  # kp_roll, kp_pitch, kd_scale, speed_pct
    flight_mode_changed = Signal(str)  # "FOLLOW" or "CIRCLE"
    orbit_params_changed = Signal(int, float)  # direction (+1/-1), speed_pct (0.15..0.60)
    flight_profile_changed = Signal(str)  # "CINEMATIC", "BALANCED", "DYNAMIC"
    expo_changed = Signal(float)  # 0.0 .. 0.90

    def __init__(self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()

        self._current_step: int = 1
        self._is_tracking: bool = False
        self._blink_on: bool = False

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(500)
        self._blink_timer.timeout.connect(self._on_blink_tick)

        self._build_ui()
        self.set_step(1)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "WizardPanel { background: #1C1C1E; border: 1px solid #2C2C2E; border-radius: 14px; }"
            + _SLIDER_QSS
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # 1. Dynamic HealthGuard Status Pill
        self.alert_frame = QFrame()
        self.alert_frame.setObjectName("AlertBanner")
        alert_layout = QVBoxLayout(self.alert_frame)
        alert_layout.setContentsMargins(12, 10, 12, 10)
        alert_layout.setSpacing(3)

        self.alert_title = QLabel("Sistem hazırlanıyor…")
        self.alert_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #FFFFFF;")
        self.alert_body = QLabel("")
        self.alert_body.setWordWrap(True)
        self.alert_body.setStyleSheet("font-size: 12px; color: #E5E5EA;")
        alert_layout.addWidget(self.alert_title)
        alert_layout.addWidget(self.alert_body)
        root.addWidget(self.alert_frame)

        # 2. Apple Segmented Control: Flight Mode Selector
        mode_card = QFrame()
        mode_card.setStyleSheet(
            "QFrame { background: #2C2C2E; border: 1px solid #3A3A3C; border-radius: 12px; }"
        )
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.setContentsMargins(10, 10, 10, 10)
        mode_layout.setSpacing(8)

        mode_title = QLabel("Uçuş Modu")
        mode_title.setStyleSheet(
            "font-weight: 600; font-size: 12px; color: #98989D; border: none;"
        )
        mode_layout.addWidget(mode_title)

        seg_track = QFrame()
        seg_track.setStyleSheet(
            "QFrame { background: #1C1C1E; border: none; border-radius: 8px; }"
        )
        mode_btn_row = QHBoxLayout(seg_track)
        mode_btn_row.setContentsMargins(3, 3, 3, 3)
        mode_btn_row.setSpacing(4)

        self.follow_mode_btn = QPushButton("Takip (Follow)")
        self.follow_mode_btn.setCheckable(True)
        self.follow_mode_btn.setChecked(True)
        self.circle_mode_btn = QPushButton("Etrafında Dön (Circle)")
        self.circle_mode_btn.setCheckable(True)
        self.follow_mode_btn.clicked.connect(lambda: self._select_flight_mode("FOLLOW"))
        self.circle_mode_btn.clicked.connect(lambda: self._select_flight_mode("CIRCLE"))
        mode_btn_row.addWidget(self.follow_mode_btn)
        mode_btn_row.addWidget(self.circle_mode_btn)
        mode_layout.addWidget(seg_track)

        # Circle-only controls (Direction & Orbit Speed)
        self.orbit_controls = QWidget()
        self.orbit_controls.setVisible(False)
        orbit_l = QVBoxLayout(self.orbit_controls)
        orbit_l.setContentsMargins(0, 4, 0, 0)
        orbit_l.setSpacing(8)

        dir_track = QFrame()
        dir_track.setStyleSheet(
            "QFrame { background: #1C1C1E; border: none; border-radius: 8px; }"
        )
        dir_row = QHBoxLayout(dir_track)
        dir_row.setContentsMargins(3, 3, 3, 3)
        dir_row.setSpacing(4)

        self.orbit_left_btn = QPushButton("↺ Sola Dön")
        self.orbit_left_btn.setCheckable(True)
        self.orbit_right_btn = QPushButton("↻ Sağa Dön")
        self.orbit_right_btn.setCheckable(True)
        self.orbit_right_btn.setChecked(True)
        self.orbit_left_btn.clicked.connect(lambda: self._select_orbit_dir(-1))
        self.orbit_right_btn.clicked.connect(lambda: self._select_orbit_dir(1))
        dir_row.addWidget(self.orbit_left_btn)
        dir_row.addWidget(self.orbit_right_btn)
        orbit_l.addWidget(dir_track)

        self.orbit_speed_slider, self.orbit_speed_lbl = self._add_slider(
            orbit_l,
            "Dönüş hızı",
            int(self.config.orbit_min_speed_pct * 100),
            int(self.config.orbit_max_speed_pct * 100),
            int(self.config.orbit_speed_pct_default * 100),
            suffix="%",
        )
        self.orbit_speed_slider.valueChanged.connect(self._emit_orbit_params)
        mode_layout.addWidget(self.orbit_controls)
        root.addWidget(mode_card)
        self._update_mode_button_styles("FOLLOW", 1)

        # 3. 4-Stage Guided Timeline Cards
        self.step1_card, self.step1_badge = self._make_step_card(
            "1",
            "Donanım Bağlantısı",
            "Nothing Phone 3'ü USB-C ile bağlayın, USB Hata Ayıklamayı onaylayın ve DualSense'i eşleştirin.",
        )
        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        self.phone_badge = QLabel("Telefon: Bekleniyor")
        self.ds_badge = QLabel("DualSense: Bekleniyor")
        badge_row.addWidget(self.phone_badge)
        badge_row.addWidget(self.ds_badge)
        self.step1_card.layout().addLayout(badge_row)
        root.addWidget(self.step1_card)

        self.step2_card, self.step2_badge = self._make_step_card(
            "2",
            "Joystick Kalibrasyonu",
            "Telefonu yatay tutun ve DJI Fly'ı açın. Sağ sanal joystick merkezine bir kez tıklayın.",
        )
        self.step2_desc_lbl = self.step2_card.findChild(QLabel, "StepDesc")
        self.recalibrate_btn = QPushButton("Yeniden Kalibre Et")
        self.recalibrate_btn.setStyleSheet(
            "QPushButton { background: #3A3A3C; color: #F5F5F7; border: none; "
            "border-radius: 7px; padding: 6px 10px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #48484A; }"
            "QPushButton:disabled { color: #636366; }"
        )
        self.recalibrate_btn.clicked.connect(self.recalibrate_requested.emit)
        self.step2_card.layout().addWidget(self.recalibrate_btn)
        root.addWidget(self.step2_card)

        self.step3_card, self.step3_badge = self._make_step_card(
            "3",
            "Kalkış ve Hedef Kilidi",
            "DualSense ile dronu 3-4 metre kaldırın, ardından ekrandaki arabaya tıklayın.",
        )
        root.addWidget(self.step3_card)

        self.step4_card, self.step4_badge = self._make_step_card(
            "4",
            "Otonom Uçuş Kontrolü",
            "Takibi başlatmak için Space tuşuna basın. Devralmak için DualSense çubuğuna dokunun.",
        )
        self.start_tracking_btn = QPushButton("Otonom Takibi Başlat (Space)")
        self.start_tracking_btn.setMinimumHeight(42)
        self.start_tracking_btn.setStyleSheet(
            "QPushButton { background: #30D158; color: #000000; border-radius: 9px; "
            "font-size: 13px; font-weight: 700; padding: 8px; }"
            "QPushButton:hover { background: #28CD41; }"
            "QPushButton:disabled { background: #3A3A3C; color: #636366; }"
        )
        self.start_tracking_btn.clicked.connect(self.toggle_tracking_requested.emit)

        self.active_banner = QLabel(
            "Otonom takip aktif · Devralmak için DualSense çubuğuna dokunun"
        )
        self.active_banner.setWordWrap(True)
        self.active_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_banner.setVisible(False)
        self.step4_card.layout().addWidget(self.start_tracking_btn)
        self.step4_card.layout().addWidget(self.active_banner)
        root.addWidget(self.step4_card)

        root.addStretch(1)

        # 4. Beginner Safe Mode & Collapsible Disclosure Group
        safe_box = QFrame()
        safe_box.setStyleSheet(
            "QFrame { background: #2C2C2E; border: 1px solid #3A3A3C; border-radius: 12px; }"
        )
        safe_layout = QVBoxLayout(safe_box)
        safe_layout.setContentsMargins(10, 10, 10, 10)
        safe_layout.setSpacing(6)

        self.safe_mode_cb = QCheckBox("Acemi Güvenli Modu (%50 hız kilidi)")
        self.safe_mode_cb.setChecked(self.config.safe_mode_enabled_default)
        self.safe_mode_cb.setStyleSheet(
            "QCheckBox { color: #FF9F0A; font-weight: 600; font-size: 12px; }"
        )
        self.safe_mode_cb.toggled.connect(self._on_safe_mode_toggled)
        safe_layout.addWidget(self.safe_mode_cb)

        # Flight Feel (Sinematik Profil Seçici)
        feel_lbl = QLabel("Uçuş Karakteri (Flight Feel)")
        feel_lbl.setStyleSheet("font-size: 11.5px; font-weight: bold; color: #38BDF8; border: none;")
        safe_layout.addWidget(feel_lbl)

        feel_row = QHBoxLayout()
        self.prof_cinematic_btn = QPushButton("Ultra Sinematik")
        self.prof_balanced_btn = QPushButton("Dengeli")
        self.prof_dynamic_btn = QPushButton("Dinamik")
        for btn, key in (
            (self.prof_cinematic_btn, "CINEMATIC"),
            (self.prof_balanced_btn, "BALANCED"),
            (self.prof_dynamic_btn, "DYNAMIC"),
        ):
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=key: self._select_flight_profile(k))
            feel_row.addWidget(btn)
        self.prof_cinematic_btn.setChecked(True)
        safe_layout.addLayout(feel_row)
        self._update_profile_button_styles("CINEMATIC")

        self.tuning_toggle_btn = QPushButton("▸ Gelişmiş PD ayarları")
        self.tuning_toggle_btn.setCheckable(True)
        self.tuning_toggle_btn.setStyleSheet(
            "QPushButton { text-align: left; background: transparent; color: #98989D; "
            "border: none; font-size: 12px; font-weight: 600; padding: 2px; }"
            "QPushButton:hover { color: #F5F5F7; }"
        )
        self.tuning_toggle_btn.toggled.connect(self._on_tuning_toggled)
        safe_layout.addWidget(self.tuning_toggle_btn)

        self.tuning_container = QWidget()
        self.tuning_container.setVisible(False)
        t_layout = QVBoxLayout(self.tuning_container)
        t_layout.setContentsMargins(0, 4, 0, 0)
        t_layout.setSpacing(6)

        self.kp_roll_slider, self.kp_roll_lbl = self._add_slider(
            t_layout, "Yatay hassasiyet (Kp Roll)", 10, 100, int(self.config.kp_roll * 100)
        )
        self.kp_pitch_slider, self.kp_pitch_lbl = self._add_slider(
            t_layout, "Mesafe hassasiyeti (Kp Pitch)", 50, 450, int(self.config.kp_pitch)
        )
        self.kd_slider, self.kd_lbl = self._add_slider(
            t_layout, "Sönümleme (Kd)", 0, 200, 100, suffix="%"
        )
        self.speed_slider, self.speed_lbl = self._add_slider(
            t_layout,
            "Maksimum hız limiti",
            20,
            100,
            int(self.config.safe_mode_speed_limit * 100),
            suffix="%",
        )
        self.speed_slider.setEnabled(not self.config.safe_mode_enabled_default)

        self.expo_slider, self.expo_lbl = self._add_slider(
            t_layout,
            "Yumuşatma (Smoothing / Expo)",
            0,
            90,
            int(self.config.expo_factor * 100),
            suffix="%",
        )
        self.expo_slider.valueChanged.connect(self._on_expo_slider_changed)

        safe_layout.addWidget(self.tuning_container)
        root.addWidget(safe_box)

    @staticmethod
    def _make_step_card(num: str, title: str, desc: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 9, 10, 9)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(8)
        badge = QLabel(num)
        badge.setFixedSize(20, 20)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(
            "background: #3A3A3C; color: #FFFFFF; border-radius: 10px; "
            "font-size: 11px; font-weight: 700;"
        )
        title_lbl = QLabel(title)
        title_lbl.setObjectName("StepTitle")
        title_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #F5F5F7; border: none;")
        header.addWidget(badge)
        header.addWidget(title_lbl)
        header.addStretch(1)

        desc_lbl = QLabel(desc)
        desc_lbl.setObjectName("StepDesc")
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("font-size: 11.5px; color: #AEAEB2; border: none;")

        layout.addLayout(header)
        layout.addWidget(desc_lbl)
        return card, badge

    def _add_slider(
        self,
        layout: QVBoxLayout,
        name: str,
        min_v: int,
        max_v: int,
        init_v: int,
        suffix: str = "",
    ) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        lbl = QLabel(f"{name}: {init_v}{suffix}")
        lbl.setStyleSheet("font-size: 11.5px; color: #E5E5EA; border: none;")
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
            "ok": ("rgba(48, 209, 88, 0.16)", "#30D158"),
            "info": ("rgba(10, 132, 255, 0.18)", "#0A84FF"),
            "warning": ("rgba(255, 159, 10, 0.18)", "#FF9F0A"),
            "critical": ("rgba(255, 69, 58, 0.24)", "#FF453A"),
        }
        bg, border = colors.get(alert.severity, ("#2C2C2E", "#3A3A3C"))
        self.alert_frame.setStyleSheet(
            f"#AlertBanner {{ background: {bg}; border: 1px solid {border}; border-radius: 12px; }}"
        )
        self.alert_title.setText(alert.title)
        self.alert_body.setText(alert.instruction)

    def set_hardware_badges(
        self, phone_ok: bool, dualsense_ok: bool, demo_mode: bool = False
    ) -> None:
        ok_css = (
            "background: rgba(48, 209, 88, 0.18); color: #30D158; border: 1px solid rgba(48, 209, 88, 0.4); "
            "padding: 4px 8px; border-radius: 6px; font-weight: 600; font-size: 11px;"
        )
        err_css = (
            "background: rgba(255, 69, 58, 0.18); color: #FF453A; border: 1px solid rgba(255, 69, 58, 0.4); "
            "padding: 4px 8px; border-radius: 6px; font-weight: 600; font-size: 11px;"
        )
        if demo_mode:
            self.phone_badge.setText("Demo Medya: Hazır")
            self.phone_badge.setStyleSheet(ok_css)
        elif phone_ok:
            self.phone_badge.setText("Telefon: Bağlı")
            self.phone_badge.setStyleSheet(ok_css)
        else:
            self.phone_badge.setText("Telefon: Bekleniyor")
            self.phone_badge.setStyleSheet(err_css)

        if dualsense_ok:
            self.ds_badge.setText("DualSense: Bağlı")
            self.ds_badge.setStyleSheet(ok_css)
        else:
            self.ds_badge.setText("DualSense: Bekleniyor")
            self.ds_badge.setStyleSheet(err_css)

    def set_step(self, step: int) -> None:
        self._current_step = step
        cards = [
            (1, self.step1_card, self.step1_badge),
            (2, self.step2_card, self.step2_badge),
            (3, self.step3_card, self.step3_badge),
            (4, self.step4_card, self.step4_badge),
        ]
        for idx, card, badge in cards:
            if idx < step:
                card.setStyleSheet(
                    "QFrame { background: rgba(48, 209, 88, 0.08); border: 1px solid rgba(48, 209, 88, 0.45); border-radius: 12px; }"
                )
                badge.setText("✓")
                badge.setStyleSheet(
                    "background: #30D158; color: #000000; border-radius: 10px; font-size: 11px; font-weight: 700;"
                )
            elif idx == step:
                card.setStyleSheet(
                    "QFrame { background: rgba(10, 132, 255, 0.14); border: 1.5px solid #0A84FF; border-radius: 12px; }"
                )
                badge.setText(str(idx))
                badge.setStyleSheet(
                    "background: #0A84FF; color: #FFFFFF; border-radius: 10px; font-size: 11px; font-weight: 700;"
                )
            else:
                card.setStyleSheet(
                    "QFrame { background: #242426; border: 1px solid #2C2C2E; border-radius: 12px; }"
                )
                badge.setText(str(idx))
                badge.setStyleSheet(
                    "background: #3A3A3C; color: #98989D; border-radius: 10px; font-size: 11px; font-weight: 700;"
                )

        self.recalibrate_btn.setEnabled(step >= 2)
        self.start_tracking_btn.setEnabled(step == 4)

    def set_tracking_active(self, active: bool) -> None:
        self._is_tracking = active
        if active:
            self.start_tracking_btn.setText("Takibi Durdur (Space)")
            self.start_tracking_btn.setStyleSheet(
                "QPushButton { background: #FF9F0A; color: #000000; border-radius: 9px; "
                "font-size: 13px; font-weight: 700; padding: 8px; }"
            )
            self.active_banner.setVisible(True)
            self._blink_timer.start()
        else:
            self.start_tracking_btn.setText("Otonom Takibi Başlat (Space)")
            self.start_tracking_btn.setStyleSheet(
                "QPushButton { background: #30D158; color: #000000; border-radius: 9px; "
                "font-size: 13px; font-weight: 700; padding: 8px; }"
                "QPushButton:hover { background: #28CD41; }"
                "QPushButton:disabled { background: #3A3A3C; color: #636366; }"
            )
            self._blink_timer.stop()
            self.active_banner.setVisible(False)

    # ------------------------------------------------------------------
    # Internal Slots
    # ------------------------------------------------------------------
    def _on_blink_tick(self) -> None:
        self._blink_on = not self._blink_on
        bg = "rgba(48, 209, 88, 0.28)" if self._blink_on else "rgba(48, 209, 88, 0.14)"
        self.active_banner.setStyleSheet(
            f"background: {bg}; color: #30D158; font-weight: 600; font-size: 12px; "
            "padding: 7px; border-radius: 8px; border: 1px solid rgba(48, 209, 88, 0.55);"
        )

    def _on_tuning_toggled(self, checked: bool) -> None:
        self.tuning_container.setVisible(checked)
        self.tuning_toggle_btn.setText(
            "▾ Gelişmiş PD ayarları" if checked else "▸ Gelişmiş PD ayarları"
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
                "Circle modu için sol alt köşedeki Sol Joystick ve sağ alt köşedeki Sağ Joystick merkezlerine tıklayın."
            )
        else:
            self.step2_desc_lbl.setText(
                "Telefonu yatay tutun ve DJI Fly'ı açın. Sağ sanal joystick merkezine bir kez tıklayın."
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
        self.orbit_speed_lbl.setText(f"Dönüş hızı: %{self.orbit_speed_slider.value()}")
        self.orbit_params_changed.emit(direction, pct)

    def _update_mode_button_styles(self, mode: str, direction: int) -> None:
        active_css = (
            "QPushButton { background: #3A3A3C; color: #FFFFFF; font-weight: 600; "
            "border: none; border-radius: 6px; padding: 6px 8px; font-size: 11.5px; }"
        )
        idle_css = (
            "QPushButton { background: transparent; color: #98989D; font-weight: 500; "
            "border: none; border-radius: 6px; padding: 6px 8px; font-size: 11.5px; }"
            "QPushButton:hover { color: #E5E5EA; }"
        )
        self.follow_mode_btn.setStyleSheet(active_css if mode == "FOLLOW" else idle_css)
        self.circle_mode_btn.setStyleSheet(active_css if mode == "CIRCLE" else idle_css)
        self.orbit_left_btn.setStyleSheet(active_css if direction < 0 else idle_css)
        self.orbit_right_btn.setStyleSheet(active_css if direction >= 0 else idle_css)

    def _select_flight_profile(self, profile: str) -> None:
        self.prof_cinematic_btn.setChecked(profile == "CINEMATIC")
        self.prof_balanced_btn.setChecked(profile == "BALANCED")
        self.prof_dynamic_btn.setChecked(profile == "DYNAMIC")
        self._update_profile_button_styles(profile)
        expo_map = {"CINEMATIC": 55, "BALANCED": 45, "DYNAMIC": 20}
        self.expo_slider.setValue(expo_map.get(profile, 55))
        self.flight_profile_changed.emit(profile)

    def _update_profile_button_styles(self, profile: str) -> None:
        active_css = (
            "QPushButton { background: #0284C7; color: #FFFFFF; font-weight: bold; "
            "border-radius: 5px; padding: 5px; font-size: 11px; }"
        )
        idle_css = (
            "QPushButton { background: #1E293B; color: #94A3B8; font-weight: bold; "
            "border: 1px solid #334155; border-radius: 5px; padding: 5px; font-size: 11px; }"
        )
        self.prof_cinematic_btn.setStyleSheet(active_css if profile == "CINEMATIC" else idle_css)
        self.prof_balanced_btn.setStyleSheet(active_css if profile == "BALANCED" else idle_css)
        self.prof_dynamic_btn.setStyleSheet(active_css if profile == "DYNAMIC" else idle_css)

    def _on_expo_slider_changed(self, value: int) -> None:
        self.expo_lbl.setText(f"Yumuşatma (Smoothing / Expo %): %{value}")
        self.expo_changed.emit(value / 100.0)

    def _emit_pd_params(self) -> None:
        kp_roll = self.kp_roll_slider.value() / 100.0
        kp_pitch = float(self.kp_pitch_slider.value())
        kd_scale = self.kd_slider.value() / 100.0
        speed_pct = self.speed_slider.value() / 100.0

        self.kp_roll_lbl.setText(f"Yatay hassasiyet (Kp Roll): {kp_roll:.2f}")
        self.kp_pitch_lbl.setText(f"Mesafe hassasiyeti (Kp Pitch): {int(kp_pitch)}")
        self.kd_lbl.setText(f"Sönümleme (Kd): %{self.kd_slider.value()}")
        self.speed_lbl.setText(f"Maksimum hız limiti: %{self.speed_slider.value()}")

        self.pd_params_changed.emit(kp_roll, kp_pitch, kd_scale, speed_pct)
