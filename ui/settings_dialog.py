"""Advanced flight, Hybrid RTH, safety, and keybinding settings dialog."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig

_DIALOG_QSS = """
QDialog { background: #0D0E11; color: #F5F5F7; }
QTabWidget::pane { border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; background: #14161A; }
QTabBar::tab { background: #181A1F; color: #A1A1AA; padding: 8px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 4px; font-weight: 600; }
QTabBar::tab:selected { background: #0A84FF; color: #FFFFFF; }
QScrollArea { border: none; background: transparent; }
QFrame#SettingRow { background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.05); border-radius: 7px; }
QCheckBox { spacing: 6px; color: #F5F5F7; font-weight: 600; }
QSpinBox, QDoubleSpinBox, QComboBox, QKeySequenceEdit {
    background: #1F2229; color: #F5F5F7; border: 1px solid rgba(255,255,255,0.12);
    border-radius: 5px; padding: 4px 8px; min-width: 110px;
}
QPushButton#ActionBtn { background: #1F2229; color: #F5F5F7; border: 1px solid rgba(255,255,255,0.10); border-radius: 7px; padding: 7px 14px; font-weight: 500; }
QPushButton#ActionBtn:hover { background: #282C35; }
QPushButton#PrimaryBtn { background: #0A84FF; color: #FFFFFF; border: none; border-radius: 7px; padding: 7px 16px; font-weight: 600; }
QPushButton#PrimaryBtn:hover { background: #1E8FFF; }
"""


class SettingsDialog(QDialog):
    """3-tab settings dialog exposing all flight, RTH, safety, and keybinding options."""

    def __init__(
        self,
        current_values: Dict[str, Any],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Gelişmiş Uçuş Ayarları & Tuş Atamaları")
        self.resize(780, 620)
        self.setStyleSheet(_DIALOG_QSS)
        self._widgets: Dict[str, QWidget] = {}
        self._initial = dict(current_values)
        self._build_ui()
        self._load_values(self._initial)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.tabs = QTabWidget(self)
        flight_tab, flight_lay = self._make_scroll_tab()
        rth_tab, rth_lay = self._make_scroll_tab()
        safety_tab, safety_lay = self._make_scroll_tab()

        # --- TAB 1: Uçuş & Kontrol ---
        self._add_bool(
            flight_lay,
            "safe_mode_enabled",
            "Safe Mode (Güvenli Mod)",
            "Açıkken hız tavanını %50'de tutar; tırmanış, yaklaşma ve agresif modları kilitler.",
        )
        self._add_double(
            flight_lay,
            "safe_mode_speed_limit",
            "Safe Mode Hız Limiti",
            "Safe Mode açıkken uygulanacak maksimum hız oranı (0.20 = %20, 1.00 = %100).",
            0.20,
            1.00,
            0.05,
            2,
        )
        self._add_bool(
            flight_lay,
            "ego_comp_enabled",
            "Ego-Motion Ön Beslemesi",
            "Drone kendi etrafında dönerken kamera kaymasını Kalman arama penceresine önceden ekler.",
        )
        self._add_double(
            flight_lay,
            "ego_yaw_px_per_unit",
            "Ego Yaw Piksel Kazancı",
            "Yaw dönüş hızına karşılık beklenen yatay piksel kayması (saha testinde kalibre edilir).",
            50.0,
            600.0,
            10.0,
            1,
        )
        self._add_bool(
            flight_lay,
            "coast_soft_taper_enabled",
            "Yumuşak Coast Sönümleme",
            "Hedef kaybolunca aniden durmak yerine 0.5 sn içinde yavaşlayarak durur (Safe Mode kapalıysa).",
        )
        self._add_bool(
            flight_lay,
            "yaw_search_enabled",
            "Yerinde Kamera Taraması (Yaw Search)",
            "Hedef 1.2 sn bulunamazsa olduğu yerde dönerek hedefi arar (Safe Mode kapalı + Çift Joy.).",
        )
        self._add_double(
            flight_lay,
            "yaw_search_duration_sec",
            "Yaw Arama Süresi (sn)",
            "Yerinde kamera aramasının maksimum süreceği süre.",
            0.4,
            5.0,
            0.1,
            2,
        )
        self._add_double(
            flight_lay,
            "yaw_search_speed_pct",
            "Yaw Arama Hızı",
            "Yerinde arama yaparken sol çubuğun dönüş hızı oranı.",
            0.05,
            0.50,
            0.02,
            2,
        )
        self._add_bool(
            flight_lay,
            "orbit_auto_lead_framing",
            "Yörünge 1/3 Kadraj Boşluğu",
            "Circle modunda hedefi ortalamak yerine hareket yönünün önüne sinematik boşluk bırakır.",
        )
        self._add_double(
            flight_lay,
            "framing_offset_x_ratio",
            "Yatay Kadraj Ofseti",
            "Hedefi ekran merkezinden yatay olarak kaydırma oranı (-0.30 sol .. +0.30 sağ).",
            -0.30,
            0.30,
            0.02,
            2,
        )
        self._add_double(
            flight_lay,
            "framing_offset_y_ratio",
            "Dikey Kadraj Ofseti",
            "Hedefi ekran merkezinden dikey olarak kaydırma oranı (-0.30 yukarı .. +0.30 aşağı).",
            -0.30,
            0.30,
            0.02,
            2,
        )
        self._add_double(
            flight_lay,
            "target_lost_timeout_sec",
            "Hedef Kayıp Süresi (sn)",
            "Hedef kayboldu sayılmadan önce Kalman/görsel takip bekleme süresi.",
            0.40,
            3.00,
            0.10,
            2,
        )
        self._add_double(
            flight_lay,
            "deadzone_x_px",
            "Yatay Ölü Bant (px)",
            "Merkezdeki küçük piksel titremelerini yok sayan yatay tolerans.",
            0.0,
            60.0,
            2.0,
            1,
        )
        self._add_double(
            flight_lay,
            "deadzone_area_ratio",
            "Mesafe Ölü Bandı Oranı",
            "Takip mesafesindeki küçük boyut değişimlerini yok sayma oranı.",
            0.02,
            0.40,
            0.01,
            2,
        )
        self._add_bool(
            flight_lay,
            "blackbox_enabled",
            "Kara Kutu Kaydı (BlackBox)",
            "Uçuş telemetrisini, olay karelerini ve raporu logs/ klasörüne kaydeder.",
        )
        flight_lay.addStretch(1)

        # --- TAB 2: Hibrit RTH ---
        self._add_bool(
            rth_lay,
            "rth_enabled",
            "Hibrit RTH Aktif",
            "Pilotu görsel olarak bulup yanında durma (RTH) özelliğini etkinleştirir.",
        )
        self._add_bool(
            rth_lay,
            "rth_climb_enabled",
            "Güvenli Tırmanış (CLIMB_SAFE)",
            "RTH başlarken engellerden uzaklaşmak için kısa süre yükselir (Safe Mode kapalıysa).",
        )
        self._add_double(
            rth_lay,
            "rth_climb_duration_sec",
            "Tırmanış Süresi (sn)",
            "RTH başında yukarı yükselme süresi.",
            0.3,
            3.0,
            0.1,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_climb_throttle_pct",
            "Tırmanış Gaz Gücü",
            "RTH tırmanışında uygulanacak yukarı gaz oranı.",
            0.10,
            0.50,
            0.02,
            2,
        )
        self._add_bool(
            rth_lay,
            "rth_approach_enabled",
            "Görsel Yaklaşma (VISUAL_APPROACH)",
            "Pilot el kaldırmayla onaylanınca düşük hızda yanına doğru yaklaşır (Safe Mode kapalıysa).",
        )
        self._add_double(
            rth_lay,
            "rth_approach_speed_pct",
            "Yaklaşma İleri Hızı",
            "Pilota doğru yaklaşırken uygulanacak düşük ileri uçuş hızı oranı.",
            0.05,
            0.35,
            0.02,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_stop_height_ratio",
            "Durma Boy Oranı",
            "Kayıtlı pilot boyunun kaç katına ulaşınca duracağını belirler.",
            0.40,
            1.20,
            0.05,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_max_person_height_frame_ratio",
            "Maksimum Ekran Boy Oranı",
            "Pilot ekran yüksekliğinin bu oranını geçerse güvenlik için yaklaşmayı durdurur.",
            0.25,
            0.85,
            0.05,
            2,
        )
        self._add_int(
            rth_lay,
            "rth_approach_lost_max_frames",
            "Yaklaşma Kayıp Kare Eşiği",
            "Yaklaşırken kaç ardışık kare pilot görülmezse anında duracağını belirler.",
            1,
            10,
        )
        self._add_int(
            rth_lay,
            "rth_step_scan_steps",
            "Tarama Adım Sayısı",
            "Yerinde 360° taramanın kaç dön-dur adımında yapılacağı.",
            1,
            24,
        )
        self._add_double(
            rth_lay,
            "rth_step_scan_turn_sec",
            "Adım Dönüş Süresi (sn)",
            "Her tarama adımında kameranın dönme süresi.",
            0.2,
            2.0,
            0.05,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_step_scan_dwell_sec",
            "Adım Bekleme Süresi (sn)",
            "Her dönüşten sonra sabit durup pilotu arama süresi.",
            0.3,
            3.0,
            0.05,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_step_scan_yaw_pct",
            "Tarama Dönüş Hızı",
            "Adımlı tarama sırasındaki yaw dönüş hızı oranı.",
            0.10,
            0.50,
            0.02,
            2,
        )
        self._add_combo(
            rth_lay,
            "rth_scan_direction",
            "Tarama Yönü",
            "RTH taramasında kameranın döneceği yön.",
            [("Sağa (+1)", 1), ("Sola (-1)", -1)],
        )
        self._add_double(
            rth_lay,
            "rth_wrist_hold_sec",
            "El Kaldırma Onay Süresi (sn)",
            "Pilotun iki elini omuz üstünde tutması gereken kesintisiz onay süresi.",
            0.2,
            2.0,
            0.05,
            2,
        )
        self._add_double(
            rth_lay,
            "rth_max_total_duration_sec",
            "RTH Maksimum Süre (sn)",
            "RTH toplam süresi bu sınırı aşarsa güvenlik için havada durur.",
            10.0,
            90.0,
            2.0,
            1,
        )
        self._add_double(
            rth_lay,
            "pilot_home_hsv_min_corr",
            "Pilot Renk Eşleşme Eşiği",
            "Kayıtlı pilot kıyafet rengi benzerlik eşiği (yüksek = daha katı).",
            0.20,
            0.90,
            0.05,
            2,
        )
        self._add_double(
            rth_lay,
            "pilot_aspect_tolerance",
            "Pilot En-Boy Oranı Toleransı",
            "Aday kutusunun en-boy oranı farkı için izin verilen tolerans.",
            0.10,
            0.80,
            0.05,
            2,
        )
        self._add_combo(
            rth_lay,
            "pilot_max_capture_height_ratio",
            "Pilot Tanıma Uzaklığı",
            "Dronun seni kaydedebilmesi için ne kadar uzakta durman gerektiğini belirler. "
            "Ev içinde dar odada deneme yaparken 'Ev İçi' seçeneğini seç; dışarıda uçarken mutlaka 'Dış Mekan'a geri al.",
            [
                ("Dış Mekan — Normal Mesafe (Önerilen)", 0.65),
                ("Ev İçi — Yakın Mesafe Testi", 0.85),
            ],
        )
        rth_lay.addStretch(1)

        # --- TAB 3: Güvenlik & Tuşlar ---
        self._add_double(
            safety_lay,
            "ui_watchdog_timeout_sec",
            "UI Watchdog Süresi (sn)",
            "Arayüz bu süreden uzun donarsa sanal joystick'leri otomatik bırakır.",
            0.15,
            1.00,
            0.05,
            2,
        )
        self._add_double(
            safety_lay,
            "frame_freeze_timeout_sec",
            "Görüntü Donma Süresi (sn)",
            "Video akışı bu süre boyunca donarsa otonomiyi durdurur.",
            0.20,
            2.00,
            0.05,
            2,
        )
        self._add_int(
            safety_lay,
            "phone_battery_critical_pct",
            "Kritik Telefon Bataryası (%)",
            "Uçuşta telefon şarjı bu değerin altına inerse acil durdurma yapar.",
            5,
            30,
        )
        self._add_int(
            safety_lay,
            "low_battery_pct",
            "Düşük Telefon Bataryası Uyarısı (%)",
            "Telefon şarjı bu değerin altına inerse uyarı gösterir.",
            10,
            50,
        )
        self._add_double(
            safety_lay,
            "dualsense_deadzone",
            "DualSense Sağ Çubuk Ölü Bandı",
            "Sağ çubuğa bu eşiğin üzerinde dokununca otonomi iptal edilip kontrol size geçer.",
            0.02,
            0.35,
            0.02,
            2,
        )
        self._add_double(
            safety_lay,
            "dualsense_rth_hold_sec",
            "DualSense RTH Basılı Tutma (sn)",
            "DualSense RTH tuşuna basılı tutmanız gereken süre.",
            0.20,
            2.00,
            0.05,
            2,
        )
        self._add_double(
            safety_lay,
            "dualsense_bookmark_debounce_sec",
            "Kara Kutu Yer İmi Beklemesi (sn)",
            "Kara kutu tuşuna art arda basılmasını engelleyen bekleme süresi.",
            0.10,
            2.00,
            0.10,
            2,
        )

        # Klavye kısayolları
        self._add_keyseq(
            safety_lay,
            "key_toggle_tracking",
            "Klavye: Takip Başlat / Durdur",
            "Otonom takibi başlatmak veya durdurmak için klavye tuşu.",
        )
        self._add_keyseq(
            safety_lay,
            "key_emergency_stop",
            "Klavye: Acil Durdur / Hover",
            "Her yerden anında acil durdurma (HOVER) tetikleyen klavye tuşu.",
        )
        self._add_keyseq(
            safety_lay,
            "key_blackbox_bookmark",
            "Klavye: Kara Kutu Yer İmi",
            "Son 10 sn + sonraki 2 sn'yi incidents/ klasörüne işaretleyen klavye tuşu.",
        )
        self._add_keyseq(
            safety_lay,
            "key_rth_toggle",
            "Klavye: Hibrit RTH Başlat / İptal",
            "DualSense olmadan bilgisayardan Hibrit RTH başlatıp iptal eden klavye tuşu.",
        )

        # DualSense tuş indeksleri
        self._add_int(
            safety_lay,
            "dualsense_estop_button",
            "DualSense: Acil Durdur / RTH İptal (İndeks)",
            "SDL2 tuş indeksi (varsayılan 1 = Circle/B). RTH'de kilitsiz iptal, takipte acil durdur.",
            0,
            15,
        )
        self._add_int(
            safety_lay,
            "dualsense_pilot_save_button",
            "DualSense: Pilot Kaydet (İndeks)",
            "SDL2 tuş indeksi (varsayılan 2 = Square/X). Seçili pilot adayını HOME LOCKED yapar.",
            0,
            15,
        )
        self._add_int(
            safety_lay,
            "dualsense_triangle_button",
            "DualSense: Kara Kutu Yer İmi (İndeks)",
            "SDL2 tuş indeksi (varsayılan 3 = Triangle/Y). Olay kaydı (bookmark) işaretler.",
            0,
            15,
        )
        self._add_int(
            safety_lay,
            "dualsense_rth_button",
            "DualSense: Hibrit RTH Başlat / İptal (İndeks)",
            "SDL2 tuş indeksi (varsayılan 9 = L1). Basılı tutarak RTH başlatır veya iptal eder.",
            0,
            15,
        )
        safety_lay.addStretch(1)

        self.tabs.addTab(flight_tab, "Uçuş & Kontrol")
        self.tabs.addTab(rth_tab, "Hibrit RTH")
        self.tabs.addTab(safety_tab, "Güvenlik & Tuşlar")
        root.addWidget(self.tabs, stretch=1)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("Varsayılanlara Sıfırla")
        reset_btn.setObjectName("ActionBtn")
        reset_btn.clicked.connect(self._reset_defaults)
        cancel_btn = QPushButton("İptal")
        cancel_btn.setObjectName("ActionBtn")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Kaydet ve Uygula")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    @staticmethod
    def _make_scroll_tab() -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)
        scroll.setWidget(inner)
        return scroll, lay

    def _add_row(self, parent_lay: QVBoxLayout, title: str, desc: str, ctrl: QWidget) -> None:
        row = QFrame()
        row.setObjectName("SettingRow")
        hl = QHBoxLayout(row)
        hl.setContentsMargins(10, 7, 10, 7)
        hl.setSpacing(12)

        txt_box = QVBoxLayout()
        txt_box.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #F5F5F7; border: none;")
        d_lbl = QLabel(desc)
        d_lbl.setWordWrap(True)
        d_lbl.setStyleSheet("font-size: 11px; color: #A1A1AA; border: none;")
        txt_box.addWidget(t_lbl)
        txt_box.addWidget(d_lbl)

        hl.addLayout(txt_box, stretch=1)
        hl.addWidget(ctrl, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        parent_lay.addWidget(row)

    def _add_bool(self, lay: QVBoxLayout, key: str, title: str, desc: str) -> None:
        chk = QCheckBox("Aktif")
        self._widgets[key] = chk
        self._add_row(lay, title, desc, chk)

    def _add_int(self, lay: QVBoxLayout, key: str, title: str, desc: str, lo: int, hi: int) -> None:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        self._widgets[key] = sp
        self._add_row(lay, title, desc, sp)

    def _add_double(
        self, lay: QVBoxLayout, key: str, title: str, desc: str, lo: float, hi: float, step: float, dec: int
    ) -> None:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(dec)
        self._widgets[key] = sp
        self._add_row(lay, title, desc, sp)

    def _add_combo(self, lay: QVBoxLayout, key: str, title: str, desc: str, items: list[tuple[str, Any]]) -> None:
        cb = QComboBox()
        for label, val in items:
            cb.addItem(label, val)
        self._widgets[key] = cb
        self._add_row(lay, title, desc, cb)

    def _add_keyseq(self, lay: QVBoxLayout, key: str, title: str, desc: str) -> None:
        ks = QKeySequenceEdit()
        self._widgets[key] = ks
        self._add_row(lay, title, desc, ks)

    def _load_values(self, vals: Dict[str, Any]) -> None:
        for key, w in self._widgets.items():
            if key not in vals:
                continue
            v = vals[key]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QSpinBox):
                w.setValue(int(v))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(v))
            elif isinstance(w, QComboBox):
                idx = w.findData(v)
                if idx < 0 and isinstance(v, (int, float)):
                    for i in range(w.count()):
                        d = w.itemData(i)
                        if isinstance(d, (int, float)) and abs(float(d) - float(v)) < 1e-6:
                            idx = i
                            break
                    if idx < 0 and key == "pilot_max_capture_height_ratio":
                        target = 0.85 if float(v) >= 0.75 else 0.65
                        for i in range(w.count()):
                            d = w.itemData(i)
                            if isinstance(d, (int, float)) and abs(float(d) - target) < 1e-6:
                                idx = i
                                break
                if idx >= 0:
                    w.setCurrentIndex(idx)
            elif isinstance(w, QKeySequenceEdit):
                w.setKeySequence(QKeySequence(str(v)))

    def _reset_defaults(self) -> None:
        defaults = AppConfig()
        d_vals: Dict[str, Any] = {"safe_mode_enabled": defaults.safe_mode_enabled_default}
        for key in self._widgets:
            if key == "safe_mode_enabled":
                continue
            if hasattr(defaults, key):
                d_vals[key] = getattr(defaults, key)
        self._load_values(d_vals)

    def get_values(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            elif isinstance(w, QSpinBox):
                out[key] = w.value()
            elif isinstance(w, QDoubleSpinBox):
                out[key] = w.value()
            elif isinstance(w, QComboBox):
                out[key] = w.currentData()
            elif isinstance(w, QKeySequenceEdit):
                seq = w.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
                out[key] = seq or str(self._initial.get(key, ""))
        return out
