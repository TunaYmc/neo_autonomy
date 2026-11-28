"""Live hardware, orientation, battery, and flight-safety health monitor."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

from config import AppConfig


def _win_no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


@dataclass(frozen=True)
class Alert:
    """Structured diagnostic alert surfaced to the UI banner and TTS narrator."""

    severity: str  # "critical", "warning", "info", "ok"
    title: str
    instruction: str
    voice_msg: str = ""


class HealthGuard:
    """Monitors phone orientation, ADB auth, screen lock, battery, and freeze/clicks."""

    _BATTERY_LEVEL_RE = re.compile(r"level:\s*(\d+)")

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self._last_frame_ts: float = time.monotonic()

    def mark_frame_received(self, now: Optional[float] = None) -> None:
        """Record timestamp of the latest valid video frame."""
        self._last_frame_ts = time.monotonic() if now is None else now

    def check_frame_freeze(
        self, is_flying: bool, now: Optional[float] = None
    ) -> Optional[Alert]:
        """Return a critical alert if frames freeze >= 0.5s during autonomous flight."""
        if not is_flying:
            return None
        current = time.monotonic() if now is None else now
        if (current - self._last_frame_ts) >= self.config.frame_freeze_timeout_sec:
            return Alert(
                severity="critical",
                title="Bağlantı / Görüntü Dondu!",
                instruction=(
                    "Görüntü akışı 0.5 saniyeden uzun süredir dondu. "
                    "Otonom takip durduruldu, lütfen kontrolü devralın!"
                ),
                voice_msg="Bağlantı koptu, kontrolü devralın",
            )
        return None

    @staticmethod
    def check_orientation(frame_w: int, frame_h: int) -> Optional[Alert]:
        """Block calibration & tracking if phone feed is in portrait orientation."""
        if frame_w > 0 and frame_h > 0 and frame_h > frame_w:
            return Alert(
                severity="critical",
                title="Telefon Dikey Konumda!",
                instruction=(
                    "Telefon Dikey Konumda! Lütfen telefonunuzu yan çevirin "
                    "ve DJI Fly uygulamasını açın."
                ),
                voice_msg="Telefon dikey konumda, lütfen yataya çevirin",
            )
        return None

    def validate_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        """Reject calibration clicks on the left half or too close to frame edges."""
        if frame_w <= 0 or frame_h <= 0:
            return None

        margin = self.config.joystick_edge_margin_px
        on_left_half = x < (frame_w * self.config.joystick_min_x_ratio)
        near_edge = (
            x < margin
            or x > (frame_w - margin)
            or y < margin
            or y > (frame_h - margin)
        )
        if on_left_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sağ Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sağ joystick ekranın sağ alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
                voice_msg="Yanlış bölge, sağ alt taraftaki joystick merkezine tıklayın",
            )
        return None

    def validate_left_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        """Reject left-joystick calibration clicks on the right half or edges."""
        if frame_w <= 0 or frame_h <= 0:
            return None

        margin = self.config.joystick_edge_margin_px
        on_right_half = x >= (frame_w * self.config.joystick_min_x_ratio)
        near_edge = (
            x < margin
            or x > (frame_w - margin)
            or y < margin
            or y > (frame_h - margin)
        )
        if on_right_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sol Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sol joystick ekranın sol alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
                voice_msg="Yanlış bölge, sol alt taraftaki joystick merkezine tıklayın",
            )
        return None

    @staticmethod
    def check_adb_auth(device_state: str) -> Optional[Alert]:
        """Return alert when USB debugging permission is pending on the phone."""
        if device_state == "unauthorized":
            return Alert(
                severity="critical",
                title="USB Hata Ayıklama Onayı Bekleniyor",
                instruction=(
                    "Telefon ekranınıza gelen 'USB Hata Ayıklamaya İzin Ver' "
                    "penceresinde İzin Ver'e dokunun."
                ),
                voice_msg="Lütfen telefon ekranında USB hata ayıklama iznini onaylayın",
            )
        return None

    @staticmethod
    def check_cli_tools() -> Optional[Alert]:
        """Verify `adb` and `scrcpy` exist on PATH and show OS-specific install help."""
        missing = [t for t in ("adb", "scrcpy") if shutil.which(t) is None]
        if not missing:
            return None
        cmd = (
            "brew install scrcpy android-platform-tools"
            if sys.platform == "darwin"
            else "winget install Genymobile.scrcpy"
        )
        return Alert(
            severity="critical",
            title=f"Eksik Sistem Aracı ({', '.join(missing)})",
            instruction=f"Lütfen kurulum yapın: {cmd}",
        )

    @staticmethod
    def is_screen_locked() -> bool:
        """Query `adb shell dumpsys power` to detect if phone screen is off/locked."""
        try:
            res = subprocess.run(
                ["adb", "shell", "dumpsys", "power"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return False

        out = res.stdout
        if "mWakefulness=Asleep" in out or "mWakefulness=Dozing" in out:
            return True
        if "Display Power: state=OFF" in out:
            return True
        if "isInteractive=false" in out:
            return True
        return False

    @classmethod
    def get_battery_level(cls) -> Optional[int]:
        """Query `adb shell dumpsys battery` and return percentage (0-100)."""
        try:
            res = subprocess.run(
                ["adb", "shell", "dumpsys", "battery"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

        match = cls._BATTERY_LEVEL_RE.search(res.stdout)
        if not match:
            return None
        return int(match.group(1))

    def evaluate_device_health(
        self,
        device_state: str,
        is_demo_mode: bool,
        is_flying: bool,
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> Alert:
        """Run prioritized health checks and return the highest-severity Alert."""
        if is_demo_mode:
            orient_alert = self.check_orientation(frame_w, frame_h)
            if orient_alert:
                return orient_alert
            return Alert(
                severity="ok",
                title="Demo Video Modu Aktif",
                instruction="Sistem sağlıklı. Demo video üzerinden test edebilirsiniz.",
            )

        tools_alert = self.check_cli_tools()
        if tools_alert:
            return tools_alert

        if device_state == "none":
            if is_flying:
                return Alert(
                    severity="critical",
                    title="USB Bağlantısı Koptu!",
                    instruction=(
                        "Uçuş sırasında telefon bağlantısı kesildi! "
                        "Kontrolü DualSense üzerinden devralın."
                    ),
                    voice_msg="Bağlantı koptu, kontrolü devralın",
                )
            return Alert(
                severity="warning",
                title="Telefon Bağlı Değil",
                instruction="Nothing Phone 3'ü USB-C kablosuyla MacBook'a bağlayın.",
            )

        auth_alert = self.check_adb_auth(device_state)
        if auth_alert:
            return auth_alert

        freeze_alert = self.check_frame_freeze(is_flying=is_flying)
        if freeze_alert:
            return freeze_alert

        if self.is_screen_locked():
            return Alert(
                severity="critical",
                title="Telefon Ekranı Kilitli!",
                instruction=(
                    "Telefon ekranı kilitlendi! Lütfen Nothing Phone 3 "
                    "ekran kilidini açın."
                ),
                voice_msg="Telefon ekranı kilitlendi, lütfen kilidi açın",
            )

        orient_alert = self.check_orientation(frame_w, frame_h)
        if orient_alert:
            return orient_alert

        battery = self.get_battery_level()
        if battery is not None and battery < self.config.low_battery_pct:
            return Alert(
                severity="warning",
                title=f"Düşük Telefon Bataryası (%{battery})",
                instruction=(
                    f"Nothing Phone 3 şarjı %{battery} seviyesinde. "
                    "Güvenli iniş planlayın."
                ),
            )

        return Alert(
            severity="ok",
            title="Sistem Sağlıklı",
            instruction="Tüm donanım ve görüntü bağlantıları normal.",
        )
