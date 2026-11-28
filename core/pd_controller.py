"""Closed-loop PD controller supporting FOLLOW (1-stick) and CIRCLE (2-stick) modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config import AppConfig


@dataclass(frozen=True)
class PDOutput:
    """Computed virtual joystick coordinates and diagnostic control offsets."""

    touch_x: int
    touch_y: int
    roll_offset: float
    pitch_offset: float
    err_x: float
    norm_area_err: float
    left_touch_x: Optional[int] = None
    left_touch_y: Optional[int] = None
    yaw_offset: float = 0.0


class PDController:
    """Computes Roll/Pitch (Right Stick) and Yaw (Left Stick in CIRCLE mode)."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()

        self.mode: str = "FOLLOW"  # "FOLLOW" or "CIRCLE"
        self.orbit_direction: int = 1  # +1 = Clockwise (Right), -1 = Counter-Clockwise (Left)
        self.orbit_speed_pct: float = self.config.orbit_speed_pct_default

        self.kp_roll: float = self.config.kp_roll
        self.kd_roll: float = self.config.kd_roll
        self.kp_pitch: float = self.config.kp_pitch
        self.kd_pitch: float = self.config.kd_pitch
        self.kp_yaw: float = self.config.kp_yaw
        self.kd_yaw: float = self.config.kd_yaw

        self.deadzone_x_px: float = self.config.deadzone_x_px
        self.deadzone_area_ratio: float = self.config.deadzone_area_ratio
        self.max_radius: int = self.config.joystick_max_radius_px

        default_limit = (
            self.config.safe_mode_speed_limit
            if self.config.safe_mode_enabled_default
            else self.config.max_speed_limit
        )
        self.speed_limit_pct: float = default_limit

        self._prev_err_x: Optional[float] = None
        self._prev_norm_area_err: Optional[float] = None

    def reset(self) -> None:
        """Reset derivative memory before starting a new tracking session."""
        self._prev_err_x = None
        self._prev_norm_area_err = None

    def set_mode(self, mode: str) -> None:
        if mode in ("FOLLOW", "CIRCLE"):
            self.mode = mode
            self.reset()

    def set_orbit_direction(self, direction: int) -> None:
        self.orbit_direction = 1 if direction >= 0 else -1

    def set_orbit_speed(self, pct: float) -> None:
        self.orbit_speed_pct = max(
            self.config.orbit_min_speed_pct,
            min(self.config.orbit_max_speed_pct, float(pct)),
        )

    def set_speed_limit(self, pct: float) -> None:
        """Clamp and update speed limit percentage (0.20 .. 1.00)."""
        self.speed_limit_pct = max(
            self.config.min_speed_limit,
            min(self.config.max_speed_limit, float(pct)),
        )

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    def compute(
        self,
        target_cx: float,
        current_area: float,
        target_area: float,
        frame_width: int,
        joy_cx: float,
        joy_cy: float,
        dt: float,
        left_joy_cx: Optional[float] = None,
        left_joy_cy: Optional[float] = None,
    ) -> PDOutput:
        """Compute virtual stick coordinates for FOLLOW or CIRCLE mode."""
        safe_dt = max(dt, 1e-4)

        # --- Horizontal Error (err_x) ---
        raw_err_x = target_cx - (frame_width / 2.0)
        err_x = 0.0 if abs(raw_err_x) < self.deadzone_x_px else raw_err_x
        d_err_x = 0.0 if self._prev_err_x is None else (err_x - self._prev_err_x) / safe_dt
        self._prev_err_x = err_x

        # --- Distance / Radius Error (norm_area_err -> Pitch) ---
        if target_area > 0.0:
            raw_norm_area_err = (target_area - current_area) / target_area
        else:
            raw_norm_area_err = 0.0

        norm_area_err = (
            0.0
            if abs(raw_norm_area_err) < self.deadzone_area_ratio
            else raw_norm_area_err
        )
        d_norm_area_err = (
            0.0
            if self._prev_norm_area_err is None
            else (norm_area_err - self._prev_norm_area_err) / safe_dt
        )
        self._prev_norm_area_err = norm_area_err

        pitch_raw = (self.kp_pitch * norm_area_err) + (
            self.kd_pitch * d_norm_area_err
        )
        max_offset = self.max_radius * self.speed_limit_pct
        pitch_offset = self._clamp(pitch_raw, max_offset)

        if self.mode == "CIRCLE" and left_joy_cx is not None and left_joy_cy is not None:
            # Constant lateral roll speed for orbit + PD Yaw to keep nose on target
            roll_raw = self.orbit_direction * (self.max_radius * self.orbit_speed_pct)
            roll_offset = self._clamp(roll_raw, max_offset)

            yaw_raw = (self.kp_yaw * err_x) + (self.kd_yaw * d_err_x)
            yaw_offset = self._clamp(yaw_raw, max_offset)

            left_touch_x = int(round(left_joy_cx + yaw_offset))
            left_touch_y = int(round(left_joy_cy))
        else:
            # FOLLOW mode: Right stick X centers horizontally, Left stick unused
            roll_raw = (self.kp_roll * err_x) + (self.kd_roll * d_err_x)
            roll_offset = self._clamp(roll_raw, max_offset)
            yaw_offset = 0.0
            left_touch_x = None
            left_touch_y = None

        touch_x = int(round(joy_cx + roll_offset))
        touch_y = int(round(joy_cy - pitch_offset))

        return PDOutput(
            touch_x=touch_x,
            touch_y=touch_y,
            roll_offset=roll_offset,
            pitch_offset=pitch_offset,
            err_x=err_x,
            norm_area_err=norm_area_err,
            left_touch_x=left_touch_x,
            left_touch_y=left_touch_y,
            yaw_offset=yaw_offset,
        )
