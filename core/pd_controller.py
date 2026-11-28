"""Closed-loop Proportional-Derivative (PD) controller for single-stick DJI Neo 1 tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config import AppConfig


@dataclass(frozen=True)
class PDOutput:
    """Computed virtual right-joystick touch coordinates and diagnostic errors."""

    touch_x: int
    touch_y: int
    roll_offset: float
    pitch_offset: float
    err_x: float
    norm_area_err: float


class PDController:
    """Computes Roll (X) and Pitch (Y) offsets for the right virtual joystick."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()

        self.kp_roll: float = self.config.kp_roll
        self.kd_roll: float = self.config.kd_roll
        self.kp_pitch: float = self.config.kp_pitch
        self.kd_pitch: float = self.config.kd_pitch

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
    ) -> PDOutput:
        """Compute clamped virtual finger position on the right virtual joystick.

        Android screen Y increases downward, so positive Pitch (move forward)
        decreases `touch_y`.
        """
        safe_dt = max(dt, 1e-4)

        # --- Horizontal Error (Roll - X Axis) ---
        raw_err_x = target_cx - (frame_width / 2.0)
        err_x = 0.0 if abs(raw_err_x) < self.deadzone_x_px else raw_err_x

        if self._prev_err_x is None:
            d_err_x = 0.0
        else:
            d_err_x = (err_x - self._prev_err_x) / safe_dt
        self._prev_err_x = err_x

        roll_raw = (self.kp_roll * err_x) + (self.kd_roll * d_err_x)

        # --- Distance Error (Pitch - Y Axis) ---
        if target_area > 0.0:
            raw_norm_area_err = (target_area - current_area) / target_area
        else:
            raw_norm_area_err = 0.0

        norm_area_err = (
            0.0
            if abs(raw_norm_area_err) < self.deadzone_area_ratio
            else raw_norm_area_err
        )

        if self._prev_norm_area_err is None:
            d_norm_area_err = 0.0
        else:
            d_norm_area_err = (norm_area_err - self._prev_norm_area_err) / safe_dt
        self._prev_norm_area_err = norm_area_err

        pitch_raw = (self.kp_pitch * norm_area_err) + (
            self.kd_pitch * d_norm_area_err
        )

        # --- Clamp & Android Coordinate Transform ---
        max_offset = self.max_radius * self.speed_limit_pct
        roll_offset = self._clamp(roll_raw, max_offset)
        pitch_offset = self._clamp(pitch_raw, max_offset)

        touch_x = int(round(joy_cx + roll_offset))
        touch_y = int(round(joy_cy - pitch_offset))

        return PDOutput(
            touch_x=touch_x,
            touch_y=touch_y,
            roll_offset=roll_offset,
            pitch_offset=pitch_offset,
            err_x=err_x,
            norm_area_err=norm_area_err,
        )
