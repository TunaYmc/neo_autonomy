"""Unit tests for hardware-independent core logic (PD, ADB scaling, HealthGuard)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


config_mod = _load_module("config", "config.py")
adb_mod = _load_module("core_adb_bridge", "core/adb_bridge.py")
health_mod = _load_module("core_health_guard", "core/health_guard.py")
pd_mod = _load_module("core_pd_controller", "core/pd_controller.py")

AppConfig = config_mod.AppConfig
ADBBridge = adb_mod.ADBBridge
HealthGuard = health_mod.HealthGuard
PDController = pd_mod.PDController


class TestPDController(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AppConfig()
        self.pd = PDController(self.cfg)

    def test_safe_mode_default_50_percent_clamp(self) -> None:
        # Huge horizontal and distance errors should clamp to 50% of 140px = 70px
        out = self.pd.compute(
            target_cx=1280.0,
            current_area=100.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.016,
        )
        self.assertAlmostEqual(out.roll_offset, 70.0)
        self.assertAlmostEqual(out.pitch_offset, 70.0)
        self.assertEqual(out.touch_x, 1070)
        # Android Y decreases when moving forward (pitch > 0)
        self.assertEqual(out.touch_y, 330)

    def test_deadzone_zeroes_small_errors(self) -> None:
        out = self.pd.compute(
            target_cx=645.0,  # 5px < deadzone_x_px (18px)
            current_area=10100.0,  # 1% < deadzone_area_ratio (4%)
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.016,
        )
        self.assertEqual(out.err_x, 0.0)
        self.assertEqual(out.norm_area_err, 0.0)
        self.assertEqual(out.touch_x, 1000)
        self.assertEqual(out.touch_y, 400)
        self.assertIsNone(out.left_touch_x)

    def test_circle_mode_orbit_roll_yaw_pitch(self) -> None:
        self.pd.set_mode("CIRCLE")
        self.pd.set_orbit_direction(-1)
        self.pd.set_orbit_speed(0.30)  # 30% of 140px = -42px roll
        out = self.pd.compute(
            target_cx=740.0,  # +100px right of center -> positive yaw
            current_area=8000.0,  # smaller -> move closer (+pitch)
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.016,
            left_joy_cx=240.0,
            left_joy_cy=400.0,
        )
        self.assertAlmostEqual(out.roll_offset, -42.0)
        self.assertGreater(out.yaw_offset, 0.0)
        self.assertGreater(out.pitch_offset, 0.0)
        self.assertEqual(out.touch_x, 958)
        self.assertLess(out.touch_y, 400)
        self.assertIsNotNone(out.left_touch_x)
        assert out.left_touch_x is not None
        self.assertGreater(out.left_touch_x, 240)
        self.assertEqual(out.left_touch_y, 400)


class TestADBBridgeScaling(unittest.TestCase):
    def test_portrait_wm_size_maps_to_landscape_frame(self) -> None:
        adb = ADBBridge()
        # Nothing Phone 3 portrait wm size -> 1260x2800
        adb.set_physical_screen_size(1260, 2800)
        # scrcpy landscape frame -> 1280x576; center (640, 288) -> (1400, 630)
        dx, dy = adb.map_frame_to_device(640.0, 288.0, 1280, 576)
        self.assertEqual(dx, 1400)
        self.assertEqual(dy, 630)

    def test_getevent_parse_and_dual_touch_slots(self) -> None:
        sample = (
            "add device 1: /dev/input/event2\n"
            "  name: \"fts_ts\"\n"
            "  events:\n"
            "    ABS (0003): 0035  : value 0, min 0, max 1259, fuzz 0, flat 0, resolution 0\n"
            "              0036  : value 0, min 0, max 2799, fuzz 0, flat 0, resolution 0\n"
        )
        parsed = ADBBridge.parse_getevent_output(sample)
        self.assertEqual(parsed, ("/dev/input/event2", 1259, 2799))

        adb = ADBBridge()
        adb.set_touch_device("/dev/input/event2", 1259, 2799)
        raw_center = adb.map_frame_to_mt_raw(640.0, 288.0, 1280, 576)
        self.assertEqual(raw_center, (630, 1400))

        dual_cmds = adb.build_dual_touch_commands((100, 200), (900, 1200), is_initial=True)
        self.assertIn("sendevent /dev/input/event2 3 47 0", dual_cmds)
        self.assertIn("sendevent /dev/input/event2 3 47 1", dual_cmds)
        self.assertIn("sendevent /dev/input/event2 3 57 100", dual_cmds)
        self.assertIn("sendevent /dev/input/event2 3 57 101", dual_cmds)

        rel_cmds = adb.build_dual_release_commands()
        self.assertEqual(rel_cmds.count("3 57 -1"), 2)
        self.assertIn("1 330 0", rel_cmds)


class TestHealthGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = HealthGuard(AppConfig())

    def test_portrait_orientation_alert(self) -> None:
        alert = self.guard.check_orientation(576, 1280)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.severity, "critical")

    def test_landscape_orientation_ok(self) -> None:
        self.assertIsNone(self.guard.check_orientation(1280, 576))

    def test_wrong_side_joystick_click_rejected(self) -> None:
        alert = self.guard.validate_joystick_click(200.0, 400.0, 1280, 576)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.severity, "warning")

    def test_valid_right_joystick_click_accepted(self) -> None:
        self.assertIsNone(self.guard.validate_joystick_click(1050.0, 420.0, 1280, 576))

    def test_left_joystick_click_validation(self) -> None:
        self.assertIsNone(self.guard.validate_left_joystick_click(220.0, 420.0, 1280, 576))
        alert = self.guard.validate_left_joystick_click(900.0, 420.0, 1280, 576)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.severity, "warning")

    def test_frame_freeze_alert_after_timeout(self) -> None:
        self.guard.mark_frame_received(now=10.0)
        self.assertIsNone(self.guard.check_frame_freeze(is_flying=True, now=10.3))
        alert = self.guard.check_frame_freeze(is_flying=True, now=10.6)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.severity, "critical")


if __name__ == "__main__":
    unittest.main()
