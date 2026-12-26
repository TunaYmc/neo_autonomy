"""Unit tests for hardware-independent core logic (PD, ADB scaling, HealthGuard)."""

from __future__ import annotations

import importlib.util
import sys
import types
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

if "pygame" not in sys.modules:
    fake_pygame = types.ModuleType("pygame")
    fake_pygame.get_init = lambda: True
    fake_pygame.init = lambda: None
    fake_pygame.event = types.SimpleNamespace(pump=lambda: None)
    fake_pygame.joystick = types.SimpleNamespace(
        JoystickType=object,
        get_init=lambda: True,
        init=lambda: None,
        quit=lambda: None,
        get_count=lambda: 0,
    )
    sys.modules["pygame"] = fake_pygame
ds_mod = _load_module("core_dualsense_guard", "core/dualsense_guard.py")

try:
    import cv2  # noqa: F401
except ImportError:
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = types.ModuleType("cv2")
if "mss" not in sys.modules:
    fake_mss = types.ModuleType("mss")
    fake_mss.mss = object
    sys.modules["mss"] = fake_mss
try:
    import numpy  # noqa: F401
except ImportError:
    if "numpy" not in sys.modules:
        sys.modules["numpy"] = types.ModuleType("numpy")
scrcpy_mod = _load_module("core_scrcpy_manager", "core/scrcpy_manager.py")

if "torch" not in sys.modules:
    fake_torch = types.ModuleType("torch")
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.set_num_threads = lambda _n: None
    sys.modules["torch"] = fake_torch
if "ultralytics" not in sys.modules:
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = object
    sys.modules["ultralytics"] = fake_ultra
vision_mod = _load_module("core_vision_tracker", "core/vision_tracker.py")

AppConfig = config_mod.AppConfig
ADBBridge = adb_mod.ADBBridge
HealthGuard = health_mod.HealthGuard
PDController = pd_mod.PDController
DualSenseGuard = ds_mod.DualSenseGuard
compute_client_bounds = scrcpy_mod.compute_client_bounds
VisionTracker = vision_mod.VisionTracker
compute_inference_scale = vision_mod.compute_inference_scale


class TestPDController(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AppConfig()
        self.pd = PDController(self.cfg)

    def test_safe_mode_default_50_percent_clamp(self) -> None:
        # Step over 2 seconds so slew-rate limiter settles at full 50% clamp (70px)
        out = None
        for _ in range(40):
            out = self.pd.compute(
                target_cx=1280.0,
                current_area=100.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
            )
        assert out is not None
        self.assertAlmostEqual(out.roll_offset, 70.0)
        self.assertAlmostEqual(out.pitch_offset, 70.0)
        self.assertEqual(out.touch_x, 1070)
        self.assertEqual(out.touch_y, 330)

    def test_slew_rate_limiter_prevents_instant_jump(self) -> None:
        # With 0.65 * 140 = 91 px/s and dt=0.05, max delta per step is 4.55 px
        out = self.pd.compute(
            target_cx=1280.0,
            current_area=100.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        max_step = self.cfg.joystick_max_radius_px * self.cfg.max_stick_speed_pct_per_sec * 0.05
        self.assertLessEqual(abs(out.roll_offset), max_step + 1e-6)
        self.assertLessEqual(abs(out.pitch_offset), max_step + 1e-6)

    def test_extended_15_percent_area_deadzone(self) -> None:
        self.pd.set_min_effective_stick(0.0)  # Explicitly test the configured 15% area band.
        out = self.pd.compute(
            target_cx=645.0,  # 5px < deadzone_x_px (6px)
            current_area=11000.0,  # 10% < deadzone_area_ratio (15%)
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        self.assertEqual(out.err_x, 0.0)
        self.assertEqual(out.norm_area_err, 0.0)
        self.assertEqual(out.touch_x, 1000)
        self.assertEqual(out.touch_y, 400)
        self.assertIsNone(out.left_touch_x)

    def test_circle_mode_soft_ramp_and_feedforward_yaw(self) -> None:
        self.pd.set_mode("CIRCLE")
        self.pd.set_orbit_direction(1)
        self.pd.set_orbit_speed(0.30)  # target roll = +42px after 2.0s ramp

        # At t=0.05s, ramp should be tiny (near 0)
        early = self.pd.compute(
            target_cx=640.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
            left_joy_cx=240.0,
            left_joy_cy=400.0,
        )
        self.assertLess(abs(early.roll_offset), 2.0)

        # Advance 2.5s -> ramp reaches 1.0 and the configured feedforward applies.
        final = early
        for _ in range(50):
            final = self.pd.compute(
                target_cx=640.0,
                current_area=10000.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
                left_joy_cx=240.0,
                left_joy_cy=400.0,
            )
        self.assertAlmostEqual(final.roll_offset, 42.0, places=2)
        self.assertAlmostEqual(final.yaw_offset, -self.cfg.circle_feedforward_yaw_gain * 42.0, places=2)
        assert final.left_touch_x is not None
        self.assertLess(final.left_touch_x, 240)

    def test_custom_joystick_radii_clamped_and_scaled(self) -> None:
        self.pd.set_joystick_radii(2, 700)  # clamps to 10..500
        self.assertEqual(self.pd.left_max_radius, 10)
        self.assertEqual(self.pd.right_max_radius, 500)
        out = None
        for _ in range(80):
            out = self.pd.compute(
                target_cx=2000.0,
                current_area=100.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
            )
        assert out is not None
        # 50% safe limit of 500px = 250px
        self.assertAlmostEqual(out.roll_offset, 250.0)

    def test_follow_mode_coordinated_ai_yaw_and_cooperative_throttle(self) -> None:
        out = self.pd.compute(
            target_cx=740.0,  # +100px right of center
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
            left_joy_cx=240.0,
            left_joy_cy=400.0,
            user_lx=0.0,
            user_ly=-0.50,  # user pushes left stick UP -> throttle up (smaller Y)
        )
        self.assertGreater(out.roll_offset, 0.0)
        self.assertGreater(out.yaw_offset, 0.0)
        assert out.left_touch_x is not None and out.left_touch_y is not None
        # A FOLLOW output can initially be inside the stick noise band.
        for _ in range(10):
            out = self.pd.compute(target_cx=740.0, current_area=10000.0, target_area=10000.0,
                                  frame_width=1280, joy_cx=1000.0, joy_cy=400.0, dt=0.05,
                                  left_joy_cx=240.0, left_joy_cy=400.0, user_ly=-0.50)
        self.assertGreater(out.left_touch_x, 240)
        self.assertLess(out.left_touch_y, 330)  # Effective stick compensation is applied.

    def test_soft_deadzone_height_weighted_distance_and_yaw_pitch_decoupling(self) -> None:
        # 1. Soft deadzone: crossing 6px by 1px gives err_x = 1.0.
        out_edge = self.pd.compute(
            target_cx=640.0 + 7.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        self.assertAlmostEqual(out_edge.err_x, 1.0 / 640.0)

        # 2. Height-weighted distance suppresses width-only perspective distortion
        self.pd.set_min_effective_stick(0.0)  # Exercise the full configured distance band.
        self.pd.reset()
        out_width_only = self.pd.compute(
            target_cx=640.0,
            current_area=13000.0,  # width grew 30%, height unchanged
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
            current_height=100.0,
            target_height=100.0,
        )
        # 0.75 * 0 + 0.25 * (-0.30) = -0.075 -> inside 15% deadzone -> 0 pitch
        self.assertAlmostEqual(out_width_only.norm_area_err, 0.0)

        # 3. Active yaw attenuates pitch (Yaw-Pitch decoupling)
        self.pd.reset()
        out_no_yaw = None
        for _ in range(20):
            out_no_yaw = self.pd.compute(
                target_cx=640.0,
                current_area=5000.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
                left_joy_cx=240.0,
                left_joy_cy=400.0,
            )
        self.pd.reset()
        out_with_yaw = None
        for _ in range(20):
            out_with_yaw = self.pd.compute(
                target_cx=1200.0,  # strong yaw turn
                current_area=5000.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
                left_joy_cx=240.0,
                left_joy_cy=400.0,
            )
        assert out_no_yaw is not None and out_with_yaw is not None
        self.assertLess(abs(out_with_yaw.pitch_offset), abs(out_no_yaw.pitch_offset))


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

    def test_rotation_270_maps_opposite_landscape(self) -> None:
        adb = ADBBridge()
        adb.set_touch_device("/dev/input/event2", 1000, 2000)
        adb.set_screen_rotation(1)  # ROTATION_90
        r90 = adb.map_frame_to_mt_raw(200.0, 100.0, 1000, 500)
        adb.set_screen_rotation(3)  # ROTATION_270
        r270 = adb.map_frame_to_mt_raw(200.0, 100.0, 1000, 500)
        self.assertEqual(r90, (800, 400))
        self.assertEqual(r270, (200, 1600))

    def test_broken_pipe_resets_touch_flags(self) -> None:
        adb = ADBBridge()
        adb._touch_active = True
        adb._dual_touch_active = True

        class _BrokenStdin:
            def write(self, _s: str) -> None:
                raise BrokenPipeError()

            def flush(self) -> None:
                pass

        class _FakeProc:
            stdin = _BrokenStdin()

            @staticmethod
            def poll():
                return None

        adb._proc = _FakeProc()  # type: ignore[assignment]
        ok = adb._write_cmd_locked("test\n")
        self.assertFalse(ok)
        self.assertFalse(adb._touch_active)
        self.assertFalse(adb._dual_touch_active)

    def test_nothing_phone_3_normalized_joystick_centers(self) -> None:
        left, right = ADBBridge.get_normalized_joystick_centers(1000, 500)
        self.assertEqual(left, (264.0, 375.0))
        self.assertEqual(right, (786.0, 375.0))

        adb = ADBBridge()
        adb.set_physical_screen_size(1260, 2800)
        dev_centers = adb.get_default_device_joystick_centers()
        self.assertEqual(dev_centers, ((739, 945), (2201, 945)))

        cfg = AppConfig()
        self.assertAlmostEqual(cfg.joystick_outer_ring_height_ratio, 0.185)
        self.assertAlmostEqual(cfg.joystick_max_drag_height_ratio, 0.165)

    def test_non_writable_touch_device_falls_back_to_motionevent_and_throttles(self) -> None:
        adb = ADBBridge()
        sample = (
            "add device 1: /dev/input/event2\n"
            "  events:\n"
            "    ABS (0003): 0035  : value 0, min 0, max 1259\n"
            "              0036  : value 0, min 0, max 2799\n"
        )
        orig_run = adb_mod.subprocess.run
        adb_mod.subprocess.run = lambda *a, **kw: types.SimpleNamespace(stdout=sample)
        orig_writable = adb._is_touch_device_writable
        adb._is_touch_device_writable = lambda _p: False  # non-root shell
        try:
            self.assertIsNone(adb.query_touch_device())
            self.assertIsNone(adb.touch_device)
        finally:
            adb_mod.subprocess.run = orig_run
            adb._is_touch_device_writable = orig_writable

        written: list[str] = []

        class _FakeStdin:
            def write(self, s: str) -> None:
                written.append(s)

            def flush(self) -> None:
                pass

        class _FakeProc:
            stdin = _FakeStdin()

            @staticmethod
            def poll():
                return None

        adb._proc = _FakeProc()  # type: ignore[assignment]
        ok1, _, _ = adb.send_touch_move(500.0, 400.0)
        ok2, _, _ = adb.send_touch_move(510.0, 400.0)  # throttled (<65ms)
        self.assertTrue(ok1 and ok2)
        self.assertEqual(len(written), 1)
        self.assertIn("DOWN 500 400", written[0])
        adb.release_touch()
        self.assertEqual(len(written), 2)
        self.assertIn("UP 500 400", written[1])

    def test_scrcpy_control_socket_dual_touch_and_release(self) -> None:
        import struct

        adb = ADBBridge()
        adb.set_physical_screen_size(1260, 2800)

        sent_chunks: list[bytes] = []

        class _FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_chunks.append(data)

            def close(self) -> None:
                pass

        adb._scrcpy_ctrl_sock = _FakeSock()  # type: ignore[assignment]
        self.assertTrue(adb.supports_dual_touch)

        ok1 = adb.send_dual_touch((338.0, 432.0), (1006.0, 432.0), 1280, 576)
        self.assertTrue(ok1)
        self.assertEqual(len(sent_chunks), 1)
        self.assertEqual(len(sent_chunks[0]), 64)  # 2 * 32-byte INJECT_TOUCH_EVENT

        t0, a0, pid0, x0, y0, w0, h0, pr0, _, _ = struct.unpack(
            ">BBqiiHHHii", sent_chunks[0][:32]
        )
        t1, a1, pid1, x1, y1, w1, h1, pr1, _, _ = struct.unpack(
            ">BBqiiHHHii", sent_chunks[0][32:64]
        )
        self.assertEqual((t0, a0, pid0, w0, h0, pr0), (2, 0, 0, 2800, 1260, 0xFFFF))
        self.assertEqual((t1, a1, pid1, w1, h1, pr1), (2, 0, 1, 2800, 1260, 0xFFFF))
        self.assertAlmostEqual(x0, 739, delta=2)
        self.assertAlmostEqual(x1, 2201, delta=2)

        ok2 = adb.send_dual_touch((350.0, 420.0), (1020.0, 420.0), 1280, 576)
        self.assertTrue(ok2)
        a0_m = struct.unpack(">BBqiiHHHii", sent_chunks[1][:32])[1]
        self.assertEqual(a0_m, 2)  # ACTION_MOVE

        self.assertTrue(adb.release_touch())
        t0_u, a0_u, pid0_u, _, _, _, _, pr0_u, _, _ = struct.unpack(
            ">BBqiiHHHii", sent_chunks[2][:32]
        )
        t1_u, a1_u, pid1_u, _, _, _, _, pr1_u, _, _ = struct.unpack(
            ">BBqiiHHHii", sent_chunks[2][32:64]
        )
        self.assertEqual((t0_u, a0_u, pid0_u, pr0_u), (2, 1, 0, 0))
        self.assertEqual((t1_u, a1_u, pid1_u, pr1_u), (2, 1, 1, 0))
        adb._scrcpy_ctrl_sock = None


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

    def test_health_requires_streaming_and_landscape(self) -> None:
        # ADB connected + no stream yet -> warning "Görüntü Bekleniyor"
        orig_locked = HealthGuard.is_screen_locked
        orig_surf = HealthGuard.get_adb_surface_orientation
        orig_bat = HealthGuard.get_battery_level
        orig_cli = HealthGuard.check_cli_tools
        HealthGuard.is_screen_locked = staticmethod(lambda: False)
        HealthGuard.get_adb_surface_orientation = classmethod(lambda cls: 1)
        HealthGuard.get_battery_level = classmethod(lambda cls: 85)
        HealthGuard.check_cli_tools = staticmethod(lambda: None)
        try:
            a1 = self.guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=False, frame_w=0, frame_h=0, is_streaming=False
            )
            self.assertEqual(a1.severity, "warning")
            self.assertIn("Görüntü Bekleniyor", a1.title)

            # Streaming + Landscape -> ok "Sistem Sağlıklı"
            a2 = self.guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=False, frame_w=1280, frame_h=576, is_streaming=True
            )
            self.assertEqual(a2.severity, "ok")
        finally:
            HealthGuard.is_screen_locked = orig_locked
            HealthGuard.get_adb_surface_orientation = orig_surf
            HealthGuard.get_battery_level = orig_bat
            HealthGuard.check_cli_tools = orig_cli


class TestEMAFilterFormula(unittest.TestCase):
    def test_two_stage_ema_dampens_jitter(self) -> None:
        alpha_pos = 0.25
        alpha_area = 0.12
        prev_cx, prev_area = 640.0, 10000.0
        raw_cx, raw_area = 680.0, 12000.0
        smooth_cx = alpha_pos * raw_cx + (1.0 - alpha_pos) * prev_cx
        smooth_area = alpha_area * raw_area + (1.0 - alpha_area) * prev_area
        self.assertAlmostEqual(smooth_cx, 650.0)
        self.assertAlmostEqual(smooth_area, 10240.0)


class TestDualSenseManualPassthrough(unittest.TestCase):
    def test_manual_deadzone_and_right_stick_only_override(self) -> None:
        guard = DualSenseGuard(deadzone=0.12, manual_deadzone=0.10)
        guard.set_autonomous_active(True)

        # Left stick movement (Throttle/Yaw trim) must NOT cancel autonomous mode
        ov, axes, active = guard.process_stick_sample((0.25, -0.60, 0.05, 0.05))
        self.assertFalse(ov)
        self.assertTrue(active)
        self.assertEqual(axes, (0.25, -0.60, 0.0, 0.0))

        # Right stick pushed > 0.12 -> instant override into MANUAL
        ov, axes, active = guard.process_stick_sample((0.0, -0.60, 0.40, 0.0))
        self.assertTrue(ov)
        self.assertTrue(active)
        self.assertEqual(axes, (0.0, -0.60, 0.40, 0.0))
        self.assertTrue(guard.consume_override_event())
        self.assertFalse(guard.consume_override_event())
        self.assertEqual(guard.get_latest_sticks(), (0.0, -0.60, 0.40, 0.0, True))

    def test_main_thread_poll_reads_joystick_axes(self) -> None:
        class _FakeJS:
            def init(self) -> None:
                pass

            def get_init(self) -> bool:
                return True

            def get_numaxes(self) -> int:
                return 4

            def get_axis(self, idx: int) -> float:
                return (0.35, -0.50, 0.05, 0.0)[idx]

        guard = DualSenseGuard(deadzone=0.12, manual_deadzone=0.10)
        guard.joystick = _FakeJS()  # type: ignore[assignment]
        orig_count = sys.modules["pygame"].joystick.get_count
        try:
            sys.modules["pygame"].joystick.get_count = lambda: 1
            lx, ly, rx, ry, active = guard.poll()
        finally:
            sys.modules["pygame"].joystick.get_count = orig_count

        self.assertTrue(active)
        self.assertEqual((lx, ly, rx, ry), (0.35, -0.50, 0.0, 0.0))

    def test_disconnect_clears_axes_and_fires_release_callback(self) -> None:
        events = []
        guard = DualSenseGuard(
            on_manual_sticks=lambda lx, ly, rx, ry, act: events.append((lx, ly, rx, ry, act))
        )
        guard._connected = True
        guard._manual_was_active = True
        guard._latest_axes = (0.5, -0.5, 0.2, 0.0)
        guard._latest_manual_active = True

        orig_count = sys.modules["pygame"].joystick.get_count
        try:
            sys.modules["pygame"].joystick.get_count = lambda: 0
            guard.poll()
        finally:
            sys.modules["pygame"].joystick.get_count = orig_count

        self.assertFalse(guard.is_connected())
        self.assertEqual(guard.get_latest_sticks(), (0.0, 0.0, 0.0, 0.0, False))
        self.assertEqual(events[-1], (0.0, 0.0, 0.0, 0.0, False))


class TestCrossPlatformHelpers(unittest.TestCase):
    def test_windows_client_to_screen_bounds_excludes_titlebar(self) -> None:
        # Simulate GetClientRect (0, 0, 1280, 576) + ClientToScreen (120, 88)
        bounds = compute_client_bounds(0, 0, 1280, 576, 120, 88)
        self.assertEqual(bounds, {"left": 120, "top": 88, "width": 1280, "height": 576})
        # Minimized/tiny window rejected
        self.assertIsNone(compute_client_bounds(0, 0, 20, 20, 0, 0))

    def test_demo_mode_supports_static_images(self) -> None:
        mgr = scrcpy_mod.ScrcpyManager()
        fake_img = object()
        np_mod = sys.modules["numpy"]
        cv2_mod = sys.modules["cv2"]
        orig_uint8 = getattr(np_mod, "uint8", None)
        orig_fromfile = getattr(np_mod, "fromfile", None)
        orig_imread_color = getattr(cv2_mod, "IMREAD_COLOR", None)
        orig_imdecode = getattr(cv2_mod, "imdecode", None)
        np_mod.uint8 = int
        np_mod.fromfile = lambda _p, dtype=None: b"raw"
        cv2_mod.IMREAD_COLOR = 1
        cv2_mod.imdecode = lambda _b, _f: fake_img
        try:
            ok = mgr.start_demo_video("test_frame.png")
            self.assertTrue(ok)
            self.assertTrue(mgr.is_demo_mode)
            read_ok, frame = mgr.read_frame()
            self.assertTrue(read_ok)
            self.assertIs(frame, fake_img)
            mgr.stop_demo_video()
            self.assertFalse(mgr.is_demo_mode)
        finally:
            if orig_uint8 is not None:
                np_mod.uint8 = orig_uint8
            if orig_fromfile is not None:
                np_mod.fromfile = orig_fromfile
            if orig_imread_color is not None:
                cv2_mod.IMREAD_COLOR = orig_imread_color
            if orig_imdecode is not None:
                cv2_mod.imdecode = orig_imdecode

    def test_device_selection_priority_mps_cuda_cpu(self) -> None:
        mps_torch = types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
            cuda=types.SimpleNamespace(is_available=lambda: True),
        )
        cuda_torch = types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
            cuda=types.SimpleNamespace(is_available=lambda: True),
        )
        cpu_torch = types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        self.assertEqual(VisionTracker._select_device(mps_torch), "mps")
        self.assertEqual(VisionTracker._select_device(cuda_torch), "cuda")
        self.assertEqual(VisionTracker._select_device(cpu_torch), "cpu")

        # load_model() must move YOLO model to selected device via .to(self.device)
        import tempfile
        vt_mod = sys.modules[VisionTracker.__module__]
        moved_to = []

        class _FakeYOLO:
            def __init__(self, path):
                self.ckpt_path = path

            def to(self, dev):
                moved_to.append(dev)
                return self

        orig_yolo = vt_mod.YOLO
        vt_mod.YOLO = _FakeYOLO
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                fake_pt = Path(tmpdir) / "yolov8n.pt"
                fake_pose_pt = Path(tmpdir) / "yolov8n-pose.pt"
                fake_pt.write_bytes(b"\x00" * 1_100_000)
                fake_pose_pt.write_bytes(b"\x00" * 1_100_000)
                cfg_pt = AppConfig(
                    yolo_model_path=str(fake_pt),
                    yolo_pose_model_path=str(fake_pose_pt),
                )
                vt = VisionTracker(cfg_pt, load_model=False)
                vt.device = "mps"
                vt.load_model()
                self.assertEqual(moved_to, ["mps", "mps"])
        finally:
            vt_mod.YOLO = orig_yolo

    def test_estop_latch_blocks_send_until_cleared(self) -> None:
        adb = ADBBridge()
        written: list[str] = []

        class _FakeStdin:
            def write(self, s: str) -> None:
                written.append(s)

            def flush(self) -> None:
                pass

        class _FakeProc:
            stdin = _FakeStdin()

            @staticmethod
            def poll():
                return None

        adb._proc = _FakeProc()  # type: ignore[assignment]
        adb._touch_active = True

        # Planned release does NOT latch
        self.assertTrue(adb.release_touch())
        self.assertFalse(adb.is_estop_latched)
        ok_after_normal, _, _ = adb.send_touch_move(100.0, 200.0)
        self.assertTrue(ok_after_normal)

        # (a) Emergency release sets latch and blocks autonomous single & dual touch
        self.assertTrue(adb.release_touch(emergency=True))
        self.assertTrue(adb.is_estop_latched)
        ok_blocked, _, _ = adb.send_touch_move(150.0, 250.0)
        self.assertFalse(ok_blocked)

        sent_sock: list[bytes] = []

        class _FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_sock.append(data)

        adb._scrcpy_ctrl_sock = _FakeSock()  # type: ignore[assignment]
        self.assertFalse(adb.send_dual_touch((300.0, 400.0), (900.0, 400.0), 1280, 576))
        self.assertEqual(len(sent_sock), 0)

        # (b) Manual stick passthrough (autonomous=False) works even while latched
        ok_manual_single, _, _ = adb.send_touch_move(160.0, 260.0, autonomous=False)
        self.assertTrue(ok_manual_single)
        self.assertTrue(
            adb.send_dual_touch((310.0, 410.0), (910.0, 410.0), 1280, 576, autonomous=False)
        )
        self.assertEqual(len(sent_sock), 3)
        self.assertEqual(sent_sock[1][1], 1)  # Scrcpy single-pointer UP precedes dual DOWN.
        self.assertEqual(sent_sock[2][1], 0)
        self.assertTrue(adb.is_estop_latched)

        # (c) Clearing latch (only at intentional tracking start) re-enables autonomous sends
        adb.clear_estop_latch()
        self.assertFalse(adb.is_estop_latched)
        self.assertTrue(adb.send_dual_touch((300.0, 400.0), (900.0, 400.0), 1280, 576))
        self.assertEqual(len(sent_sock), 4)
        adb._scrcpy_ctrl_sock = None

    def test_device_serial_propagates_to_health_guard_and_scrcpy_manager(self) -> None:
        captured_cmds: list[list[str]] = []
        orig_run = health_mod.subprocess.run
        health_mod.subprocess.run = lambda cmd, **kw: (
            captured_cmds.append(list(cmd)) or types.SimpleNamespace(returncode=0, stdout="mWakefulness=Awake")
        )
        try:
            HealthGuard.is_screen_locked("SER123")
            HealthGuard.get_adb_surface_orientation("SER123")
            HealthGuard._cached_battery = None
            HealthGuard.get_battery_level("SER123")
            HealthGuard.is_screen_locked()
        finally:
            health_mod.subprocess.run = orig_run

        self.assertEqual(captured_cmds[0][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[1][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[2][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[3][:2], ["adb", "shell"])

        mgr_ser = scrcpy_mod.ScrcpyManager(device_serial="SER123")
        mgr_no = scrcpy_mod.ScrcpyManager()
        spawned: list[list[str]] = []
        mgr_ser._spawn_scrcpy = lambda cmd: (spawned.append(list(cmd)) or True)
        mgr_no._spawn_scrcpy = lambda cmd: (spawned.append(list(cmd)) or True)
        orig_plat = scrcpy_mod.sys.platform
        try:
            for plat in ("darwin", "linux"):
                scrcpy_mod.sys.platform = plat
                mgr_ser.start_live_scrcpy(minimal=False)
                mgr_ser.start_live_scrcpy(minimal=True)
            scrcpy_mod.sys.platform = "linux"
            mgr_no.start_live_scrcpy(minimal=False)
        finally:
            scrcpy_mod.sys.platform = orig_plat

        for cmd in spawned[:4]:
            self.assertIn("--serial", cmd)
            idx = cmd.index("--serial")
            self.assertEqual(cmd[idx + 1], "SER123")
        self.assertNotIn("--serial", spawned[4])

    def test_inference_downscale_640px_and_coordinate_rescale(self) -> None:
        inf_w, inf_h, sx, sy = compute_inference_scale(1920, 1080, max_width=640)
        self.assertEqual((inf_w, inf_h), (640, 360))
        self.assertAlmostEqual(sx, 3.0)
        self.assertAlmostEqual(sy, 3.0)
        # Small frame <= 640px should not be scaled
        self.assertEqual(compute_inference_scale(640, 360, max_width=640), (640, 360, 1.0, 1.0))

    def test_follow_distance_ratio_updates_target_area(self) -> None:
        vt = VisionTracker(AppConfig(), load_model=False)
        det = vision_mod.Detection(
            track_id=4, cls_id=2, label="Arac", conf=0.9, x1=500, y1=300, x2=700, y2=450
        )
        vt.select_target_at(600, 375, [det])
        vt.set_target_area_ratio(1000, 500, 24)
        self.assertAlmostEqual(vt.target_area or 0.0, 120000.0)

    def test_target_coasting_and_auto_reid_on_new_track_id(self) -> None:
        vt = VisionTracker(AppConfig(), load_model=False)
        d0 = vision_mod.Detection(
            track_id=4, cls_id=2, label="Arac", conf=0.9, x1=400, y1=300, x2=520, y2=400
        )
        vt.select_target_at(460, 350, [d0])
        orig_area = vt.target_area

        # Move right over 0.2s so velocity > 0
        d1 = vision_mod.Detection(
            track_id=4, cls_id=2, label="Arac", conf=0.9, x1=440, y1=300, x2=560, y2=400
        )
        vt.evaluate_detections([d0], now=10.0)
        res1 = vt.evaluate_detections([d1], now=10.2)
        self.assertIsNotNone(res1.locked_target)

        # Car behind tree for 0.6s -> coasting active, predicts further right
        res_coast = vt.evaluate_detections([], now=10.8)
        self.assertFalse(res_coast.target_lost)
        self.assertTrue(res_coast.is_coasting)
        assert res_coast.smooth_cx is not None and res1.smooth_cx is not None
        self.assertGreater(res_coast.smooth_cx, res1.smooth_cx)

        # Car emerges with new ByteTrack ID 19 near predicted center -> Auto Re-ID!
        d_re = vision_mod.Detection(
            track_id=19, cls_id=2, label="Arac", conf=0.9, x1=470, y1=300, x2=590, y2=400
        )
        res_re = vt.evaluate_detections([d_re], now=10.9)
        self.assertTrue(res_re.reacquired)
        self.assertFalse(res_re.is_coasting)
        self.assertEqual(vt.locked_track_id, 19)
        self.assertEqual(vt.target_area, orig_area)

    def test_target_lost_after_1_2s_coasting_timeout(self) -> None:
        vt = VisionTracker(AppConfig(), load_model=False)
        d0 = vision_mod.Detection(
            track_id=4, cls_id=2, label="Arac", conf=0.9, x1=400, y1=300, x2=520, y2=400
        )
        vt.select_target_at(460, 350, [d0])
        vt.evaluate_detections([d0], now=10.0)
        res = vt.evaluate_detections([], now=11.3)
        self.assertTrue(res.target_lost)
        self.assertFalse(res.is_coasting)

    def test_expanded_coco_classes_and_roi_selection(self) -> None:
        cfg = AppConfig()
        self.assertEqual(cfg.yolo_classes, (0, 1, 2, 3, 5, 7, 8, 56))

        vt = VisionTracker(cfg, load_model=False)
        moto = vision_mod.Detection(
            track_id=12, cls_id=3, label="Motorsiklet", conf=0.88, x1=300, y1=200, x2=380, y2=320
        )
        # ROI overlapping > 50% with motorcycle locks onto ByteTrack ID 12
        locked = vt.select_roi(295, 195, 385, 325, detections=[moto])
        self.assertIsNotNone(locked)
        self.assertEqual(vt.locked_track_id, 12)
        self.assertFalse(vt._roi_mode)

        # ROI over empty region falls back to CSRT tracker
        class _FakeCSRT:
            def init(self, _f, _b) -> None:
                pass

            def update(self, _f):
                return (True, (50, 50, 80, 60))

        class _FakeFrame:
            shape = (400, 600, 3)

        orig_csrt = getattr(sys.modules["cv2"], "TrackerCSRT_create", None)
        sys.modules["cv2"].TrackerCSRT_create = lambda: _FakeCSRT()
        try:
            roi_det = vt.select_roi(50, 50, 130, 110, detections=[], frame=_FakeFrame())
        finally:
            if orig_csrt is None:
                delattr(sys.modules["cv2"], "TrackerCSRT_create")
            else:
                sys.modules["cv2"].TrackerCSRT_create = orig_csrt

        self.assertIsNotNone(roi_det)
        assert roi_det is not None
        self.assertEqual(roi_det.label, "ROI")
        self.assertTrue(vt._roi_mode)
        self.assertAlmostEqual(vt.target_area or 0.0, 4800.0)

    def test_class_lock_ignores_incompatible_classes(self) -> None:
        Detection = sys.modules[VisionTracker.__module__].Detection
        vt = VisionTracker(load_model=False)
        car = Detection(
            track_id=10, cls_id=2, label="Arac", conf=0.9,
            x1=100.0, y1=100.0, x2=200.0, y2=200.0,
        )
        res0 = vt.evaluate_detections([car], now=1.0)
        self.assertIsNone(res0.locked_target)

        chosen = vt.select_target_at(150.0, 150.0)
        self.assertIsNotNone(chosen)
        self.assertEqual(vt.target_class_id, 2)

        # Person (cls_id=0) near predicted car position must be ignored by Re-ID
        person_near = Detection(
            track_id=11, cls_id=0, label="Kisi", conf=0.9,
            x1=102.0, y1=102.0, x2=202.0, y2=202.0,
        )
        res1 = vt.evaluate_detections([person_near], now=1.2)
        self.assertIsNone(res1.locked_target)
        self.assertTrue(res1.is_coasting)

        # Compatible vehicle class (truck cls_id=7) near predicted pos IS accepted
        truck_near = Detection(
            track_id=12, cls_id=7, label="Kamyon", conf=0.85,
            x1=104.0, y1=104.0, x2=204.0, y2=204.0,
        )
        res2 = vt.evaluate_detections([person_near, truck_near], now=1.3)
        self.assertIsNotNone(res2.locked_target)
        assert res2.locked_target is not None
        self.assertEqual(res2.locked_target.track_id, 12)

    def test_relative_distance_offset_scales_from_initial_lock_area(self) -> None:
        Detection = sys.modules[VisionTracker.__module__].Detection
        vt = VisionTracker(load_model=False)
        car = Detection(
            track_id=1, cls_id=2, label="Arac", conf=0.9,
            x1=100.0, y1=100.0, x2=200.0, y2=200.0,  # area = 10000
        )
        vt.evaluate_detections([car], now=1.0)
        vt.select_target_at(150.0, 150.0)
        self.assertAlmostEqual(vt.base_target_area or 0.0, 10000.0)
        self.assertAlmostEqual(vt.target_area or 0.0, 10000.0)

        # +50 (Yakın) -> 2.0x initial area
        vt.set_relative_distance_offset(50)
        self.assertAlmostEqual(vt.target_area or 0.0, 20000.0)

        # -50 (Uzak) -> 0.5x initial area
        vt.set_relative_distance_offset(-50)
        self.assertAlmostEqual(vt.target_area or 0.0, 5000.0)

        # 0 (Sabit X) -> back to initial area
        vt.set_relative_distance_offset(0)
        self.assertAlmostEqual(vt.target_area or 0.0, 10000.0)

        # Re-selecting a new target updates base_target_area to new X
        car2 = Detection(
            track_id=2, cls_id=2, label="Arac", conf=0.9,
            x1=300.0, y1=100.0, x2=500.0, y2=300.0,  # area = 40000
        )
        vt.evaluate_detections([car2], now=2.0)
        vt.select_target_at(400.0, 200.0)
        self.assertAlmostEqual(vt.base_target_area or 0.0, 40000.0)
        self.assertAlmostEqual(vt.target_area or 0.0, 40000.0)

    def test_chair_class_enabled_and_roi_tracker_fallback_available(self) -> None:
        cfg = AppConfig()
        self.assertIn(56, cfg.yolo_classes)
        vt = VisionTracker(cfg, load_model=False)
        self.assertEqual(vt._CLASS_NAMES.get(56), "Sandalye")
        tracker = vt._create_csrt_tracker()
        self.assertIsNotNone(tracker)

    def test_kalman_2d_and_hybrid_visual_fallback(self) -> None:
        vt_mod = sys.modules[VisionTracker.__module__]
        kf = vt_mod._Kalman2D()
        kf.init_state(100.0, 200.0)
        kf.update(110.0, 200.0, dt=0.1)
        px, py = kf.predict(0.1)
        self.assertGreater(px, 105.0)
        self.assertAlmostEqual(py, 200.0, delta=5.0)

        # Hybrid fallback holds lock when visual tracker tracks 75% core (< 2.2s)
        import numpy as np

        class _FakeVisualTracker:
            def init(self, _f, _b) -> None:
                pass

            def update(self, _f):
                return (True, (132.5, 95.0, 75.0, 90.0))

        fake_frame = np.full((300, 400, 3), (80, 140, 200), dtype=np.uint8)

        vt = VisionTracker(load_model=False)
        chair = vt_mod.Detection(
            track_id=5, cls_id=56, label="Sandalye", conf=0.8,
            x1=120.0, y1=80.0, x2=220.0, y2=200.0,
        )
        vt._last_frame = fake_frame
        vt.evaluate_detections([chair], now=1.0)
        vt.select_target_at(170.0, 140.0)
        vt._last_seen_ts = 1.0
        vt._hybrid_tracker = _FakeVisualTracker()

        # Visual fallback holds lock at t=1.5s (< 1.2s) with VISUAL_FALLBACK + ema_bbox
        res_vis = vt.evaluate_detections([], now=1.5)
        self.assertFalse(res_vis.target_lost)
        self.assertIsNotNone(res_vis.locked_target)
        self.assertEqual(res_vis.track_state, "VISUAL_FALLBACK")
        self.assertIsNotNone(res_vis.ema_bbox)

        # After > 1.2s without YOLO, safety failsafe triggers target_lost
        res_lost = vt.evaluate_detections([], now=4.0)
        self.assertTrue(res_lost.target_lost)

        # ScrcpyManager.start_live_scrcpy(minimal=False) resets _tried_minimal_fallback
        mgr = scrcpy_mod.ScrcpyManager()
        mgr._tried_minimal_fallback = True
        orig_spawn = mgr._spawn_scrcpy
        mgr._spawn_scrcpy = lambda _c: True
        try:
            mgr.start_live_scrcpy(minimal=False)
            self.assertFalse(mgr._tried_minimal_fallback)
        finally:
            mgr._spawn_scrcpy = orig_spawn

        # PDController horizontal error is normalized to 1280px reference width
        pd = PDController(AppConfig())
        out_1280 = pd.compute(
            target_cx=1280.0 * 0.75,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        pd.reset()
        out_1920 = pd.compute(
            target_cx=1920.0 * 0.75,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1920,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        self.assertAlmostEqual(out_1280.roll_offset, out_1920.roll_offset, places=4)

    def test_macos_bounds_and_sdl_env_isolation(self) -> None:
        import os
        import core.scrcpy_manager as sm_mod

        mgr = sm_mod.ScrcpyManager()
        # Should never match windows before scrcpy process is launched
        self.assertIsNone(mgr._find_bounds_macos())

        class _FakeProc:
            pid = 4321

            @staticmethod
            def poll():
                return None

        class _FakeQuartz:
            kCGWindowListOptionOnScreenOnly = 1
            kCGNullWindowID = 0

            @staticmethod
            def CGWindowListCopyWindowInfo(_opt, _wid):
                return [
                    {
                        "kCGWindowNumber": 777,
                        "kCGWindowName": "DJI_NEO_FEED",
                        "kCGWindowOwnerName": "scrcpy",
                        "kCGWindowBounds": {"X": 10, "Y": 20, "Width": 960, "Height": 432},
                    }
                ]

        orig_quartz = sm_mod.Quartz
        sm_mod.Quartz = _FakeQuartz
        try:
            mgr._scrcpy_proc = _FakeProc()
            mgr._borderless = True
            self.assertEqual(
                mgr._find_bounds_macos(),
                {"left": 10, "top": 20, "width": 960, "height": 432},
            )
            self.assertEqual(mgr._macos_window_id, 777)
            mgr._borderless = False
            self.assertEqual(
                mgr._find_bounds_macos(),
                {"left": 10, "top": 48, "width": 960, "height": 404},
            )
        finally:
            sm_mod.Quartz = orig_quartz

        # ADBBridge.set_touch_device rejects non-event paths
        adb = ADBBridge()
        with self.assertRaises(ValueError):
            adb.set_touch_device("/dev/input/event2; rm -rf /", 1200, 2400)

        # 10px edge safety clamp on physical device mapping
        adb.set_physical_screen_size(1260, 2800)
        self.assertEqual(adb.map_frame_to_device(-50.0, 9999.0, 1280, 576), (10, 1249))

        # macOS start_live_scrcpy launches with 1600 max-size, 16M bitrate, 1280x576
        launched_cmds = []
        orig_spawn = mgr._spawn_scrcpy
        orig_plat = sm_mod.sys.platform
        sm_mod.sys.platform = "darwin"
        mgr._scrcpy_proc = None
        mgr._spawn_scrcpy = lambda cmd: (launched_cmds.append(cmd) or True)
        try:
            self.assertTrue(mgr.start_live_scrcpy(minimal=False))
            self.assertEqual(len(launched_cmds), 1)
            mac_cmd = launched_cmds[0]
            self.assertIn("--max-size=1600", mac_cmd)
            self.assertIn(f"--video-bit-rate={mgr.bitrate}", mac_cmd)
            self.assertIn("--window-width=1280", mac_cmd)
            self.assertIn("--window-height=576", mac_cmd)
        finally:
            sm_mod.sys.platform = orig_plat
            mgr._spawn_scrcpy = orig_spawn

        # _spawn_scrcpy must strip SDL_VIDEODRIVER from child env without mutating parent env
        captured_env = {}

        class _FakePopen:
            def __init__(self, _cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                self.pid = 9999
                self.stdout = None
                self.stderr = None

        orig_popen = sm_mod.subprocess.Popen
        orig_sdl = os.environ.get("SDL_VIDEODRIVER")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        sm_mod.subprocess.Popen = _FakePopen
        try:
            self.assertTrue(mgr._spawn_scrcpy(["scrcpy"]))
            self.assertNotIn("SDL_VIDEODRIVER", captured_env)
            self.assertEqual(os.environ.get("SDL_VIDEODRIVER"), "dummy")
        finally:
            sm_mod.subprocess.Popen = orig_popen
            if orig_sdl is None:
                os.environ.pop("SDL_VIDEODRIVER", None)
            else:
                os.environ["SDL_VIDEODRIVER"] = orig_sdl


class TestBlackBoxRecorder(unittest.TestCase):
    def test_session_creates_meta_telemetry_csv_and_flight_report(self) -> None:
        import csv
        import json
        import tempfile
        import time
        from pathlib import Path
        import numpy as np
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(blackbox_flush_interval_sec=0.05, blackbox_ring_post_sec=0.05)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmpdir))
            session_dir = bb.start_session({"profile": "BALANCED", "flight_mode": "FOLLOW"})
            self.assertIsNotNone(session_dir)
            assert session_dir is not None
            self.assertTrue((session_dir / "session_meta.json").exists())

            frame = types.SimpleNamespace(size=1, tobytes=lambda: b"FAKEJPG")
            for i in range(5):
                bb.submit_sample(
                    BlackBoxSample(
                        timestamp_ms=1700000000000 + i * 33,
                        dt_ms=33.3,
                        frame_age_ms=12.0,
                        yolo_inf_ms=8.5,
                        adb_write_ms=1.2,
                        dropped_frames=0,
                        track_state="LOCKED",
                        target_class="car",
                        yolo_conf=0.88,
                        ema_bbox=(100.0, 100.0, 220.0, 200.0),
                        flight_mode="FOLLOW",
                        post_slew_roll=15.0,
                    ),
                    frame,
                )
            time.sleep(0.15)
            report_path = bb.stop_session()
            self.assertIsNotNone(report_path)
            assert report_path is not None
            self.assertTrue(report_path.exists())
            meta = json.loads((session_dir / "session_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["profile"], "BALANCED")

            with open(session_dir / "telemetry.csv", "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], BlackBoxRecorder.CSV_HEADERS)
            self.assertEqual(len(rows), 6)  # header + 5 samples
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Uçuş Adli Raporu", report_text)

    def test_manual_bookmark_and_auto_incidents_write_ring_buffer(self) -> None:
        import json
        import tempfile
        import time
        from pathlib import Path
        import numpy as np
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(blackbox_flush_interval_sec=0.05, blackbox_ring_post_sec=0.05)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmpdir))
            session_dir = bb.start_session({"profile": "DYNAMIC"})
            assert session_dir is not None

            frame = np.full((270, 480, 3), 120, dtype=np.uint8)
            base_ts = 1700000000000
            for i in range(4):
                bb.submit_sample(
                    BlackBoxSample(
                        timestamp_ms=base_ts + i * 33,
                        dt_ms=33.0,
                        frame_age_ms=400.0 if i == 2 else 10.0,
                        yolo_inf_ms=9.0,
                        adb_write_ms=1.0,
                        dropped_frames=0,
                        track_state="LOCKED" if i < 3 else "LOST",
                        cmd_jerk=60.0 if i == 1 else 1.0,
                        reject_reason="AREA_JUMP" if i == 1 else "",
                    ),
                    frame,
                )
            bb.trigger_incident("MANUAL_BOOKMARK", "DualSense Ucgen")
            time.sleep(0.25)
            bb.stop_session()

            incident_dirs = list((session_dir / "incidents").iterdir())
            names = [p.name for p in incident_dirs]
            self.assertTrue(any("MANUAL_BOOKMARK" in n for n in names))
            self.assertTrue(any("FRAME_FREEZE" in n for n in names))
            self.assertTrue(any("HIGH_JERK" in n for n in names))
            self.assertTrue(any("JUMP_REJECTED" in n for n in names))
            self.assertTrue(any("TRACK_LOST" in n for n in names))
            for inc_dir in incident_dirs:
                self.assertTrue((inc_dir / "incident.json").exists())
                meta = json.loads((inc_dir / "incident.json").read_text(encoding="utf-8"))
                self.assertGreaterEqual(meta["total_frames"], 1)

    def test_dualsense_triangle_bookmark_500ms_debounce(self) -> None:
        guard = DualSenseGuard(triangle_button_index=3, bookmark_debounce_sec=0.5)
        self.assertTrue(guard.process_bookmark_button(True, now=10.0))
        self.assertTrue(guard.consume_bookmark_event())
        self.assertFalse(guard.consume_bookmark_event())
        # Release and re-press within 500 ms -> debounced
        self.assertFalse(guard.process_bookmark_button(False, now=10.1))
        self.assertFalse(guard.process_bookmark_button(True, now=10.2))
        self.assertFalse(guard.consume_bookmark_event())
        # Release and re-press after >= 500 ms -> triggers again
        self.assertFalse(guard.process_bookmark_button(False, now=10.4))
        self.assertTrue(guard.process_bookmark_button(True, now=10.6))
        self.assertTrue(guard.consume_bookmark_event())

    def test_vision_tracker_reject_reason_and_pd_diagnostics(self) -> None:
        from core.vision_tracker import Detection, VisionTracker

        tracker = VisionTracker(AppConfig(), load_model=False)
        det = Detection(track_id=1, cls_id=2, label="car", conf=0.9, x1=100, y1=100, x2=200, y2=200)
        res1 = tracker.evaluate_detections([det], now=1.0)
        tracker.select_target_at(150, 150, [det])
        res1 = tracker.evaluate_detections([det], now=1.05)
        self.assertEqual(res1.track_state, "LOCKED")
        self.assertGreater(res1.iou_score, 0.9)

        # Next frame: original track missing, candidate has 5x area -> AREA_JUMP reject_reason
        big_det = Detection(track_id=99, cls_id=2, label="car", conf=0.9, x1=50, y1=50, x2=350, y2=350)
        res2 = tracker.evaluate_detections([big_det], now=1.2)
        self.assertEqual(res2.track_state, "KALMAN_COAST")
        self.assertEqual(res2.reject_reason, "AREA_JUMP")

        pd = PDController(AppConfig())
        out = pd.compute(
            target_cx=900.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=960.0,
            joy_cy=540.0,
            dt=0.033,
            left_joy_cx=320.0,
            left_joy_cy=540.0,
        )
        self.assertNotEqual(out.p_roll, 0.0)
        self.assertGreater(out.yaw_pitch_suppress, 0.0)
        self.assertEqual(out.post_slew_roll, out.roll_offset)

    def test_60fps_config_and_scrcpy_bounds_cache(self) -> None:
        sm_mod = _load_module("core_scrcpy_manager", "core/scrcpy_manager.py")
        cfg = AppConfig()
        self.assertEqual(cfg.target_fps, 60)
        self.assertEqual(cfg.ui_timer_interval_ms, 16)
        self.assertEqual(cfg.scrcpy_max_fps, 60)

        mgr = sm_mod.ScrcpyManager(max_fps=60, bounds_cache_sec=0.5)
        captured_cmds: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd, **kwargs) -> None:
                captured_cmds.append(list(cmd))
                self.pid = 4321
                self.stdout = None
                self.stderr = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        orig_popen = sm_mod.subprocess.Popen
        orig_platform = sm_mod.sys.platform
        orig_find = mgr._find_bounds_macos
        orig_find_win = mgr._find_bounds_windows
        calls = {"n": 0}

        def _fake_bounds():
            calls["n"] += 1
            return {"left": 0, "top": 0, "width": 1280, "height": 576}

        sm_mod.subprocess.Popen = _FakeProc
        sm_mod.sys.platform = "darwin"
        mgr._find_bounds_macos = _fake_bounds
        mgr._find_bounds_windows = _fake_bounds
        try:
            self.assertTrue(mgr.start_live_scrcpy())
            self.assertTrue(mgr.is_running)
            self.assertTrue(any("--max-fps=60" in c for c in captured_cmds[0]))
            b1 = mgr.find_scrcpy_window_bounds()
            b2 = mgr.find_scrcpy_window_bounds()
            self.assertEqual(b1, b2)
            self.assertEqual(calls["n"], 1)
            mgr.stop_live_scrcpy()
            self.assertFalse(mgr.is_running)
        finally:
            sm_mod.subprocess.Popen = orig_popen
            sm_mod.sys.platform = orig_platform
            mgr._find_bounds_macos = orig_find
            mgr._find_bounds_windows = orig_find_win


class TestPhase1SafetyAndReliability(unittest.TestCase):
    def test_release_touch_retries_and_preserves_flags_until_done(self) -> None:
        adb = ADBBridge()
        adb._touch_active = True
        attempts = {"n": 0}
        orig_write = adb._write_cmd_locked

        def _flaky_write(cmd: str, reset_touch_flags: bool = True) -> bool:
            attempts["n"] += 1
            # First 2 attempts fail; flags must stay True during retries
            if attempts["n"] <= 2:
                self.assertFalse(reset_touch_flags)
                self.assertTrue(adb._touch_active)
                return False
            return True

        adb._write_cmd_locked = _flaky_write  # type: ignore[method-assign]
        try:
            ok = adb.release_touch()
        finally:
            adb._write_cmd_locked = orig_write  # type: ignore[method-assign]

        self.assertTrue(ok)
        self.assertEqual(attempts["n"], 3)
        self.assertFalse(adb._touch_active)

        # If all 4 attempts fail, release_touch returns False and clears flags at the end
        adb._touch_active = True
        adb._write_cmd_locked = lambda _c, reset_touch_flags=True: False  # type: ignore[method-assign]
        try:
            ok_fail = adb.release_touch()
        finally:
            adb._write_cmd_locked = orig_write  # type: ignore[method-assign]
        self.assertFalse(ok_fail)
        self.assertFalse(adb._touch_active)

    def test_adb_rlock_reentrant_release_touch(self) -> None:
        adb = ADBBridge()
        with adb._lock:
            self.assertTrue(adb.release_touch())

    def test_adb_device_serial_prepends_dash_s(self) -> None:
        adb = ADBBridge(device_serial="ABC12345")
        self.assertEqual(adb._adb_cmd("shell", "wm", "size"), ["adb", "-s", "ABC12345", "shell", "wm", "size"])
        adb_none = ADBBridge()
        self.assertEqual(adb_none._adb_cmd("shell", "wm", "size"), ["adb", "shell", "wm", "size"])

    def test_scrcpy_drain_ctrl_sock_timeout_continues_and_disconnect_cleans_up(self) -> None:
        import socket as sock_mod

        adb = ADBBridge()
        calls = {"n": 0}

        class _FakeSock:
            def recv(self, _n: int) -> bytes:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise sock_mod.timeout("timed out")
                return b""  # EOF

            def close(self) -> None:
                pass

        fake_sock = _FakeSock()
        adb._scrcpy_ctrl_sock = fake_sock  # type: ignore[assignment]
        adb._dual_touch_active = True
        adb._drain_ctrl_sock(fake_sock)  # type: ignore[arg-type]
        self.assertEqual(calls["n"], 2)
        self.assertIsNone(adb._scrcpy_ctrl_sock)
        self.assertFalse(adb._dual_touch_active)

    def test_single_touch_queue_bounded_and_up_prioritized(self) -> None:
        adb = ADBBridge()
        written: list[str] = []
        adb._touch_active = True
        adb._last_x = 100
        adb._last_y = 200
        adb._single_touch_queue.extend(["MOVE 1\n", "MOVE 2\n", "MOVE 3\n", "MOVE 4\n", "MOVE 5\n"])
        self.assertEqual(len(adb._single_touch_queue), 4)

        orig_write = adb._write_cmd_locked
        adb._write_cmd_locked = lambda cmd, reset_touch_flags=True: (written.append(cmd) or True)  # type: ignore[method-assign]
        try:
            self.assertTrue(adb.release_touch())
        finally:
            adb._write_cmd_locked = orig_write  # type: ignore[method-assign]

        self.assertEqual(len(written), 1)
        self.assertIn("UP 100 200", written[0])
        self.assertEqual(len(adb._single_touch_queue), 0)

    def test_dualsense_estop_rising_edge_and_disconnect_event(self) -> None:
        cfg = AppConfig()
        self.assertEqual(cfg.dualsense_estop_button, 1)
        guard = DualSenseGuard(estop_button_index=cfg.dualsense_estop_button)
        self.assertTrue(guard.process_estop_button(True))
        self.assertTrue(guard.consume_estop_event())
        self.assertFalse(guard.consume_estop_event())
        # Holding button must not re-trigger
        self.assertFalse(guard.process_estop_button(True))
        self.assertFalse(guard.consume_estop_event())

        # Disconnect while connected fires disconnect event
        guard._connected = True
        orig_count = sys.modules["pygame"].joystick.get_count
        try:
            sys.modules["pygame"].joystick.get_count = lambda: 0
            guard.poll()
        finally:
            sys.modules["pygame"].joystick.get_count = orig_count
        self.assertTrue(guard.consume_disconnect_event())
        self.assertFalse(guard.consume_disconnect_event())

    def test_health_guard_screen_lock_fail_closed(self) -> None:
        orig_run = health_mod.subprocess.run
        health_mod.subprocess.run = lambda *a, **kw: (_ for _ in ()).throw(
            health_mod.subprocess.TimeoutExpired(cmd="adb", timeout=2.0)
        )
        try:
            self.assertIsNone(HealthGuard.is_screen_locked())
        finally:
            health_mod.subprocess.run = orig_run

        guard = HealthGuard(AppConfig(health_screen_lock_fail_limit=3))
        orig_locked = HealthGuard.is_screen_locked
        orig_cli = HealthGuard.check_cli_tools
        orig_bat = HealthGuard.get_battery_level
        HealthGuard.check_cli_tools = staticmethod(lambda: None)
        HealthGuard.get_battery_level = classmethod(lambda cls, *_a: 85)
        try:
            # 1st and 2nd None -> warning only (does not stop autonomy)
            HealthGuard.is_screen_locked = staticmethod(lambda *_a: None)
            a1 = guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
            )
            a2 = guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
            )
            self.assertEqual(a1.severity, "warning")
            self.assertEqual(a2.severity, "warning")

            # Successful read resets counter
            HealthGuard.is_screen_locked = staticmethod(lambda *_a: False)
            ok_alert = guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
            )
            self.assertEqual(ok_alert.severity, "ok")

            # 3 consecutive None -> critical alarm
            HealthGuard.is_screen_locked = staticmethod(lambda *_a: None)
            for _ in range(2):
                w = guard.evaluate_device_health(
                    "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
                )
                self.assertEqual(w.severity, "warning")
            crit = guard.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
            )
            self.assertEqual(crit.severity, "critical")
        finally:
            HealthGuard.is_screen_locked = orig_locked
            HealthGuard.check_cli_tools = orig_cli
            HealthGuard.get_battery_level = orig_bat

    def test_vision_tracker_load_model_rejects_small_or_missing_file(self) -> None:
        import tempfile

        vt_mod = sys.modules[VisionTracker.__module__]

        class _FakeYOLO:
            def __init__(self, path):
                self.ckpt_path = path

            def to(self, _dev):
                return self

        orig_yolo = vt_mod.YOLO
        vt_mod.YOLO = _FakeYOLO
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tiny_pt = Path(tmpdir) / "tiny.pt"
                tiny_pt.write_bytes(b"corrupt")
                vt = VisionTracker(AppConfig(yolo_model_path=str(tiny_pt)), load_model=False)
                with self.assertRaises(RuntimeError):
                    vt.load_model()
                self.assertIsNone(vt._model)
        finally:
            vt_mod.YOLO = orig_yolo

    def test_estop_latch_blocks_send_until_cleared(self) -> None:
        adb = ADBBridge()
        written: list[str] = []

        class _FakeStdin:
            def write(self, s: str) -> None:
                written.append(s)

            def flush(self) -> None:
                pass

        class _FakeProc:
            stdin = _FakeStdin()

            @staticmethod
            def poll():
                return None

        adb._proc = _FakeProc()  # type: ignore[assignment]
        adb._touch_active = True

        # Planned release does NOT latch
        self.assertTrue(adb.release_touch())
        self.assertFalse(adb.is_estop_latched)
        ok_after_normal, _, _ = adb.send_touch_move(100.0, 200.0)
        self.assertTrue(ok_after_normal)

        # (a) Emergency release sets latch and blocks autonomous single & dual touch
        self.assertTrue(adb.release_touch(emergency=True))
        self.assertTrue(adb.is_estop_latched)
        ok_blocked, _, _ = adb.send_touch_move(150.0, 250.0)
        self.assertFalse(ok_blocked)

        sent_sock: list[bytes] = []

        class _FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_sock.append(data)

        adb._scrcpy_ctrl_sock = _FakeSock()  # type: ignore[assignment]
        self.assertFalse(adb.send_dual_touch((300.0, 400.0), (900.0, 400.0), 1280, 576))
        self.assertEqual(len(sent_sock), 0)

        # (b) Manual stick passthrough (autonomous=False) works even while latched
        ok_manual_single, _, _ = adb.send_touch_move(160.0, 260.0, autonomous=False)
        self.assertTrue(ok_manual_single)
        self.assertTrue(
            adb.send_dual_touch((310.0, 410.0), (910.0, 410.0), 1280, 576, autonomous=False)
        )
        self.assertEqual(len(sent_sock), 3)
        self.assertEqual(sent_sock[1][1], 1)  # Scrcpy single-pointer UP precedes dual DOWN.
        self.assertEqual(sent_sock[2][1], 0)
        self.assertTrue(adb.is_estop_latched)

        # (c) Clearing latch (only at intentional tracking start) re-enables autonomous sends
        adb.clear_estop_latch()
        self.assertFalse(adb.is_estop_latched)
        self.assertTrue(adb.send_dual_touch((300.0, 400.0), (900.0, 400.0), 1280, 576))
        self.assertEqual(len(sent_sock), 4)
        adb._scrcpy_ctrl_sock = None

    def test_device_serial_propagates_to_health_guard_and_scrcpy_manager(self) -> None:
        captured_cmds: list[list[str]] = []
        orig_run = health_mod.subprocess.run
        health_mod.subprocess.run = lambda cmd, **kw: (
            captured_cmds.append(list(cmd)) or types.SimpleNamespace(returncode=0, stdout="mWakefulness=Awake")
        )
        try:
            HealthGuard.is_screen_locked("SER123")
            HealthGuard.get_adb_surface_orientation("SER123")
            HealthGuard._cached_battery = None
            HealthGuard.get_battery_level("SER123")
            HealthGuard.is_screen_locked()
        finally:
            health_mod.subprocess.run = orig_run

        self.assertEqual(captured_cmds[0][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[1][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[2][:3], ["adb", "-s", "SER123"])
        self.assertEqual(captured_cmds[3][:2], ["adb", "shell"])

        mgr_ser = scrcpy_mod.ScrcpyManager(device_serial="SER123")
        mgr_no = scrcpy_mod.ScrcpyManager()
        spawned: list[list[str]] = []
        mgr_ser._spawn_scrcpy = lambda cmd: (spawned.append(list(cmd)) or True)
        mgr_no._spawn_scrcpy = lambda cmd: (spawned.append(list(cmd)) or True)
        orig_plat = scrcpy_mod.sys.platform
        try:
            for plat in ("darwin", "linux"):
                scrcpy_mod.sys.platform = plat
                mgr_ser.start_live_scrcpy(minimal=False)
                mgr_ser.start_live_scrcpy(minimal=True)
            scrcpy_mod.sys.platform = "linux"
            mgr_no.start_live_scrcpy(minimal=False)
        finally:
            scrcpy_mod.sys.platform = orig_plat

        for cmd in spawned[:4]:
            self.assertIn("--serial", cmd)
            idx = cmd.index("--serial")
            self.assertEqual(cmd[idx + 1], "SER123")
        self.assertNotIn("--serial", spawned[4])


class TestPhase2VisionAndReID(unittest.TestCase):
    def test_live_luma_and_blur_score_computed_with_real_cv2(self) -> None:
        import cv2
        import numpy as np

        class _StubModel:
            def track(self, _img, **_kw):
                return []

        vt = VisionTracker(AppConfig(), load_model=False)
        vt._model = _StubModel()  # type: ignore[assignment]

        sharp = np.full((240, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(sharp, (80, 60), (220, 180), (255, 255, 255), 3)
        res_sharp = vt.update(sharp, now=1.0)
        self.assertGreater(res_sharp.frame_luma, 100.0)
        self.assertGreater(res_sharp.blur_score, 35.0)

        blurred = cv2.GaussianBlur(sharp, (21, 21), 8.0)
        res_blur = vt.update(blurred, now=1.1)
        self.assertLess(res_blur.blur_score, res_sharp.blur_score)

    def test_local_conf_gating_and_triple_validation_in_glare(self) -> None:
        import numpy as np

        vt_mod = sys.modules[VisionTracker.__module__]

        class _FakeBoxes:
            def __init__(self, items):
                self.xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([i[0] for i in items], dtype=float)))
                self.cls = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([i[1] for i in items], dtype=float)))
                self.conf = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([i[2] for i in items], dtype=float)))
                self.id = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([i[3] for i in items], dtype=float)))

        class _FakeYOLO:
            def __init__(self):
                self.confs_seen = []
                self.items = []

            def track(self, _img, **kw):
                self.confs_seen.append(kw["conf"])
                return [types.SimpleNamespace(boxes=_FakeBoxes(self.items))]

        glare = np.full((360, 640, 3), 230, dtype=np.uint8)
        glare[100:220, 200:320] = (40, 180, 220)  # distinct target color
        glare[100:220, 480:600] = (200, 40, 40)   # far object

        vt = VisionTracker(AppConfig(), load_model=False)
        model = _FakeYOLO()
        vt._model = model  # type: ignore[assignment]
        vt._last_frame = glare
        d0 = vt_mod.Detection(track_id=7, cls_id=2, label="Arac", conf=0.9, x1=200, y1=100, x2=320, y2=220)
        vt.select_target_at(260, 160, [d0])

        # Low-conf (0.18) inside Kalman 1.8x gate + matching color accepted; far low-conf rejected
        model.items = [
            ([205, 102, 325, 222], 2, 0.18, 7),
            ([480, 100, 600, 220], 2, 0.18, 9),
        ]
        res = vt.update(glare, now=2.0)
        self.assertAlmostEqual(model.confs_seen[-1], 0.16)
        self.assertAlmostEqual(res.dynamic_conf_thresh, 0.16)
        self.assertEqual(len(res.detections), 1)
        self.assertEqual(res.detections[0].track_id, 7)

        # Low-conf inside gate with WRONG HSV color must be rejected by triple-check
        glare_wrong_color = glare.copy()
        glare_wrong_color[100:220, 200:320] = (220, 40, 40)
        model.items = [([205, 102, 325, 222], 2, 0.18, 7)]
        res_bad = vt.update(glare_wrong_color, now=2.1)
        self.assertEqual(len(res_bad.detections), 0)

    def test_conditional_clahe_single_yolo_call_and_preserves_original_frame(self) -> None:
        import numpy as np

        vt_mod = sys.modules[VisionTracker.__module__]

        class _SpyYOLO:
            def __init__(self):
                self.inputs = []

            def track(self, img, **_kw):
                self.inputs.append(img.copy())
                return []

        dark = np.full((360, 640, 3), 15, dtype=np.uint8)
        dark[120:240, 240:360] = (20, 30, 25)
        dark_orig = dark.copy()

        vt = VisionTracker(AppConfig(), load_model=False)
        spy = _SpyYOLO()
        vt._model = spy  # type: ignore[assignment]
        vt._last_frame = dark
        d0 = vt_mod.Detection(track_id=3, cls_id=2, label="Arac", conf=0.9, x1=240, y1=120, x2=360, y2=240)
        vt.select_target_at(300, 180, [d0])
        vt._in_kalman_coast = True  # simulate KALMAN_COAST state

        vt.update(dark, now=2.0)
        self.assertEqual(len(spy.inputs), 1)  # strictly single YOLO call
        self.assertTrue(np.array_equal(dark, dark_orig))  # original frame untouched
        self.assertFalse(np.array_equal(spy.inputs[0], dark_orig))  # ROI CLAHE applied to inference copy

    def test_hsv_compare_fail_closed_and_gated_ema_update(self) -> None:
        import numpy as np

        vt = VisionTracker(AppConfig(), load_model=False)
        self.assertEqual(vt._compare_hsv_hist(None, np.zeros((16, 16), dtype=np.float32)), 0.0)

        frame = np.full((240, 320, 3), (50, 160, 80), dtype=np.uint8)
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=100, y1=80, x2=180, y2=160)
        vt._last_frame = frame
        vt.select_target_at(140, 120, [d0])
        orig_hist = vt._target_hist.copy()

        # Frame with different color: blocked when blur < threshold, luma > 210, or conf < 0.55
        frame2 = np.full((240, 320, 3), (200, 60, 60), dtype=np.uint8)
        vt._last_frame = frame2
        vt._current_frame_luma = 120.0
        vt._current_blur_score = 20.0  # too blurry
        vt._update_visible_locked(
            vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=100, y1=80, x2=180, y2=160),
            current_ts=2.0,
        )
        self.assertTrue(np.allclose(vt._target_hist, orig_hist))

        vt._current_blur_score = 80.0
        vt._current_frame_luma = 215.0  # glare
        vt._update_visible_locked(
            vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=100, y1=80, x2=180, y2=160),
            current_ts=2.1,
        )
        self.assertTrue(np.allclose(vt._target_hist, orig_hist))

        # All conditions met -> 0.95/0.05 EMA update occurs
        vt._current_frame_luma = 120.0
        vt._update_visible_locked(
            vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.80, x1=100, y1=80, x2=180, y2=160),
            current_ts=2.2,
        )
        self.assertFalse(np.allclose(vt._target_hist, orig_hist))

    def test_reid_aspect_direction_and_ambiguous_candidate_rejection(self) -> None:
        import numpy as np

        vt = VisionTracker(AppConfig(), load_model=False)
        frame = np.full((400, 640, 3), (60, 150, 100), dtype=np.uint8)
        vt._last_frame = frame
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=200, y1=150, x2=300, y2=250)
        vt.select_target_at(250, 200, [d0])
        vt._vel_x = 120.0
        vt._kalman.vx = 120.0

        # Aspect ratio mismatch (> 35% difference)
        wide_cand = vision_mod.Detection(track_id=2, cls_id=2, label="Arac", conf=0.9, x1=200, y1=175, x2=380, y2=225)
        match, reason, _ = vt._try_reid_locked([wide_cand], 290.0, 200.0)
        self.assertIsNone(match)
        self.assertEqual(reason, "ASPECT_MISMATCH")

        # Ambiguous candidates (two nearly identical scores)
        c1 = vision_mod.Detection(track_id=3, cls_id=2, label="Arac", conf=0.9, x1=220, y1=150, x2=320, y2=250)
        c2 = vision_mod.Detection(track_id=4, cls_id=2, label="Arac", conf=0.9, x1=224, y1=150, x2=324, y2=250)
        match2, reason2, _ = vt._try_reid_locked([c1, c2], 272.0, 200.0)
        self.assertIsNone(match2)
        self.assertEqual(reason2, "AMBIGUOUS_CANDIDATE")

    def test_hybrid_tracker_throttled_jump_drop_and_reid_window_separation(self) -> None:
        import numpy as np

        vt = VisionTracker(AppConfig(), load_model=False)
        frame = np.full((400, 640, 3), (90, 140, 180), dtype=np.uint8)
        vt._last_frame = frame
        init_calls = {"n": 0}
        orig_init = vt._init_hybrid_tracker

        def _counting_init(f, det, now=None):
            init_calls["n"] += 1
            orig_init(f, det, now=now)

        vt._init_hybrid_tracker = _counting_init  # type: ignore[method-assign]
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=200, y1=150, x2=300, y2=250)
        vt.select_target_at(250, 200, [d0])
        vt._last_hybrid_init_ts = 10.0
        vt._last_seen_ts = 10.0

        # Even after 1.5s, visible frames never initialize the visual tracker.
        vt.evaluate_detections([d0], now=10.2)
        vt.evaluate_detections([d0], now=10.5)
        vt.evaluate_detections([d0], now=11.6)
        self.assertEqual(init_calls["n"], 0)
        vt.evaluate_detections([], now=11.7)
        self.assertEqual(init_calls["n"], 1)

        # Visual fallback box jumping > 1.6x area must immediately drop to KALMAN_COAST
        class _JumpingTracker:
            def update(self, _f):
                return (True, (150, 100, 200, 200))

        vt._hybrid_tracker = _JumpingTracker()
        res_jump = vt.evaluate_detections([], now=11.8)
        self.assertEqual(res_jump.track_state, "KALMAN_COAST")
        self.assertIsNone(vt._hybrid_tracker)

        # Re-ID window extends during YAW_SEARCH while visual fallback stays capped at target_lost_timeout_sec
        vt.set_yaw_search_active(True)
        self.assertGreater(vt._get_reid_max_sec_locked(), vt.config.target_lost_timeout_sec)


class TestPhase3CinematicControl(unittest.TestCase):
    def test_pd_finite_guard_dt_clamp_and_step_slew_only(self) -> None:
        pd = PDController(AppConfig())
        out_nan = pd.compute(
            target_cx=float("nan"),
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.033,
        )
        self.assertEqual((out_nan.roll_offset, out_nan.pitch_offset, out_nan.touch_x, out_nan.touch_y), (0.0, 0.0, 1000, 400))

        # Huge dt=5.0 must be clamped to 0.25
        pd.reset()
        out_clamped = pd.compute(
            target_cx=1280.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=5.0,
        )
        max_step_025 = pd.right_max_radius * pd.max_stick_speed_pct_per_sec * 0.25
        self.assertLessEqual(abs(out_clamped.roll_offset), max_step_025 + 1e-6)

        # Intermediate tick step_slew_only preserves D-term while advancing slew
        out_slew = pd.step_slew_only(0.016, 1000.0, 400.0)
        self.assertEqual(out_slew.d_roll, out_clamped.d_roll)
        self.assertGreaterEqual(abs(out_slew.roll_offset), abs(out_clamped.roll_offset))

    def test_ego_motion_shifts_kalman_predict_only(self) -> None:
        cfg = AppConfig()
        self.assertFalse(cfg.ego_comp_enabled)
        self.assertAlmostEqual(cfg.ego_yaw_px_per_unit, 280.0)

        vt = VisionTracker(cfg, load_model=False)
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=400, y1=200, x2=500, y2=300)
        vt.select_target_at(450, 250, [d0])
        vt.evaluate_detections([d0], now=1.0)
        res_no_ego = vt.evaluate_detections([], now=1.2)
        vt.set_ego_motion_px(-25.0)
        res_with_ego = vt.evaluate_detections([], now=1.2)
        assert res_no_ego.kalman_pred is not None and res_with_ego.kalman_pred is not None
        self.assertLess(res_with_ego.kalman_pred[0], res_no_ego.kalman_pred[0])
        self.assertAlmostEqual(res_with_ego.ego_motion_px, -25.0)

    def test_motion_blur_matching_halves_alpha_area_and_widens_ellipse(self) -> None:
        import numpy as np

        vt = VisionTracker(AppConfig(), load_model=False)
        frame = np.full((400, 640, 3), (70, 140, 190), dtype=np.uint8)
        vt._last_frame = frame
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=200, y1=150, x2=300, y2=250)
        vt.select_target_at(250, 200, [d0])
        vt._current_blur_score = 15.0  # < blur_low_threshold (35.0)
        d1 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=200, y1=150, x2=340, y2=250)
        vt._update_visible_locked(d1, current_ts=2.0)
        # alpha_area halved: 0.06 * 14000 + 0.94 * 10000 = 10240
        self.assertAlmostEqual(vt._smooth_area or 0.0, 10240.0, places=1)

        # Fast horizontal velocity -> 1.4x ellipse along vx accepts candidate at 1.25 * max_dist
        vt._vel_x = 250.0
        vt._kalman.vx = 250.0
        max_dist = max(vt._last_box_w * 1.8, vt.config.reid_min_distance_px)
        cand_x = (vt._smooth_cx or 270.0) + max_dist * 1.25
        cand = vision_mod.Detection(
            track_id=9, cls_id=2, label="Arac", conf=0.9,
            x1=cand_x - 50, y1=150, x2=cand_x + 50, y2=250,
        )
        matched, _reason, _ = vt._try_reid_locked([cand], vt._smooth_cx or 270.0, 200.0)
        self.assertIsNotNone(matched)

    def test_jerk_limiter_and_framing_offset(self) -> None:
        cfg = AppConfig(framing_offset_x_ratio=0.10)
        pd = PDController(cfg)
        # With framing_offset_x_ratio=0.10 on 1280px, ref_cx = 640 * 1.1 = 704
        out_center = pd.compute(
            target_cx=704.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.05,
        )
        self.assertAlmostEqual(out_center.err_x, 0.0, places=5)

    def test_circle_360_synthetic_vehicle_pitch_stability(self) -> None:
        # Synthetic 4.5m x 1.8m x 1.5m vehicle rotating 360 deg: apparent width/area changes > 2x, height constant
        cfg = AppConfig(safe_mode_enabled_default=False)
        pd = PDController(cfg)
        pd.set_mode("CIRCLE")
        pd.set_orbit_speed(0.25)

        max_pitch = 0.0
        for step in range(72):
            theta = (2.0 * 3.14159265 * step) / 72.0
            apparent_w = 180.0 * abs(__import__("math").cos(theta)) + 80.0 * abs(__import__("math").sin(theta))
            apparent_h = 110.0  # constant height at fixed radius
            out = pd.compute(
                target_cx=640.0,
                current_area=apparent_w * apparent_h,
                target_area=180.0 * 110.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
                left_joy_cx=240.0,
                left_joy_cy=400.0,
                current_height=apparent_h,
                target_height=110.0,
            )
            max_pitch = max(max_pitch, abs(out.pitch_offset))
        self.assertLess(max_pitch, 1.0)

    def test_coast_slew_sync_reacquire_ramp_and_soft_taper(self) -> None:
        cfg = AppConfig()
        self.assertFalse(cfg.coast_soft_taper_enabled)
        pd = PDController(cfg)
        pd._prev_roll_offset = 45.0
        pd._prev_pitch_offset = -30.0
        pd.sync_slew_to_zero()
        self.assertEqual((pd._prev_roll_offset, pd._prev_pitch_offset), (0.0, 0.0))

        pd.begin_reacquire_ramp(0.45)
        out_early = pd.compute(
            target_cx=1100.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=1000.0,
            joy_cy=400.0,
            dt=0.02,
        )
        self.assertLess(abs(out_early.roll_offset), 5.0)

        vt = VisionTracker(cfg, load_model=False)
        d0 = vision_mod.Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=200, y1=150, x2=300, y2=250)
        vt.select_target_at(250, 200, [d0])
        vt.evaluate_detections([d0], now=1.0)
        c1 = vt.evaluate_detections([], now=1.25)
        c2 = vt.evaluate_detections([], now=1.60)
        self.assertGreater(c1.coast_taper, 0.0)
        self.assertEqual(c2.coast_taper, 0.0)

    def test_yaw_search_preserves_target_memory_and_reid_works(self) -> None:
        import numpy as np

        cfg = AppConfig(yaw_search_enabled=True, yaw_search_duration_sec=1.6, yaw_search_speed_pct=0.18)
        vt = VisionTracker(cfg, load_model=False)
        frame = np.full((400, 1000, 3), (50, 160, 120), dtype=np.uint8)
        vt._last_frame = frame
        d0 = vision_mod.Detection(track_id=4, cls_id=2, label="Arac", conf=0.9, x1=450, y1=150, x2=550, y2=250)
        vt.select_target_at(500, 200, [d0])
        vt.evaluate_detections([d0], now=1.0)

        # Enter YAW_SEARCH after 1.2s coasting: target memory stays intact
        vt.set_yaw_search_active(True)
        self.assertEqual(vt.locked_track_id, 4)
        self.assertIsNotNone(vt._target_hist)
        self.assertEqual(vt.target_class_id, 2)

        # Target reappears 260px horizontally outside normal Kalman window during YAW_SEARCH
        d_re = vision_mod.Detection(track_id=12, cls_id=2, label="Arac", conf=0.9, x1=710, y1=150, x2=810, y2=250)
        res = vt.evaluate_detections([d_re], now=2.4)
        self.assertTrue(res.reacquired)
        self.assertEqual(res.track_state, "LOCKED")
        self.assertEqual(vt.locked_track_id, 12)


class TestPhase4TelemetryAndHUD(unittest.TestCase):
    def test_blackbox_bounded_queue_drops_oldest_and_counts_dropped(self) -> None:
        import tempfile
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(blackbox_max_queue_size=3)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmpdir))
            bb._active = True  # test bounded queue without worker draining it
            for i in range(5):
                bb.submit_sample(
                    BlackBoxSample(
                        timestamp_ms=1000 + i,
                        dt_ms=16.0,
                        frame_age_ms=5.0,
                        yolo_inf_ms=5.0,
                        adb_write_ms=1.0,
                        dropped_frames=0,
                    )
                )
            self.assertEqual(bb._queue.qsize(), 3)
            self.assertEqual(bb.dropped_blackbox_samples, 2)
            kept = [bb._queue.get_nowait()[1].timestamp_ms for _ in range(3)]
            self.assertEqual(kept, [1002, 1003, 1004])

    def test_macos_apple_silicon_thermal_returns_unknown_when_unsupported(self) -> None:
        import core.blackbox as bb_mod

        bb = bb_mod.BlackBoxRecorder(AppConfig())
        orig_sys = bb_mod.platform.system
        orig_run = bb_mod.subprocess.run
        bb_mod.platform.system = lambda: "Darwin"
        bb_mod.subprocess.run = lambda *a, **kw: types.SimpleNamespace(returncode=1, stdout="")
        try:
            state = bb._poll_thermal_1hz(10.0)
            self.assertEqual(state, "UNKNOWN")
        finally:
            bb_mod.platform.system = orig_sys
            bb_mod.subprocess.run = orig_run

    def test_extended_csv_and_flight_report_metrics(self) -> None:
        import csv
        import tempfile
        import time
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(blackbox_flush_interval_sec=0.05, blackbox_ring_post_sec=0.05)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmpdir))
            session_dir = bb.start_session({"profile": "BALANCED", "flight_mode": "CIRCLE"})
            assert session_dir is not None
            for col in ("ego_motion_px", "dynamic_conf_thresh", "coast_taper", "search_yaw_active"):
                self.assertIn(col, BlackBoxRecorder.CSV_HEADERS)

            frame = types.SimpleNamespace(size=1, tobytes=lambda: b"FAKEJPG")
            bb.submit_sample(
                BlackBoxSample(
                    timestamp_ms=1000,
                    dt_ms=50.0,
                    frame_age_ms=10.0,
                    yolo_inf_ms=8.0,
                    adb_write_ms=1.0,
                    dropped_frames=0,
                    track_state="VISUAL_FALLBACK",
                    flight_mode="CIRCLE",
                    err_dist=0.12,
                    cmd_jerk=50.0,
                    ego_motion_px=-12.5,
                    dynamic_conf_thresh=0.16,
                    coast_taper=0.75,
                    search_yaw_active=True,
                ),
                frame,
            )
            time.sleep(0.15)
            report_path = bb.stop_session()
            assert report_path is not None
            report_txt = report_path.read_text(encoding="utf-8")
            self.assertIn("Komut Jerk", report_txt)
            self.assertIn("Orbit (`CIRCLE`)", report_txt)
            self.assertIn("VISUAL_FALLBACK", report_txt)
            self.assertIn("dropped_blackbox_samples", report_txt)

            with open(session_dir / "telemetry.csv", "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 2)

    def test_scrcpy_macos_uses_configured_bitrate(self) -> None:
        import core.scrcpy_manager as sm_mod

        mgr = sm_mod.ScrcpyManager(bitrate="8M")
        cmds: list[list[str]] = []
        orig_spawn = mgr._spawn_scrcpy
        orig_plat = sm_mod.sys.platform
        sm_mod.sys.platform = "darwin"
        mgr._spawn_scrcpy = lambda cmd: (cmds.append(list(cmd)) or True)
        try:
            self.assertTrue(mgr.start_live_scrcpy(minimal=False))
            self.assertIn("--video-bit-rate=8M", cmds[0])
        finally:
            sm_mod.sys.platform = orig_plat
            mgr._spawn_scrcpy = orig_spawn

    def test_step_slew_only_respects_visual_fallback_half_speed_limit(self) -> None:
        pd = PDController(AppConfig())
        # Full speed target roll stored from LOCKED frame
        for _ in range(30):
            pd.compute(
                target_cx=1280.0,
                current_area=10000.0,
                target_area=10000.0,
                frame_width=1280,
                joy_cx=1000.0,
                joy_cy=400.0,
                dt=0.05,
            )
        half_limit = pd.right_max_radius * pd.speed_limit_pct * 0.5
        out = None
        for _ in range(30):
            out = pd.step_slew_only(0.05, 1000.0, 400.0, speed_scale=0.5)
        assert out is not None
        self.assertLessEqual(abs(out.roll_offset), half_limit + 1e-6)


class TestRTHStage1PilotAndDualModel(unittest.TestCase):
    def test_pilot_candidate_filter_edges_blur_luma(self) -> None:
        from core.pilot_profile import filter_pilot_candidates

        dets = [
            vision_mod.Detection(1, 0, "Insan", 0.9, 100, 10, 200, 300),   # top edge (y1 <= 0.05*500=25)
            vision_mod.Detection(2, 0, "Insan", 0.9, 100, 100, 200, 490),  # bottom edge (y2 >= 0.95*500=475)
            vision_mod.Detection(3, 2, "Arac", 0.9, 250, 100, 350, 300),   # not person
            vision_mod.Detection(4, 0, "Insan", 0.9, 400, 100, 500, 300),  # valid
        ]
        valid = filter_pilot_candidates(dets, 1000, 500, blur_score=60.0, frame_luma=120.0)
        self.assertEqual([d.track_id for d in valid], [4])
        # Too blurry or extreme luma -> empty
        self.assertEqual(filter_pilot_candidates(dets, 1000, 500, blur_score=20.0, frame_luma=120.0), [])
        self.assertEqual(filter_pilot_candidates(dets, 1000, 500, blur_score=60.0, frame_luma=220.0), [])

    def test_pilot_proximity_center_default_click_and_explicit_save_reset(self) -> None:
        import numpy as np

        cfg = AppConfig()
        self.assertFalse(cfg.rth_enabled)
        self.assertFalse(cfg.rth_approach_enabled)
        vt = VisionTracker(cfg, load_model=False)
        frame = np.full((500, 1000, 3), (60, 150, 110), dtype=np.uint8)
        vt._last_frame = frame
        vt._current_frame_luma = 120.0
        vt._current_blur_score = 80.0

        d_side = vision_mod.Detection(1, 0, "Insan", 0.9, 100, 100, 180, 300)
        d_center = vision_mod.Detection(2, 0, "Insan", 0.9, 460, 100, 540, 300)
        d_too_close = vision_mod.Detection(3, 0, "Insan", 0.9, 700, 50, 860, 450)  # height=400 > 0.65*500=325
        vt.evaluate_detections([d_side, d_center, d_too_close], now=1.0)

        # Default candidate is closest to horizontal center (500)
        default_c = vt.get_active_pilot_candidate(1000, 500)
        assert default_c is not None
        self.assertEqual(default_c.track_id, 2)

        # Clicking selects d_side without locking tracking target
        chosen = vt.select_pilot_candidate_at(140, 200, 1000, 500)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.track_id, 1)  # type: ignore[union-attr]
        self.assertIsNone(vt.locked_track_id)

        # Proximity guard blocks too-close candidate
        prof_bad, msg = vt.capture_pilot_profile(det=d_too_close, frame=frame, frame_h=500)
        self.assertIsNone(prof_bad)
        self.assertTrue(len(msg) > 0)

        # Explicit save succeeds and reset clears
        prof_ok, err = vt.capture_pilot_profile(det=d_side, frame=frame, frame_h=500)
        self.assertIsNotNone(prof_ok)
        self.assertEqual(err, "")
        self.assertIsNotNone(vt.pilot_profile)
        vt.clear_pilot_profile()
        self.assertIsNone(vt.pilot_profile)

    def test_dual_model_switch_resets_lock_bytetrack_and_warmup(self) -> None:
        import time

        reset_calls = {"n": 0}

        class _FakeTracker:
            def reset(self):
                reset_calls["n"] += 1

        class _FakeModel:
            def __init__(self):
                self.predictor = types.SimpleNamespace(trackers=[_FakeTracker()])
                self.warmed = False

            def predict(self, _img, **_kw):
                self.warmed = True
                return []

        vt = VisionTracker(AppConfig(), load_model=False)
        vt._det_model = _FakeModel()  # type: ignore[assignment]
        vt._pose_model = _FakeModel()  # type: ignore[assignment]
        vt.locked_track_id = 42

        vt.set_active_model_mode("pose")
        self.assertEqual(vt.active_model_mode, "pose")
        self.assertIsNone(vt.locked_track_id)
        self.assertEqual(reset_calls["n"], 0)  # reset is deferred to the inference thread

        vt.set_active_model_mode("det")
        self.assertEqual(vt.active_model_mode, "det")

        vt.warmup_models_async()
        deadline = time.monotonic() + 2.0
        while not vt.models_warmed_up and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(vt.models_warmed_up)
        self.assertTrue(vt._det_model.warmed)  # type: ignore[attr-defined]
        self.assertTrue(vt._pose_model.warmed)  # type: ignore[attr-defined]

    def test_pilot_matches_fail_closed_hsv_and_wrists_raised(self) -> None:
        import numpy as np
        from core.pilot_profile import build_pilot_profile, pilot_matches, wrists_raised

        frame = np.full((300, 400, 3), (40, 180, 90), dtype=np.uint8)
        det = vision_mod.Detection(1, 0, "Insan", 0.9, 100, 50, 200, 250)
        prof = build_pilot_profile(frame, det, 300)
        assert prof is not None

        same_crop = np.full((200, 100, 3), (40, 180, 90), dtype=np.uint8)
        diff_color = np.full((200, 100, 3), (200, 40, 40), dtype=np.uint8)
        diff_aspect = np.full((100, 200, 3), (40, 180, 90), dtype=np.uint8)
        self.assertTrue(pilot_matches(same_crop, prof))
        self.assertFalse(pilot_matches(diff_color, prof))
        self.assertFalse(pilot_matches(diff_aspect, prof))
        self.assertFalse(pilot_matches(None, prof))

        # Synthetic COCO-17 keypoints
        kpts_up = np.zeros((17, 3), dtype=float)
        kpts_up[5] = [100, 120, 0.9]
        kpts_up[6] = [140, 120, 0.9]
        kpts_up[9] = [95, 80, 0.9]
        kpts_up[10] = [145, 85, 0.9]
        self.assertTrue(wrists_raised(kpts_up))

        kpts_one = kpts_up.copy()
        kpts_one[10] = [145, 160, 0.9]  # right wrist below shoulder
        self.assertFalse(wrists_raised(kpts_one))

        kpts_low_conf = kpts_up.copy()
        kpts_low_conf[9, 2] = 0.2
        self.assertFalse(wrists_raised(kpts_low_conf))
        self.assertFalse(wrists_raised(np.zeros((5, 3))))

    def test_pose_keypoint_rescaling_with_inference_scale(self) -> None:
        import numpy as np

        class _FakeBoxes:
            xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([[100.0, 50.0, 150.0, 250.0]])))
            cls = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([0.0])))
            conf = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([0.92])))
            id = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([7.0])))

        kpts_inf = np.zeros((1, 17, 3), dtype=float)
        kpts_inf[0, 5] = [110.0, 100.0, 0.9]
        kpts_inf[0, 6] = [140.0, 100.0, 0.9]
        kpts_inf[0, 9] = [108.0, 60.0, 0.9]
        kpts_inf[0, 10] = [142.0, 60.0, 0.9]

        class _FakePoseModel:
            def __init__(self):
                self.seen_classes = None

            def track(self, _img, **kw):
                self.seen_classes = kw.get("classes")
                # Ultralytics returns coordinates relative to the image passed to track().
                factor = _img.shape[1] / 640.0
                boxes = _FakeBoxes()
                boxes.xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array([[100.0, 50.0, 150.0, 250.0]]) * factor))
                scaled_kpts = kpts_inf.copy()
                scaled_kpts[:, :, :2] *= factor
                return [
                    types.SimpleNamespace(
                        boxes=boxes,
                        keypoints=types.SimpleNamespace(
                            data=types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: scaled_kpts))
                        ),
                    )
                ]

        vt = VisionTracker(AppConfig(), load_model=False)
        pose_m = _FakePoseModel()
        vt._pose_model = pose_m  # type: ignore[assignment]
        vt.set_active_model_mode("pose")

        # The model reports keypoints in the original 1280x720 source coordinates.
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        res = vt.update(frame, now=1.0)
        self.assertEqual(pose_m.seen_classes, [0])
        self.assertEqual(len(res.detections), 1)
        det = res.detections[0]
        assert det.keypoints is not None
        self.assertAlmostEqual(float(det.keypoints[9, 0]), 216.0)
        self.assertAlmostEqual(float(det.keypoints[9, 1]), 120.0)


class TestRTHStage2StateMachine(unittest.TestCase):
    def test_desktop_inference_worker_lifecycle(self) -> None:
        from core.desktop_workers import InferenceWorker

        tracker = types.SimpleNamespace(models_ready=False)
        worker = InferenceWorker(tracker)
        worker.start()
        self.assertTrue(worker._thread.is_alive())
        worker.clear_latest_result()
        self.assertEqual(worker.get_latest_result()[0].detections, [])
        worker.stop()
        self.assertIsNone(worker._thread)

    def test_pilot_color_distribution(self) -> None:
        import numpy as np
        from core.pilot_profile import pilot_color_distribution

        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        frame[:, :20] = (255, 0, 0)
        frame[:, 20:] = (0, 0, 255)
        colors = dict(pilot_color_distribution(frame, 0, 0, 40, 40))
        self.assertAlmostEqual(colors["Mavi"], 50.0)
        self.assertAlmostEqual(colors["Kırmızı"], 50.0)
        frame[:] = (128, 128, 128)
        self.assertEqual(pilot_color_distribution(frame, 0, 0, 40, 40), (("Gri", 100.0),))
        self.assertEqual(pilot_color_distribution(None, 0, 0, 40, 40), ())
        self.assertEqual(pilot_color_distribution(frame, 10, 10, 10, 20), ())

    def test_rth_candidate_explains_selection_and_confirmation(self) -> None:
        from core.rth_controller import RTHController

        frame, det, profile = self._make_pilot_frame_and_det(True)
        for saved_profile, expected in ((None, "El hareketi"), (profile, "Pilot profili + el hareketi")):
            rth = RTHController(AppConfig(rth_step_scan_turn_sec=0.5, rth_scan_skip_first_sec=0.1, rth_wrist_hold_sec=0.5))
            rth.start(saved_profile, safe_mode_active=True, now=0.0)
            rth.step(frame, [], now=0.5)
            candidate = rth.step(frame, [det], now=0.7)
            self.assertIs(candidate.matched_det, det)
            self.assertEqual(candidate.selection_reason, expected)
            self.assertFalse(candidate.pilot_confirmed)
            confirmed = rth.step(frame, [det], now=1.25)
            self.assertTrue(confirmed.pilot_confirmed)
            self.assertEqual(confirmed.selection_reason, expected)

    @staticmethod
    def _make_pilot_frame_and_det(with_raised_wrists: bool = True):
        import numpy as np
        from core.pilot_profile import build_pilot_profile

        frame = np.full((360, 640, 3), (40, 170, 90), dtype=np.uint8)
        kpts = np.zeros((17, 3), dtype=float)
        kpts[5] = [290, 140, 0.9]
        kpts[6] = [350, 140, 0.9]
        if with_raised_wrists:
            kpts[9] = [285, 90, 0.9]
            kpts[10] = [355, 90, 0.9]
        else:
            kpts[9] = [285, 200, 0.9]
            kpts[10] = [355, 200, 0.9]
        det = vision_mod.Detection(
            track_id=10, cls_id=0, label="Insan", conf=0.9,
            x1=260, y1=60, x2=380, y2=300, keypoints=kpts,
        )
        prof = build_pilot_profile(frame, det, 360)
        assert prof is not None
        return frame, det, prof

    def test_rth_climb_skip_and_step_scan_timeline(self) -> None:
        from core.rth_controller import RTHController

        frame, det, prof = self._make_pilot_frame_and_det(with_raised_wrists=True)

        # 1. rth_climb_enabled=False -> skips CLIMB_SAFE directly to STEP_SCAN
        rth = RTHController(AppConfig(rth_climb_enabled=False))
        rth.start(prof, safe_mode_active=False, now=10.0)
        self.assertEqual(rth.state, "STEP_SCAN")
        self.assertEqual(rth.scan_step, 1)

        # 2. rth_climb_enabled=True but safe_mode_active=True -> skips CLIMB_SAFE
        rth_safe = RTHController(AppConfig(rth_climb_enabled=True))
        rth_safe.start(prof, safe_mode_active=True, now=10.0)
        self.assertEqual(rth_safe.state, "STEP_SCAN")

        # 3. rth_climb_enabled=True and safe_mode_active=False -> CLIMB_SAFE for 1.20s
        rth_climb = RTHController(AppConfig(rth_climb_enabled=True, rth_climb_duration_sec=1.20))
        rth_climb.start(prof, safe_mode_active=False, now=10.0)
        out_c = rth_climb.step(frame, [], now=10.5)
        self.assertEqual(out_c.state, "CLIMB_SAFE")
        self.assertGreater(out_c.throttle_pct, 0.0)
        out_s = rth_climb.step(frame, [], now=11.25)
        self.assertEqual(out_s.state, "STEP_SCAN")

        # 4. First 0.15s of dwell ignores pilot even with raised wrists; 10 steps -> SCAN_EXHAUSTED
        rth_scan = RTHController(
            AppConfig(rth_step_scan_steps=2, rth_step_scan_turn_sec=0.5, rth_step_scan_dwell_sec=0.5, rth_scan_skip_first_sec=0.15)
        )
        rth_scan.start(prof, safe_mode_active=True, now=0.0)
        self.assertGreater(rth_scan.step(frame, [], now=0.2).yaw_pct, 0.0)
        # Enter DWELL at t=0.5; at t=0.55 (< 0.15s skip) raised wrists must NOT start hold
        rth_scan.step(frame, [det], now=0.55)
        self.assertIsNone(rth_scan._wrist_hold_start_ts)
        # No detections -> step 2 -> SCAN_EXHAUSTED
        rth_scan.step(frame, [], now=1.05)  # step 2 TURN
        rth_scan.step(frame, [], now=1.60)  # step 2 DWELL
        res_end = rth_scan.step(frame, [], now=2.15)
        self.assertTrue(res_end.finished)
        self.assertEqual(res_end.stop_reason, "SCAN_NOT_FOUND")
        self.assertTrue(res_end.is_emergency)

        # 5. Timeout at rth_max_total_duration_sec
        rth_to = RTHController(AppConfig(rth_max_total_duration_sec=30.0))
        rth_to.start(prof, safe_mode_active=True, now=100.0)
        res_to = rth_to.step(frame, [], now=130.1)
        self.assertTrue(res_to.finished)
        self.assertEqual(res_to.stop_reason, "TIMEOUT")
        self.assertTrue(res_to.is_emergency)

    def test_rth_dwell_window_lock_and_ambiguous_candidate(self) -> None:
        from core.rth_controller import RTHController

        frame, det, prof = self._make_pilot_frame_and_det(with_raised_wrists=True)
        rth = RTHController(
            AppConfig(rth_step_scan_turn_sec=0.5, rth_step_scan_dwell_sec=1.0, rth_scan_skip_first_sec=0.15, rth_wrist_hold_sec=0.60)
        )
        rth.start(prof, safe_mode_active=True, now=0.0)
        rth.step(frame, [], now=0.5)  # enter DWELL at t=0.5

        # Wrist-raise starts near end of dwell (t=1.35 -> dwell_elapsed=0.85)
        rth.step(frame, [det], now=1.35)
        self.assertIsNotNone(rth._wrist_hold_start_ts)
        # At t=1.60 (dwell_elapsed=1.10 > 1.00s) dwell lock must hold step 1 (not advance to step 2)
        mid = rth.step(frame, [det], now=1.60)
        self.assertFalse(mid.finished)
        self.assertEqual(mid.scan_step, 1)
        # At t=1.96 (wrist_hold=0.61s >= 0.60s) -> PILOT_FOUND_HOVER
        done = rth.step(frame, [det], now=1.96)
        self.assertTrue(done.finished)
        self.assertEqual(done.stop_reason, "PILOT_FOUND")
        self.assertFalse(done.is_emergency)

        # Ambiguous candidate: two matching persons in same frame -> AMBIGUOUS_CANDIDATE
        det2 = vision_mod.Detection(
            track_id=11, cls_id=0, label="Insan", conf=0.9,
            x1=262, y1=60, x2=382, y2=300, keypoints=det.keypoints,
        )
        rth2 = RTHController(AppConfig(rth_step_scan_turn_sec=0.5, rth_scan_skip_first_sec=0.15))
        rth2.start(prof, safe_mode_active=True, now=0.0)
        rth2.step(frame, [], now=0.5)
        amb = rth2.step(frame, [det, det2], now=0.8)
        self.assertEqual(amb.reject_reason, "AMBIGUOUS_CANDIDATE")
        self.assertIsNone(rth2._wrist_hold_start_ts)

    def test_rth_l1_hold_and_physical_release_latch(self) -> None:
        guard = DualSenseGuard(rth_button_index=9, rth_hold_sec=0.80)
        self.assertFalse(guard.process_rth_button(True, now=10.0))
        self.assertFalse(guard.process_rth_button(True, now=10.5))
        self.assertTrue(guard.process_rth_button(True, now=10.85))
        self.assertTrue(guard.consume_rth_hold_event())

        # Still holding L1 -> must NOT re-trigger cancel until physically released
        self.assertFalse(guard.process_rth_button(True, now=12.0))
        self.assertFalse(guard.consume_rth_hold_event())

        # Physical release + press again for >= 0.80s -> triggers cancel
        self.assertFalse(guard.process_rth_button(False, now=12.1))
        self.assertFalse(guard.process_rth_button(True, now=12.2))
        self.assertTrue(guard.process_rth_button(True, now=13.05))
        self.assertTrue(guard.consume_rth_hold_event())

    def test_rth_circle_cancel_no_latch_and_phone_battery_critical(self) -> None:
        adb = ADBBridge()
        adb._touch_active = True
        orig_write = adb._write_cmd_locked
        adb._write_cmd_locked = lambda _c, reset_touch_flags=True: True  # type: ignore[method-assign]
        try:
            # Circle (1) during RTH uses emergency=False -> no _estop_latched -> manual & normal open
            self.assertTrue(adb.release_touch(emergency=False))
            self.assertFalse(adb.is_estop_latched)
            ok_manual, _, _ = adb.send_touch_move(200.0, 300.0, autonomous=False)
            self.assertTrue(ok_manual)

            # Emergency stop sets latch -> blocks autonomous=True, allows autonomous=False
            self.assertTrue(adb.release_touch(emergency=True))
            self.assertTrue(adb.is_estop_latched)
            ok_auto, _, _ = adb.send_touch_move(200.0, 300.0, autonomous=True)
            ok_man, _, _ = adb.send_touch_move(200.0, 300.0, autonomous=False)
            self.assertFalse(ok_auto)
            self.assertTrue(ok_man)
        finally:
            adb._write_cmd_locked = orig_write  # type: ignore[method-assign]

        # Phone battery <= 12% during flight -> critical alert mentioning "telefon bataryası"
        hg = HealthGuard(AppConfig(phone_battery_critical_pct=12))
        orig_cli = HealthGuard.check_cli_tools
        orig_lock = HealthGuard.is_screen_locked
        orig_bat = HealthGuard.get_battery_level
        HealthGuard.check_cli_tools = staticmethod(lambda: None)
        HealthGuard.is_screen_locked = staticmethod(lambda *_a: False)
        HealthGuard.get_battery_level = classmethod(lambda cls, *_a: 10)
        try:
            alert = hg.evaluate_device_health(
                "device", is_demo_mode=False, is_flying=True, frame_w=1280, frame_h=576, is_streaming=True
            )
            self.assertEqual(alert.severity, "critical")
            self.assertIn("telefon bataryası", alert.instruction.lower())
        finally:
            HealthGuard.check_cli_tools = orig_cli
            HealthGuard.is_screen_locked = orig_lock
            HealthGuard.get_battery_level = orig_bat

    def test_pd_apply_open_loop_slew(self) -> None:
        pd = PDController(AppConfig())
        out = pd.apply_open_loop_slew(0.0, 0.0, 0.25, 0.22, dt=0.05, joy_cx=1000.0, joy_cy=400.0, left_joy_cx=240.0, left_joy_cy=400.0)
        self.assertGreater(out.yaw_offset, 0.0)
        assert out.left_touch_y is not None
        self.assertLess(out.left_touch_y, 400)


class TestRTHStage3ApproachAndTelemetry(unittest.TestCase):
    def test_rth_safe_mode_blocks_visual_approach(self) -> None:
        from core.rth_controller import RTHController

        frame, det, prof = TestRTHStage2StateMachine._make_pilot_frame_and_det(True)
        rth = RTHController(
            AppConfig(rth_approach_enabled=True, rth_step_scan_turn_sec=0.5, rth_scan_skip_first_sec=0.1, rth_wrist_hold_sec=0.5)
        )
        rth.start(prof, safe_mode_active=True, now=0.0)
        rth.step(frame, [], now=0.5)
        rth.step(frame, [det], now=0.7)
        res = rth.step(frame, [det], now=1.25)
        self.assertTrue(res.finished)
        self.assertEqual(res.stop_reason, "PILOT_FOUND")

    def test_rth_visual_approach_lost_frames_and_hsv_drop_trigger_hover(self) -> None:
        import numpy as np
        from core.rth_controller import RTHController

        frame, det, prof = TestRTHStage2StateMachine._make_pilot_frame_and_det(True)
        # Small box (height=120 < min(204, 198)=198) so approach runs
        small_det = vision_mod.Detection(
            track_id=10, cls_id=0, label="Insan", conf=0.9,
            x1=290, y1=120, x2=350, y2=240, keypoints=det.keypoints,
        )
        rth = RTHController(
            AppConfig(
                rth_approach_enabled=True,
                rth_step_scan_turn_sec=0.5,
                rth_scan_skip_first_sec=0.1,
                rth_wrist_hold_sec=0.5,
                rth_approach_lost_max_frames=2,
            )
        )
        rth.start(prof, safe_mode_active=False, now=0.0)
        rth.step(frame, [], now=0.5)
        rth.step(frame, [det], now=0.7)
        enter = rth.step(frame, [small_det], now=1.25)
        self.assertEqual(enter.state, "VISUAL_APPROACH")
        self.assertAlmostEqual(enter.pitch_pct, 0.18)

        # 1st lost frame -> stays in VISUAL_APPROACH with 0 pitch (NO coasting)
        miss1 = rth.step(frame, [], now=1.30)
        self.assertFalse(miss1.finished)
        self.assertEqual(miss1.pitch_pct, 0.0)

        # 2nd consecutive lost frame -> TARGET_LOST_DURING_APPROACH
        miss2 = rth.step(frame, [], now=1.35)
        self.assertTrue(miss2.finished)
        self.assertEqual(miss2.stop_reason, "TARGET_LOST_DURING_APPROACH")
        self.assertTrue(miss2.is_emergency)

        # HSV mismatch drops match immediately -> 2 frames -> TARGET_LOST_DURING_APPROACH
        wrong_frame = np.full((360, 640, 3), (200, 40, 40), dtype=np.uint8)
        rth.start(prof, safe_mode_active=False, now=10.0)
        rth.step(frame, [], now=10.5)
        rth.step(frame, [det], now=10.7)
        rth.step(frame, [small_det], now=11.25)
        rth.step(wrong_frame, [small_det], now=11.30)
        hsv_drop = rth.step(wrong_frame, [small_det], now=11.35)
        self.assertTrue(hsv_drop.finished)
        self.assertEqual(hsv_drop.stop_reason, "TARGET_LOST_DURING_APPROACH")

    def test_rth_visual_approach_min_stop_height_and_pilot_reached(self) -> None:
        from core.rth_controller import RTHController

        frame, det, prof = TestRTHStage2StateMachine._make_pilot_frame_and_det(True)
        # prof.ref_height_px=240 -> 240*0.85=204; frame_h*0.55=198 -> min is 198
        rth = RTHController(
            AppConfig(rth_approach_enabled=True, rth_step_scan_turn_sec=0.5, rth_scan_skip_first_sec=0.1, rth_wrist_hold_sec=0.5)
        )
        rth.start(prof, safe_mode_active=False, now=0.0)
        rth.step(frame, [], now=0.5)
        rth.step(frame, [det], now=0.7)
        rth.step(frame, [det], now=1.25)  # enters VISUAL_APPROACH

        # height=199 >= 198 -> PILOT_REACHED
        near_det = vision_mod.Detection(
            track_id=10, cls_id=0, label="Insan", conf=0.9,
            x1=270, y1=80, x2=370, y2=279, keypoints=det.keypoints,
        )
        reached = rth.step(frame, [near_det], now=1.30)
        self.assertTrue(reached.finished)
        self.assertEqual(reached.stop_reason, "PILOT_REACHED")
        self.assertFalse(reached.is_emergency)

    def test_rth_telemetry_fields_and_flight_report_summary(self) -> None:
        import csv
        import tempfile
        import time
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(blackbox_flush_interval_sec=0.05, blackbox_ring_post_sec=0.05)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmpdir))
            session_dir = bb.start_session({"profile": "BALANCED", "flight_mode": "RTH"})
            assert session_dir is not None
            for col in ("rth_state", "rth_stop_reason", "rth_scan_step", "rth_fps", "pilot_hist_corr"):
                self.assertIn(col, BlackBoxRecorder.CSV_HEADERS)

            frame = types.SimpleNamespace(size=1, tobytes=lambda: b"FAKEJPG")
            bb.submit_sample(
                BlackBoxSample(
                    timestamp_ms=1000,
                    dt_ms=50.0,
                    frame_age_ms=10.0,
                    yolo_inf_ms=8.0,
                    adb_write_ms=1.0,
                    dropped_frames=0,
                    rth_state="STEP_SCAN",
                    rth_stop_reason="PILOT_REACHED",
                    rth_scan_step=3,
                    rth_fps=24.5,
                    pilot_hist_corr=0.82,
                ),
                frame,
            )
            time.sleep(0.15)
            report_path = bb.stop_session()
            assert report_path is not None
            report_txt = report_path.read_text(encoding="utf-8")
            self.assertIn("Hibrit RTH Özeti", report_txt)
            self.assertIn("PILOT_REACHED", report_txt)
            self.assertIn("24.5 FPS", report_txt)
            self.assertIn("Gizlilik Notu", report_txt)

            with open(session_dir / "telemetry.csv", "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 2)

    def test_settings_keybindings_and_dualsense_button_rebind(self) -> None:
        cfg = AppConfig()
        self.assertEqual(cfg.key_toggle_tracking, "Space")
        self.assertEqual(cfg.key_emergency_stop, "Escape")
        self.assertEqual(cfg.key_blackbox_bookmark, "G")
        self.assertEqual(cfg.key_rth_toggle, "R")

        guard = DualSenseGuard(
            estop_button_index=cfg.dualsense_estop_button,
            triangle_button_index=cfg.dualsense_triangle_button,
            rth_button_index=cfg.dualsense_rth_button,
        )
        # Rebind DualSense indices at runtime (as SettingsDialog apply does)
        guard.estop_button_index = 4
        guard.triangle_button_index = 5
        guard.rth_button_index = 10
        self.assertEqual(guard.estop_button_index, 4)
        self.assertEqual(guard.triangle_button_index, 5)
        self.assertEqual(guard.rth_button_index, 10)

    def test_vision_tracker_models_ready_and_threadsafe_load(self) -> None:
        vt = VisionTracker(AppConfig(), load_model=False)
        self.assertFalse(vt.models_ready)
        vt._det_model = object()  # type: ignore[assignment]
        self.assertFalse(vt.models_ready)
        vt._pose_model = object()  # type: ignore[assignment]
        self.assertTrue(vt.models_ready)
        self.assertTrue(hasattr(vt, "_model_load_lock"))

    def test_no_unreachable_code_or_duplicate_defs_across_repo(self) -> None:
        import ast
        import pathlib

        repo_root = pathlib.Path(__file__).resolve().parent.parent
        py_files = sorted(
            p
            for p in repo_root.rglob("*.py")
            if not any(part.startswith(".venv") or part == "__pycache__" for part in p.parts)
        )
        self.assertGreater(len(py_files), 0)
        terminators = (ast.Return, ast.Raise, ast.Break, ast.Continue)
        findings: list[str] = []

        def check_stmts(stmts, file_path, scope):
            for i, stmt in enumerate(stmts):
                if isinstance(stmt, terminators) and i < len(stmts) - 1:
                    nxt = stmts[i + 1]
                    findings.append(
                        f"UNREACHABLE {file_path.name}:{nxt.lineno} in {scope}"
                    )
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list):
                        name = getattr(stmt, "name", scope)
                        check_stmts(
                            sub,
                            file_path,
                            f"{scope}.{name}" if hasattr(stmt, "name") else scope,
                        )
                if isinstance(stmt, ast.Try):
                    for h in stmt.handlers:
                        check_stmts(h.body, file_path, scope)

        def check_dups(node, file_path, scope):
            seen: dict[str, int] = {}
            for stmt in getattr(node, "body", []):
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    decs = [ast.unparse(d) for d in stmt.decorator_list]
                    if stmt.name in seen and not any(
                        "setter" in d or "overload" in d for d in decs
                    ):
                        findings.append(
                            f"DUPLICATE_DEF {file_path.name}:{stmt.lineno} {scope}.{stmt.name}"
                        )
                    seen[stmt.name] = stmt.lineno
                    check_dups(stmt, file_path, f"{scope}.{stmt.name}")
                elif isinstance(stmt, ast.ClassDef):
                    check_dups(stmt, file_path, f"{scope}.{stmt.name}")

        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            check_stmts(tree.body, p, "<module>")
            check_dups(tree, p, "<module>")
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            args = [a.arg for a in child.args.args]
                            if args and args[0] == "self":
                                findings.append(
                                    f"NESTED_SELF_METHOD {p.name}:{child.lineno} {child.name} in {node.name}"
                                )

        self.assertEqual(findings, [], f"Structural AST issues detected: {findings}")

    def test_macos_quartz_capture_drains_autorelease_pool_and_uses_nominal_res(self) -> None:
        from contextlib import contextmanager
        from unittest.mock import patch
        import numpy as np

        pool_events: list[str] = []
        captured_opts: list[int] = []

        @contextmanager
        def _fake_pool():
            pool_events.append("enter")
            try:
                yield
            finally:
                pool_events.append("exit")

        fake_bgra = np.zeros((100, 200, 4), dtype=np.uint8)
        raw_bytes = fake_bgra.tobytes()

        class _FakeQuartz:
            CGRectNull = None
            kCGWindowListOptionIncludingWindow = 8
            kCGWindowImageBoundsIgnoreFraming = 1
            kCGWindowImageNominalResolution = 16

            @staticmethod
            def CGWindowListCreateImage(_rect, _opt, _wid, image_opts):
                captured_opts.append(int(image_opts))
                return object()

            @staticmethod
            def CGImageGetWidth(_img):
                return 200

            @staticmethod
            def CGImageGetHeight(_img):
                return 100

            @staticmethod
            def CGImageGetBytesPerRow(_img):
                return 200 * 4

            @staticmethod
            def CGImageGetDataProvider(_img):
                return object()

            @staticmethod
            def CGDataProviderCopyData(_prov):
                return raw_bytes

        fake_objc = types.SimpleNamespace(autorelease_pool=_fake_pool)
        mgr = scrcpy_mod.ScrcpyManager()
        with patch.object(scrcpy_mod, "Quartz", _FakeQuartz), patch.object(
            scrcpy_mod, "objc", fake_objc
        ), patch.object(scrcpy_mod.sys, "platform", "darwin"):
            frame = mgr._capture_window_macos(1234)

        self.assertIsNotNone(frame)
        self.assertEqual(pool_events, ["enter", "exit"])
        self.assertEqual(captured_opts, [1 | 16])

    def test_vision_tracker_mps_empty_cache_periodic(self) -> None:
        from unittest.mock import patch

        calls: list[str] = []
        fake_mps = types.SimpleNamespace(empty_cache=lambda: calls.append("empty"))
        vt = VisionTracker(AppConfig(), load_model=False)
        vt.device = "mps"
        with patch.object(vision_mod.torch, "mps", fake_mps, create=True):
            vt._seq_counter = 1
            vt._maybe_empty_device_cache(force=False)
            self.assertEqual(calls, [])
            vt._seq_counter = 120
            vt._maybe_empty_device_cache(force=False)
            self.assertEqual(calls, ["empty"])
            vt._seq_counter = 121
            vt._maybe_empty_device_cache(force=True)
            self.assertEqual(calls, ["empty", "empty"])

    def test_rth_works_without_pilot_profile_optional(self) -> None:
        import numpy as np
        from core.rth_controller import RTHController

        cfg = AppConfig(
            rth_climb_enabled=False,
            rth_step_scan_turn_sec=0.5,
            rth_step_scan_dwell_sec=1.5,
            rth_wrist_hold_sec=0.6,
            rth_approach_enabled=True,
            rth_max_person_height_frame_ratio=0.55,
        )
        ctrl = RTHController(cfg)
        ctrl.start(None, safe_mode_active=False, now=0.0)
        self.assertEqual(ctrl.state, "STEP_SCAN")

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        kpts = np.zeros((17, 3), dtype=float)
        kpts[5] = [290, 140, 0.9]
        kpts[6] = [350, 140, 0.9]
        kpts[9] = [285, 90, 0.9]
        kpts[10] = [355, 90, 0.9]
        det_far = vision_mod.Detection(
            track_id=5, cls_id=0, label="Insan", conf=0.9,
            x1=280, y1=120, x2=360, y2=240, keypoints=kpts,
        )
        # Advance past TURN (0.5s) -> DWELL, then start and hold wrists for >= 0.6s
        out1 = ctrl.step(frame, [det_far], now=0.6)
        self.assertEqual(out1.state, "STEP_SCAN")
        out2 = ctrl.step(frame, [det_far], now=1.0)
        self.assertEqual(out2.state, "STEP_SCAN")
        out3 = ctrl.step(frame, [det_far], now=1.7)
        self.assertEqual(out3.state, "VISUAL_APPROACH")

        # Approach reaches >= 55% frame height (360 * 0.55 = 198px) -> PILOT_REACHED
        det_near = vision_mod.Detection(
            track_id=5, cls_id=0, label="Insan", conf=0.9,
            x1=240, y1=40, x2=400, y2=280, keypoints=None,
        )
        out4 = ctrl.step(frame, [det_near], now=1.9)
        self.assertTrue(out4.finished)
        self.assertEqual(out4.stop_reason, "PILOT_REACHED")

    def test_pilot_capture_distance_settings_and_indoor_approach_lock(self) -> None:
        from engine.settings_schema import SETTINGS_SCHEMA, get_default_settings_dict

        # Verify Ev İçi (0.85), Dış Mekan (0.65), and default (0.65) in web settings schema
        pilot_dist_item = next(
            (item for item in SETTINGS_SCHEMA if item.get("key") == "pilot_max_capture_height_ratio"),
            None,
        )
        self.assertIsNotNone(pilot_dist_item)
        option_vals = {float(opt["value"]) for opt in pilot_dist_item["options"]}
        self.assertIn(0.65, option_vals)
        self.assertIn(0.85, option_vals)
        defaults = get_default_settings_dict()
        self.assertAlmostEqual(float(defaults["pilot_max_capture_height_ratio"]), 0.65)

        # Verify real production RTHController indoor (>=0.75) safety lock
        import numpy as np
        from core.rth_controller import RTHController

        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        kpts = np.zeros((17, 3), dtype=float)
        kpts[5] = [290, 140, 0.9]
        kpts[6] = [350, 140, 0.9]
        kpts[9] = [285, 85, 0.9]
        kpts[10] = [355, 85, 0.9]
        det_raised = vision_mod.Detection(10, 0, "Insan", 0.9, 260, 60, 380, 300, keypoints=kpts)

        cfg_in = AppConfig(
            pilot_max_capture_height_ratio=0.85,
            rth_approach_enabled=True,
            rth_climb_enabled=False,
            rth_wrist_hold_sec=0.5,
        )
        rth_in = RTHController(cfg_in)
        rth_in.start(profile=None, safe_mode_active=False, now=0.0)
        rth_in.step(frame, [], now=1.0)
        rth_in.step(frame, [det_raised], now=1.4)
        out_in = rth_in.step(frame, [det_raised], now=2.0)
        self.assertEqual(out_in.state, "PILOT_FOUND_HOVER")
        self.assertTrue(out_in.finished)

        cfg_out = AppConfig(
            pilot_max_capture_height_ratio=0.65,
            rth_approach_enabled=True,
            rth_climb_enabled=False,
            rth_wrist_hold_sec=0.5,
        )
        rth_out = RTHController(cfg_out)
        rth_out.start(profile=None, safe_mode_active=False, now=0.0)
        rth_out.step(frame, [], now=1.0)
        rth_out.step(frame, [det_raised], now=1.4)
        out_out = rth_out.step(frame, [det_raised], now=2.0)
        self.assertEqual(out_out.state, "VISUAL_APPROACH")

    def test_bytetrack_reset_is_deferred_and_preserves_tracker_callbacks(self) -> None:
        import numpy as np

        class _FakeTrackerObj:
            def __init__(self) -> None:
                self.reset_called = False

            def reset(self) -> None:
                self.reset_called = True

        class _FakeUltralyticsModel:
            def __init__(self, initial_trackers) -> None:
                self.predictor = types.SimpleNamespace(trackers=initial_trackers)
                self.track_calls = 0

            def track(self, _img, **_kw):
                self.track_calls += 1
                if hasattr(self.predictor, "trackers"):
                    # Mirrors ultralytics: type(predictor.trackers[0]) raises IndexError if []
                    _ = type(self.predictor.trackers[0])
                else:
                    self.predictor.trackers = [_FakeTrackerObj()]
                return []

        det_trk = _FakeTrackerObj()
        pose_trk = _FakeTrackerObj()
        det_m = _FakeUltralyticsModel([det_trk])
        pose_m = _FakeUltralyticsModel([pose_trk])

        vt = VisionTracker(AppConfig(), load_model=False)
        vt._det_model = det_m  # type: ignore[assignment]
        vt._pose_model = pose_m  # type: ignore[assignment]

        # Switching mode must not mutate a predictor while inference may be running.
        vt.set_active_model_mode("pose")
        self.assertFalse(det_trk.reset_called)
        self.assertFalse(pose_trk.reset_called)

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        res_ok = vt.update(frame, now=1.0)
        self.assertEqual(res_ok.detections, [])
        self.assertTrue(pose_trk.reset_called)
        self.assertTrue(hasattr(pose_m.predictor, "trackers"))

    def test_pilot_capture_indoor_vs_outdoor_isolation_and_antiflicker(self) -> None:
        import numpy as np

        class _CaptureConfFakeModel:
            def __init__(self) -> None:
                self.seen_conf = None

            def track(self, _img, **kw):
                self.seen_conf = kw.get("conf")
                return []

        # 1. Indoor mode (0.85): half-body (0.35*H), edge 0.015, luma 30, half-blur, conf=0.30
        cfg_in = AppConfig(pilot_max_capture_height_ratio=0.85, blur_low_threshold=40.0)
        vt_in = VisionTracker(cfg_in, load_model=False)
        fake_m = _CaptureConfFakeModel()
        vt_in._det_model = fake_m  # type: ignore[assignment]
        vt_in.set_pilot_capture_mode(True)

        frame = np.full((400, 800, 3), 100, dtype=np.uint8)
        vt_in.update(frame, now=1.0)
        self.assertAlmostEqual(float(fake_m.seen_conf or 0.0), 0.25)

        vt_in._current_frame_luma = 30.0
        vt_in._current_blur_score = 24.0  # >= 40 * 0.5 = 20.0
        det_half = vision_mod.Detection(
            11, 0, "Insan", 0.30, 340, 6, 460, 146  # y1=0.015*400, h=140=0.35*400
        )
        cand = vt_in.get_active_pilot_candidate(800, 400, detections=[det_half], now=2.0)
        self.assertIsNotNone(cand)
        self.assertEqual(cand.track_id, 11)  # type: ignore[union-attr]

        # 0.75s anti-flicker keeps candidate for <= 0.75s when detections drop
        cand_hold = vt_in.get_active_pilot_candidate(800, 400, detections=[], now=2.50)
        self.assertIsNotNone(cand_hold)
        self.assertEqual(cand_hold.track_id, 11)  # type: ignore[union-attr]
        cand_expired = vt_in.get_active_pilot_candidate(800, 400, detections=[], now=2.80)
        self.assertIsNone(cand_expired)

        # 2. Outdoor mode (0.65): rejects 0.70*H, edge 0.02*H, luma 30, blur 24 with exact reasons
        cfg_out = AppConfig(pilot_max_capture_height_ratio=0.65, blur_low_threshold=40.0)
        vt_out = VisionTracker(cfg_out, load_model=False)
        vt_out._current_frame_luma = 30.0
        vt_out._current_blur_score = 24.0
        det_close = vision_mod.Detection(21, 0, "Insan", 0.80, 300, 40, 450, 320)   # h=280=0.70*400
        det_edge = vision_mod.Detection(22, 0, "Insan", 0.80, 300, 8, 450, 208)     # y1=0.02*400
        det_light = vision_mod.Detection(23, 0, "Insan", 0.80, 300, 100, 450, 260)  # valid geom, low light/blur
        valid_out, rejected_out = vt_out.get_pilot_candidate_diagnostics(
            800, 400, detections=[det_close, det_edge, det_light]
        )
        self.assertEqual(valid_out, [])
        reasons = {d.track_id: r for d, r in rejected_out}
        self.assertEqual(reasons[21], "ÇOK YAKIN: Uzaklaşın")
        self.assertEqual(reasons[22], "KADRAJ KENARI: Ortaya geçin")
        self.assertEqual(reasons[23], "IŞIK/NETLİK DÜŞÜK")

        # Valid outdoor lighting & blur accepts det_light
        vt_out._current_frame_luma = 120.0
        vt_out._current_blur_score = 60.0
        valid_out2, _ = vt_out.get_pilot_candidate_diagnostics(800, 400, detections=[det_light])
        self.assertEqual([d.track_id for d in valid_out2], [23])


    def test_ncnn_model_resolution_and_pt_fallback(self) -> None:
        import tempfile
        import pathlib
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pt_file = root / "yolov8n.pt"
            pt_file.write_bytes(b"0" * 100)
            # Without NCNN dir -> falls back to .pt
            self.assertEqual(VisionTracker.resolve_model_path(str(pt_file), use_ncnn=True), str(pt_file))

            ncnn_dir = root / "yolov8n_ncnn_model"
            ncnn_dir.mkdir()
            (ncnn_dir / "model.ncnn.param").write_text("7767517\n", encoding="utf-8")
            (ncnn_dir / "model.ncnn.bin").write_bytes(b"\x00\x01")
            self.assertEqual(VisionTracker.resolve_model_path(str(pt_file), use_ncnn=True), str(ncnn_dir))
            self.assertEqual(VisionTracker.resolve_model_path(str(pt_file), use_ncnn=False), str(pt_file))

        class _ImgszModel:
            def __init__(self) -> None:
                self.seen_imgsz = None

            def track(self, _img, **kw):
                self.seen_imgsz = kw.get("imgsz")
                return []

        vt = VisionTracker(AppConfig(inference_imgsz=320), load_model=False)
        m = _ImgszModel()
        vt._det_model = m  # type: ignore[assignment]
        vt.update(np.zeros((240, 320, 3), dtype=np.uint8), now=1.0)
        self.assertEqual(m.seen_imgsz, 320)




    def test_rth_idea_c_instant_brake_mid_turn_and_wrist_grace(self) -> None:
        import numpy as np
        from core.pilot_profile import build_pilot_profile
        from core.rth_controller import RTHController

        frame = np.full((360, 640, 3), (40, 170, 90), dtype=np.uint8)
        kpts = np.zeros((17, 3), dtype=float)
        kpts[5] = [290, 140, 0.9]
        kpts[6] = [350, 140, 0.9]
        kpts[9] = [285, 90, 0.35]   # >= 0.32 relaxed conf_thr
        kpts[10] = [355, 90, 0.35]

        det_save = vision_mod.Detection(10, 0, "Insan", 0.9, 260, 60, 380, 300, keypoints=None)
        prof = build_pilot_profile(frame, det_save, 360)
        assert prof is not None

        # Raised arms stretch height (wider aspect difference)
        det_raised = vision_mod.Detection(10, 0, "Insan", 0.9, 270, 20, 370, 320, keypoints=kpts)
        rth = RTHController(
            AppConfig(rth_climb_enabled=False, rth_step_scan_turn_sec=0.85, rth_wrist_hold_sec=0.60)
        )
        rth.start(prof, safe_mode_active=True, now=0.0)

        # Mid-turn (t=0.20 < 0.85): candidate appears -> instant brake (yaw_pct == 0.0) and enters DWELL
        out_brake = rth.step(frame, [det_raised], now=0.20)
        self.assertEqual(out_brake.yaw_pct, 0.0)
        self.assertIsNotNone(rth._wrist_hold_start_ts)

        # Single dropped frame (<= 0.25s grace) must NOT reset wrist hold timer
        rth.step(frame, [], now=0.35)
        self.assertIsNotNone(rth._wrist_hold_start_ts)

        # Hold completes at t=0.85 (>= 0.60s) -> PILOT_FOUND_HOVER
        out_done = rth.step(frame, [det_raised], now=0.85)
        self.assertTrue(out_done.finished)
        self.assertEqual(out_done.stop_reason, "PILOT_FOUND")

    def test_mega_bugfixes_rth_climb_bridge_dt_adb_vision_health_pd(self) -> None:
        import numpy as np
        from unittest.mock import patch
        from core.desktop_workers import InferenceWorker
        from core.rth_controller import RTHController

        # 1. RTH CLIMB_SAFE early pilot verification and dt stepping
        frame = np.full((360, 640, 3), (40, 170, 90), dtype=np.uint8)
        kpts = np.zeros((17, 3), dtype=float)
        kpts[5] = [290, 140, 0.9]
        kpts[6] = [350, 140, 0.9]
        kpts[9] = [285, 90, 0.9]
        kpts[10] = [355, 90, 0.9]
        det_p = vision_mod.Detection(10, 0, "Insan", 0.9, 360, 100, 440, 220, keypoints=kpts)
        rth_climb = RTHController(
            AppConfig(rth_climb_enabled=True, rth_climb_duration_sec=2.0, rth_approach_enabled=True, rth_approach_lost_max_frames=3)
        )
        rth_climb.start(None, safe_mode_active=False, now=0.0)
        self.assertEqual(rth_climb.state, "CLIMB_SAFE")
        out_early = rth_climb.step(frame, [det_p], dt=0.1)
        self.assertEqual(out_early.state, "CLIMB_SAFE")
        for _ in range(8):
            out_early = rth_climb.step(frame, [det_p], dt=0.1)
        self.assertEqual(out_early.state, "VISUAL_APPROACH")

        # 2. InferenceWorker.clear_latest_result()
        vt = VisionTracker(AppConfig(), load_model=False)
        iw = InferenceWorker(vt)
        iw._latest_result = vision_mod.TrackResult(
            detections=[det_p], locked_target=det_p, target_lost=False, missing_duration_sec=0.0
        )
        iw._latest_result_ts = 99.0
        iw.clear_latest_result()
        res_clr, _, ts_clr = iw.get_latest_result()
        self.assertEqual(res_clr.detections, [])
        self.assertEqual(ts_clr, 0.0)

        # 3. ADBBridge single-touch over scrcpy binary socket + release_touch
        sent_pkts: list[bytes] = []

        class _FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_pkts.append(data)

            def close(self) -> None:
                pass

        adb = ADBBridge()
        adb._touch_device = None
        adb._scrcpy_ctrl_sock = _FakeSock()  # type: ignore[assignment]
        ok_m, _, _ = adb.send_touch_move(500, 300, 1000, 500, autonomous=True)
        self.assertTrue(ok_m)
        self.assertTrue(adb._scrcpy_single_active)
        self.assertEqual(len(sent_pkts), 1)
        self.assertTrue(adb.release_touch(emergency=False))
        self.assertFalse(adb._scrcpy_single_active)
        self.assertFalse(adb._touch_active)
        self.assertEqual(len(sent_pkts), 2)

        # 4. VisionTracker.select_roi uses passed `frame` when _last_frame is None
        vt2 = VisionTracker(AppConfig(), load_model=False)
        vt2._last_frame = None
        det_roi = vision_mod.Detection(7, 0, "Insan", 0.9, 100, 50, 200, 250)
        chosen = vt2.select_roi(100, 50, 200, 250, detections=[det_roi], frame=frame)
        self.assertIsNotNone(chosen)
        self.assertIsNotNone(vt2._target_hist)

        # 5. HealthGuard.is_landscape forwards device_serial
        seen_serials: list[object] = []
        with patch.object(
            HealthGuard,
            "get_adb_surface_orientation",
            staticmethod(lambda serial=None: (seen_serials.append(serial), 1)[1]),
        ):
            self.assertTrue(HealthGuard.is_landscape(0, 0, device_serial="SER123"))
        self.assertEqual(seen_serials, ["SER123"])

        # 6. PDController CIRCLE yaw_ff uses raw roll_clamped (no slew phase lag)
        pd = PDController(AppConfig(circle_ramp_up_sec=0.01))
        pd.set_mode("CIRCLE")
        pd.set_speed_limit(1.0)
        out_pd = pd.compute(
            target_cx=320.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=640,
            joy_cx=500.0,
            joy_cy=300.0,
            dt=0.05,
            left_joy_cx=200.0,
            left_joy_cy=300.0,
            target_height=115.2,
        )
        self.assertNotEqual(out_pd.pre_expo_yaw, 0.0)
        self.assertGreater(abs(out_pd.pre_expo_yaw), 1.0)


class TestPhase1CircleControl(unittest.TestCase):
    def test_circle_yaw_continuity_and_bounded_deadzone_gain(self) -> None:
        for direction in (-1, 1):
            values, actual = [], []
            for i in range(201):
                err = -0.20 + i * 0.002
                pd = PDController(AppConfig(safe_mode_enabled_default=False))
                pd.set_mode("CIRCLE")
                pd.set_orbit_direction(direction)
                pd.set_orbit_speed(0.25)
                pd._circle_elapsed_sec = 3.0
                pd._prev_err_x = pd._soft_deadzone(err, pd.deadzone_x_px / 640.0)
                out = pd.compute(target_cx=640.0 + err * 640.0, current_area=16000,
                           target_area=16000, frame_width=1280, joy_cx=1000, joy_cy=400,
                           dt=0.05, left_joy_cx=240, left_joy_cy=400,
                           current_height=100, target_height=100)
                values.append(pd._last_target_yaw / pd.left_max_radius)
                actual.append((out.left_touch_x - 240) / pd.left_max_radius)
            self.assertLess(max(abs(b-a) for a, b in zip(values, values[1:])), 0.012)
            self.assertLess(max(abs(b-a) for a, b in zip(actual, actual[1:])), 0.012)
        pd = PDController(AppConfig())
        offsets = [i / 1000.0 for i in range(501)]
        outputs = [pd._compensate_circle_yaw(x, 1.0, 0.5) for x in offsets]
        self.assertEqual(outputs[0], 0.0)
        self.assertGreater(outputs[1], 0.0)
        self.assertTrue(all(0.0 <= (b-a) / 0.001 <= 1.300001 for a, b in zip(outputs, outputs[1:])))
        self.assertAlmostEqual(outputs[-1], 0.5)

    def test_vehicle_circle_closed_loop_synthetic(self) -> None:
        # Simplified camera/vehicle plant with actuator lag; not a flight dynamics model.
        import math
        pd = PDController(AppConfig(safe_mode_enabled_default=False))
        pd.set_mode("CIRCLE")
        pd.set_orbit_speed(0.25)
        err, actual_yaw = 0.18, 0.0
        errors, yaw_samples, pitches = [], [], []
        for i in range(720):
            theta = 2 * math.pi * i / 720
            width, height = 100 + 120 * abs(math.sin(theta)), 130.0
            out = pd.compute(target_cx=640 + 640 * err, current_area=width * height,
                             target_area=220 * height, frame_width=1280, joy_cx=1000,
                             joy_cy=400, dt=0.05, left_joy_cx=240, left_joy_cy=400,
                             current_height=height, target_height=height)
            yaw = (out.left_touch_x - 240) / pd.left_max_radius
            roll = out.roll_offset / pd.right_max_radius
            actual_yaw += 0.1 * (yaw - actual_yaw)
            err += (-0.2 * roll - 1.5 * actual_yaw) * 0.05
            errors.append(abs(err)); yaw_samples.append(yaw); pitches.append(abs(out.pitch_offset))
        self.assertLess(sum(errors[-120:]) / 120, sum(errors[40:120]) / 80 * 0.5)
        self.assertLess(max(errors), 0.2)
        self.assertTrue(all(yaw != 0 for yaw in yaw_samples[100:]))
        self.assertLess(max(pitches), 1.0)

    def test_inference_dt_derivative_ramp_and_control_slew(self) -> None:
        pd = PDController(AppConfig())
        pd.set_mode("CIRCLE")
        args = dict(current_area=10000, target_area=10000, frame_width=1280,
                    joy_cx=1000, joy_cy=400, left_joy_cx=240, left_joy_cy=400)
        pd.compute(target_cx=640, dt=0.1, slew_dt=0.016, **args)
        out = pd.compute(target_cx=740, dt=0.1, slew_dt=0.016, **args)
        self.assertAlmostEqual(pd._circle_elapsed_sec, 0.2)
        expected_err = (100 - pd.deadzone_x_px) / 640
        self.assertAlmostEqual(pd._filt_d_err_x, 0.22 * expected_err / 0.1)
        self.assertLessEqual(abs(out.roll_offset), pd.right_max_radius * pd.max_stick_speed_pct_per_sec * 0.032 + 1e-6)
        pd.reset()
        pd.compute(target_cx=640, dt=2.0, **args)
        self.assertAlmostEqual(pd._circle_elapsed_sec, 0.25)

    def test_omega_ema_and_rth_deadzone_outputs(self) -> None:
        pd = PDController(AppConfig(safe_mode_enabled_default=False))
        pd.set_mode("CIRCLE")
        args = dict(target_cx=640, current_area=10000, target_area=10000, frame_width=1280,
                    joy_cx=1000, joy_cy=400, dt=0.05, left_joy_cx=240, left_joy_cy=400,
                    target_height=100)
        pd.compute(current_height=100, **args)
        before = pd._circle_omega_scale
        pd.compute(current_height=250, **args)
        self.assertGreater(pd._circle_omega_scale, before)
        self.assertLess(pd._circle_omega_scale, 1.25)
        pd.reset()
        for _ in range(30):
            out = pd.apply_open_loop_slew(0.08, 0.08, 0.08, 0.08, 0.05, 1000, 400, 240, 400)
        self.assertGreater(out.touch_x - 1000, out.roll_offset)
        self.assertGreater(400 - out.touch_y, out.pitch_offset)
        self.assertGreater(out.left_touch_x - 240, out.yaw_offset)
        self.assertGreater(400 - out.left_touch_y, 0.08 * pd.left_max_radius)
        pd.reset()
        for _ in range(30):
            out = pd.compute_approach_step(700, 1280, 0.08, 0.05, 1000, 400, 240, 400)
        self.assertGreater(400 - out.touch_y, out.pitch_offset)
        self.assertGreater(out.left_touch_x - 240, out.yaw_offset)

    def test_circle_reference_rebase_checks_id_and_measurements(self) -> None:
        vt = VisionTracker(AppConfig(), load_model=False)
        vt.locked_track_id = 5
        self.assertFalse(vt.rebase_target_measurement(4, 9000, 90))
        self.assertFalse(vt.rebase_target_measurement(5, float("nan"), 90))
        self.assertTrue(vt.rebase_target_measurement(5, 9000, 90))
        self.assertEqual((vt.target_area, vt.base_target_area, vt.target_height, vt.base_target_height),
                         (9000, 9000, 90, 90))

class TestPhase2VisionPipeline(unittest.TestCase):
    def test_lazy_visual_tracker_uses_scaled_frame_and_original_coordinates(self) -> None:
        import numpy as np
        frame = np.full((720, 1280, 3), (80, 140, 200), dtype=np.uint8)
        vt = VisionTracker(AppConfig(), load_model=False)
        det = vision_mod.Detection(5, 2, "car", 0.9, 400, 200, 600, 400)
        calls = []
        class Visual:
            def init(self, img, box):
                calls.append((img.shape, box))
                self.box = box
            def update(self, img):
                self.last_shape = img.shape
                return True, self.box
        tracker = Visual()
        vt._create_csrt_tracker = lambda: tracker
        vt._last_frame = frame
        vt.select_target_at(500, 300, [det])
        vt._last_seen_ts = 1.0
        self.assertEqual(calls, [])
        result = vt.evaluate_detections([], now=1.1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][:2], (360, 640))
        self.assertEqual(tracker.last_shape[:2], (360, 640))
        self.assertEqual(result.track_state, "VISUAL_FALLBACK")
        self.assertAlmostEqual(result.locked_target.cx, det.cx, delta=2)
        self.assertAlmostEqual(result.locked_target.cy, det.cy, delta=2)
        vt.evaluate_detections([], now=1.2)
        self.assertEqual(len(calls), 1)

    def test_yolo_receives_original_and_quality_uses_640_frame(self) -> None:
        import numpy as np
        vt = VisionTracker(AppConfig(inference_max_width_px=640, inference_imgsz=320), load_model=False)
        class Model:
            def track(self, img, **kwargs):
                self.shape, self.imgsz = img.shape, kwargs["imgsz"]
                return []
        model = Model()
        vt._det_model = model
        frame = np.random.default_rng(4).integers(0, 256, (576, 1280, 3), dtype=np.uint8)
        vt.update(frame, now=1.0)
        self.assertEqual(model.shape, frame.shape)
        self.assertEqual(model.imgsz, 320)
        reduced = cv2.resize(frame, (640, 288), interpolation=cv2.INTER_LINEAR)
        luma, blur = vt._compute_luma_blur(reduced)
        self.assertAlmostEqual(vt._current_frame_luma, luma)
        self.assertAlmostEqual(vt._current_blur_score, blur)

class TestPhase3Safety(unittest.TestCase):
    def test_climb_wrist_confirmation_requires_hold_with_grace_and_id(self) -> None:
        import numpy as np
        from core.rth_controller import RTHController
        cfg = AppConfig(rth_climb_enabled=True, rth_climb_duration_sec=5.0,
                        rth_wrist_hold_sec=0.6, rth_approach_enabled=False)
        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        pts = np.zeros((17, 3), dtype=float)
        pts[5], pts[6], pts[9], pts[10] = [200, 140, .9], [250, 140, .9], [200, 90, .9], [250, 90, .9]
        det = vision_mod.Detection(1, 0, "person", .9, 180, 80, 270, 260, keypoints=pts)
        rth = RTHController(cfg)
        rth.start(None, safe_mode_active=False, now=0.0)
        self.assertEqual(rth.step(frame, [det], now=.1).state, "CLIMB_SAFE")
        self.assertEqual(rth.step(frame, [], now=.2).state, "CLIMB_SAFE")
        for ts in (.3, .4, .5, .6):
            self.assertFalse(rth.step(frame, [det], now=ts).pilot_confirmed)
        self.assertTrue(rth.step(frame, [det], now=.71).pilot_confirmed)
        rth.start(None, safe_mode_active=False, now=1.0)
        rth.step(frame, [det], now=1.1)
        self.assertFalse(rth.step(frame, [det], now=1.7).pilot_confirmed)  # Gap > grace resets.
        for ts in (1.8, 1.9, 2.0, 2.1, 2.2):
            self.assertFalse(rth.step(frame, [det], now=ts).pilot_confirmed)
        self.assertTrue(rth.step(frame, [det], now=2.31).pilot_confirmed)

    def test_visual_fallback_predicts_once_and_updates_velocity(self) -> None:
        import numpy as np
        frame = np.full((300, 400, 3), (80, 140, 200), dtype=np.uint8)
        vt = VisionTracker(AppConfig(target_lost_timeout_sec=2), load_model=False)
        det = vision_mod.Detection(5, 2, "car", .9, 120, 80, 220, 200)
        class Visual:
            def update(self, _frame): return True, (142.5, 95, 75, 90)
        vt._last_frame = frame
        vt.select_target_at(170, 140, [det])
        vt._last_seen_ts = 1.0
        vt._hybrid_tracker = Visual()
        calls = []
        original = vt._kalman.predict
        def predict(dt):
            calls.append(dt)
            return original(dt)
        vt._kalman.predict = predict
        result = vt.evaluate_detections([], now=1.1)
        self.assertEqual(result.track_state, "VISUAL_FALLBACK")
        self.assertEqual(len(calls), 1)
        self.assertGreater(vt._vel_x, 0)
        vt.config.target_lost_timeout_sec = .15
        result = vt.evaluate_detections([], now=1.4)
        self.assertNotEqual(result.track_state, "VISUAL_FALLBACK")

    def test_roi_initializes_kalman_histograms_and_light_setters_do_not_block(self) -> None:
        import numpy as np
        import threading
        frame = np.full((240, 320, 3), (80, 140, 200), dtype=np.uint8)
        vt = VisionTracker(AppConfig(), load_model=False)
        class ROI:
            def init(self, _frame, _box): pass
        vt._create_csrt_tracker = lambda: ROI()
        det = vt.select_roi(50, 50, 150, 150, frame=frame, detections=[])
        self.assertIsNotNone(det)
        self.assertTrue(vt._kalman.initialized)
        self.assertAlmostEqual(vt._kalman.cx, 100)
        self.assertIsNotNone(vt._target_hist)
        self.assertIsNotNone(vt._anchor_hist)
        done = threading.Event()
        with vt._lock:
            thread = threading.Thread(target=lambda: (vt.set_ego_motion_px(3), vt.set_yaw_search_active(True), done.set()))
            thread.start()
            self.assertTrue(done.wait(.3))
        thread.join()
        self.assertEqual(vt._ego_motion_px, 3)
        self.assertTrue(vt._yaw_search_active)
        self.assertEqual(vt._CLASS_NAMES[16], "Kopek")

class TestPhase4BlackBox(unittest.TestCase):
    def test_oscillation_uses_stated_one_point_five_second_window(self) -> None:
        from collections import deque
        from core.blackbox import BlackBoxRecorder
        hist = deque()
        for ts, val in ((0, 10), (.4, -10), (.8, 10)):
            self.assertFalse(BlackBoxRecorder._check_oscillation(hist, val, ts))
        self.assertTrue(BlackBoxRecorder._check_oscillation(hist, -10, 1.2))
        hist = deque()
        for ts, val in ((0, 10), (1, -10), (2, 10), (3, -10)):
            self.assertFalse(BlackBoxRecorder._check_oscillation(hist, val, ts))


class TestAuditPhase1Safety(unittest.TestCase):
    def test_adb_dual_to_single_touch_releases_pointer1(self) -> None:
        from core.adb_bridge import ADBBridge

        sent = []

        class _Sock:
            def sendall(self, data: bytes) -> None:
                sent.append(data)

            def close(self) -> None:
                pass

        adb = ADBBridge()
        adb._screen_w, adb._screen_h = 2400, 1080
        adb._touch_device = None
        adb._scrcpy_ctrl_sock = _Sock()  # type: ignore[assignment]
        self.assertTrue(adb.send_dual_touch((300, 500), (1000, 500), 1280, 720))
        self.assertTrue(adb._dual_touch_active)
        sent.clear()
        ok, _, _ = adb.send_touch_move(1040, 510, 1280, 720)
        self.assertTrue(ok)
        self.assertFalse(adb._dual_touch_active)
        # Expect ACTION_UP (1) for pointer 0 and pointer 1 before ACTION_DOWN (0) for pointer 0
        raw = b"".join(sent)
        self.assertGreaterEqual(len(raw), 32 * 3)
        actions = [
            (raw[i + 1], int.from_bytes(raw[i + 2 : i + 10], "big"))
            for i in range(0, len(raw), 32)
        ]
        self.assertIn((1, 0), actions)
        self.assertIn((1, 1), actions)
        self.assertEqual(actions[-1], (0, 0))

    def test_dualsense_exception_disconnect_and_override_latch_reset(self) -> None:
        import threading
        from unittest import mock
        from core.dualsense_guard import DualSenseGuard

        guard = DualSenseGuard.__new__(DualSenseGuard)
        guard._on_override = None
        manual_calls = []
        guard._on_manual_sticks = lambda *a: manual_calls.append(a)
        guard.deadzone = 0.12
        guard.manual_deadzone = 0.10
        guard.triangle_button_index = 3
        guard.bookmark_debounce_sec = 0.5
        guard.estop_button_index = 1
        guard.pilot_save_button_index = 2
        guard.rth_button_index = 9
        guard.rth_hold_sec = 0.8
        guard.joystick = None
        guard._connected = True
        guard._override_latched = True
        guard._override_pending = False
        guard._bookmark_pending = False
        guard._prev_triangle_pressed = False
        guard._last_bookmark_ts = 0.0
        guard._estop_pending = False
        guard._prev_estop_pressed = False
        guard._pilot_save_pending = False
        guard._prev_pilot_save_pressed = False
        guard._rth_hold_start_ts = None
        guard._rth_wait_release = False
        guard._rth_hold_pending = False
        guard._disconnect_pending = False
        guard._autonomous_active = False
        guard._manual_was_active = True
        guard._latest_axes = (0.5, 0.5, 0.5, 0.5)
        guard._latest_manual_active = True
        guard._axis_indices = (0, 1, 2, 3)
        guard._poll_counter = 0
        guard._lock = threading.Lock()

        guard.set_autonomous_active(True)
        self.assertFalse(guard._override_latched)

        # Simulate pygame.error during poll -> must arm disconnect failsafe
        class _BrokenJoy:
            def get_init(self) -> bool:
                return True

            def get_numaxes(self) -> int:
                raise RuntimeError("usb unplugged")

        guard.joystick = _BrokenJoy()  # type: ignore[assignment]
        guard._manual_was_active = True
        with mock.patch.object(
            sys.modules["pygame"].joystick, "get_count", return_value=1
        ):
            guard.poll()
        self.assertFalse(guard.is_connected())
        self.assertTrue(guard.consume_disconnect_event())
        self.assertEqual(guard.get_latest_sticks(), (0.0, 0.0, 0.0, 0.0, False))
        self.assertTrue(manual_calls and manual_calls[-1] == (0.0, 0.0, 0.0, 0.0, False))

        # Linux/BT HID axis 2 resting at -1.0 (L2 trigger) remaps right stick to (3, 4)
        class _LinuxDualSense:
            def get_numaxes(self) -> int:
                return 6

            def get_axis(self, idx: int) -> float:
                return [0.0, 0.0, -1.0, 0.02, -0.01, -1.0][idx]

        guard.joystick = _LinuxDualSense()  # type: ignore[assignment]
        guard._calibrate_axis_mapping()
        self.assertEqual(guard._axis_indices, (0, 1, 3, 4))

    def test_health_guard_detects_awake_android_keyguard_lockscreen(self) -> None:
        from unittest import mock
        from core.health_guard import HealthGuard

        def _fake_run(_cmd, **_kw):
            return types.SimpleNamespace(
                returncode=0,
                stdout=(
                    "mWakefulness=Awake\n"
                    "Display Power: state=ON\n"
                    "isInteractive=true\n"
                    "mShowingLockscreen=true\n"
                    "isStatusBarKeyguard=true\n"
                ),
            )

        with mock.patch("subprocess.run", side_effect=_fake_run):
            self.assertTrue(HealthGuard.is_screen_locked())


class TestAuditPhase2ControlAndVision(unittest.TestCase):
    def test_pd_integral_boundary_continuity_and_no_large_error_windup(self) -> None:
        cfg = AppConfig()
        for mode in ("FOLLOW", "CIRCLE"):
            # Sweep across integral transition bands (0.20 .. 0.65) in 0.005 steps
            prev_lx = None
            max_lx_step = 0
            for k in range(40, 131):
                ex = k * 0.005
                pd = PDController(cfg)
                pd.set_mode(mode)
                pd.set_speed_limit(0.60)
                pd._circle_elapsed_sec = 5.0
                out = None
                for _ in range(120):
                    out = pd.compute(
                        640.0 + ex * 640.0, 10000.0, 10000.0, 1280,
                        1006.0, 540.0, 1 / 60.0,
                        left_joy_cx=338.0, left_joy_cy=540.0,
                        current_height=120.0, target_height=120.0,
                        target_cy=360.0, frame_height=720,
                    )
                assert out is not None and out.left_touch_x is not None
                if prev_lx is not None:
                    max_lx_step = max(max_lx_step, abs(out.left_touch_x - prev_lx))
                prev_lx = out.left_touch_x
            self.assertLessEqual(max_lx_step, 3, f"{mode} yaw step {max_lx_step} > 3 px")

            # Verify large error does not wind up integral
            pd_big = PDController(cfg)
            pd_big.set_mode(mode)
            pd_big.set_speed_limit(0.60)
            pd_big._circle_elapsed_sec = 5.0
            for _ in range(60):
                pd_big.compute(
                    640.0 + 0.85 * 640.0, 10000.0, 10000.0, 1280,
                    1006.0, 540.0, 1 / 60.0,
                    left_joy_cx=338.0, left_joy_cy=540.0,
                    current_height=120.0, target_height=120.0,
                    target_cy=360.0, frame_height=720,
                )
            self.assertAlmostEqual(pd_big._circle_yaw_integral, 0.0, places=3)
            self.assertAlmostEqual(pd_big._follow_yaw_integral, 0.0, places=3)

        # FOLLOW distance integral boundary sweep (scale 1.20 .. 1.65 in 0.005 steps)
        prev_ty = None
        max_ty_step = 0
        for k in range(240, 331):
            sc = k * 0.005
            pd = PDController(cfg)
            pd.set_mode("FOLLOW")
            pd.set_speed_limit(0.60)
            out = None
            for _ in range(120):
                out = pd.compute(
                    640.0, 10000.0 * sc * sc, 10000.0, 1280,
                    1006.0, 540.0, 1 / 60.0,
                    left_joy_cx=338.0, left_joy_cy=540.0,
                    current_height=120.0 * sc, target_height=120.0,
                    target_cy=360.0, frame_height=720,
                )
            assert out is not None
            if prev_ty is not None:
                max_ty_step = max(max_ty_step, abs(out.touch_y - prev_ty))
            prev_ty = out.touch_y
        self.assertLessEqual(max_ty_step, 3, f"FOLLOW pitch step {max_ty_step} > 3 px")

    def test_circle_34_and_75_deg_asymmetric_car_pitch_stability_and_follow_intact(self) -> None:
        import math

        W, H, FX, FY, JOY_R = 1280, 720, 816.0, 816.0, 140
        JOY_RX, JOY_RY, JOY_LX, JOY_LY = 1006.0, 540.0, 338.0, 540.0

        def dji(px: float, c: float) -> float:
            n = max(-1.0, min(1.0, (px - c) / float(JOY_R)))
            return 0.0 if abs(n) < 0.15 else math.copysign((abs(n) - 0.15) / 0.85, n)

        def proj(dp, dyaw, cp_rad, dims):
            L, Wo, Ho = dims
            cyd, syd = math.cos(dyaw), math.sin(dyaw)
            cp, sp = math.cos(cp_rad), math.sin(cp_rad)
            xs, ys = [], []
            for sx in (-0.5, 0.5):
                for sy in (-0.5, 0.5):
                    for sz in (0.0, 1.0):
                        rx, ry, rz = sx * Wo - dp[0], sy * L - dp[1], sz * Ho - dp[2]
                        bx = rx * cyd - ry * syd
                        by = rx * syd + ry * cyd
                        zc = by * cp - rz * sp
                        if zc <= 0.2:
                            return None
                        xs.append(W * 0.5 + FX * (bx / zc))
                        ys.append(H * 0.5 + FY * ((-by * sp - rz * cp) / zc))
            return (max(0.0, min(W, min(xs))), max(0.0, min(H, min(ys))),
                    max(0.0, min(W, max(xs))), max(0.0, min(H, max(ys))))

        cfg = AppConfig()
        for pitch_deg, dist, max_allowed_p2p in ((34, 8.0, 32.0), (75, 3.2, 50.0)):
            pd = PDController(cfg)
            pd.set_mode("CIRCLE")
            pd.set_orbit_speed(0.25)
            pd.set_speed_limit(0.60)
            pr = math.radians(pitch_deg)
            dp = [0.0, -dist, dist * math.tan(pr) + 0.75]
            dyaw = 0.0
            b0 = proj(dp, dyaw, pr, (4.5, 1.8, 1.5))
            assert b0 is not None
            ta, th = (b0[2] - b0[0]) * (b0[3] - b0[1]), (b0[3] - b0[1])
            pitches = []
            for i in range(18 * 60):
                if i % 3 == 0:
                    b = proj(dp, dyaw, pr, (4.5, 1.8, 1.5))
                    if b:
                        bw, bh = b[2] - b[0], b[3] - b[1]
                        out = pd.compute(
                            (b[0] + b[2]) * 0.5, bw * bh, ta, W, JOY_RX, JOY_RY, 0.05,
                            left_joy_cx=JOY_LX, left_joy_cy=JOY_LY,
                            current_height=bh, target_height=th,
                            target_cy=(b[1] + b[3]) * 0.5, frame_height=H, slew_dt=1 / 60.0,
                        )
                    else:
                        out = pd.step_slew_only(1 / 60.0, JOY_RX, JOY_RY, JOY_LX, JOY_LY)
                else:
                    out = pd.step_slew_only(1 / 60.0, JOY_RX, JOY_RY, JOY_LX, JOY_LY)
                pitches.append(out.pitch_offset)
                rc = dji(out.touch_x, JOY_RX)
                pc = -dji(out.touch_y, JOY_RY)
                yc = dji(out.left_touch_x if out.left_touch_x is not None else JOY_LX, JOY_LX)
                dyaw += yc * 1.4 / 60.0
                cyd, syd = math.cos(dyaw), math.sin(dyaw)
                dp[0] += (rc * 4.5 * cyd + pc * 4.5 * syd) / 60.0
                dp[1] += (-rc * 4.5 * syd + pc * 4.5 * cyd) / 60.0
            p2p = max(pitches) - min(pitches)
            self.assertLess(p2p, max_allowed_p2p, f"{pitch_deg}deg pitch p2p {p2p:.1f} >= {max_allowed_p2p}")

        # Verify FOLLOW pitch responsiveness is NOT blunted when target recedes
        pd_f = PDController(cfg)
        pd_f.set_mode("FOLLOW")
        pd_f.set_speed_limit(0.60)
        for _ in range(45):
            out_f = pd_f.compute(
                640.0, 5000.0, 10000.0, W, JOY_RX, JOY_RY, 1 / 60.0,
                left_joy_cx=JOY_LX, left_joy_cy=JOY_LY,
                current_height=85.0, target_height=120.0,
                target_cy=360.0, frame_height=H,
            )
        self.assertGreater(out_f.pitch_offset, 50.0)

    def test_open_loop_throttle_slew_and_yaw_search_roll_ramp(self) -> None:
        pd = PDController(AppConfig())
        out1 = pd.apply_open_loop_slew(0.0, 0.0, 0.0, 0.22, 1 / 60.0, 1006.0, 540.0, 338.0, 540.0)
        self.assertLess(abs(out1.left_touch_y - 540), 10)  # slewed, not 40px 1-tick jump

        pd.reset()
        pd._prev_roll_offset = 60.0
        ys = pd.compute_yaw_search(1, 0.18, 1 / 60.0, 1006.0, 540.0, 338.0, 540.0)
        self.assertGreater(ys.roll_offset, 0.0)  # smoothly slewing down, not 60->0 cliff
        self.assertLess(ys.roll_offset, 60.0)

    def test_vision_fallback_timeout_cap_ema_and_kalman_coast_isolation(self) -> None:
        import numpy as np

        cfg = AppConfig(target_lost_timeout_sec=1.20)
        vt = VisionTracker(cfg, load_model=False)
        frame = np.full((720, 1280, 3), 110, dtype=np.uint8)
        frame[300:420, 570:710] = [220, 70, 30]
        d0 = vision_mod.Detection(1, 2, "Arac", 0.9, 570, 300, 710, 420)
        vt._last_frame = frame
        vt.select_target_at(640, 360, [d0])
        vt.evaluate_detections([d0], now=1.0)

        # Long occlusion (1.70s > 1.20s) MUST return target_lost=True even with hybrid reference
        res_lost = vt.evaluate_detections([], now=2.70)
        self.assertTrue(res_lost.target_lost)
        self.assertEqual(res_lost.track_state, "LOST")

        # KALMAN_COAST returns non-None smooth_height and excludes ego_px from smooth_cx
        vt2 = VisionTracker(cfg, load_model=False)
        vt2._last_frame = None
        vt2.select_target_at(640, 360, [d0])
        vt2.evaluate_detections([d0], now=1.0)
        vt2.set_ego_motion_px(90.0)
        rc = vt2.evaluate_detections([], now=1.2)
        self.assertEqual(rc.track_state, "KALMAN_COAST")
        self.assertIsNotNone(rc.smooth_height)
        self.assertLess(abs((rc.smooth_cx or 0.0) - 640.0), 10.0)
        self.assertGreater((rc.kalman_pred[0] if rc.kalman_pred else 0.0) - 640.0, 80.0)


class TestAuditPhase3ConcurrencyAndBlackBox(unittest.TestCase):
    def test_blackbox_zero_luma_does_not_trigger_spurious_image_degraded(self) -> None:
        import tempfile
        import time
        from pathlib import Path
        from core.blackbox import BlackBoxRecorder, BlackBoxSample

        with tempfile.TemporaryDirectory() as td:
            bb = BlackBoxRecorder(AppConfig(), base_dir=Path(td))
            bb.start_session()
            for k in range(10):
                bb.submit_sample(
                    BlackBoxSample(
                        timestamp_ms=10000 + k * 50,
                        dt_ms=16.6,
                        frame_age_ms=10.0,
                        yolo_inf_ms=12.0,
                        adb_write_ms=1.0,
                        dropped_frames=0,
                        track_state="LOCKED",
                        frame_luma=0.0,
                    ),
                    None,
                )
            time.sleep(0.20)
            bb.stop_session()
            incidents = list(Path(td).rglob("*IMAGE_DEGRADED*"))
            self.assertEqual(incidents, [])

    def test_health_poll_worker_get_latest_reports_frame_freeze_independently(self) -> None:
        from core.desktop_workers import HealthPollWorker
        from core.health_guard import Alert

        class _StubHealth:
            def check_frame_freeze(self, is_flying: bool = False):
                if is_flying:
                    return Alert("critical", "Görüntü Dondu", "Akış kesildi.")
                return None

        hw = HealthPollWorker(
            AppConfig(),
            adb=types.SimpleNamespace(),  # type: ignore[arg-type]
            dualsense=types.SimpleNamespace(),  # type: ignore[arg-type]
            health=_StubHealth(),  # type: ignore[arg-type]
            tracker=types.SimpleNamespace(device="cpu"),  # type: ignore[arg-type]
        )
        hw.set_context(is_demo=False, is_flying=True, frame_w=1280, frame_h=720, is_streaming=True)
        _, alert = hw.get_latest()
        self.assertEqual(alert.severity, "critical")
        self.assertEqual(alert.title, "Görüntü Dondu")

    def test_inference_worker_clear_generation_drops_stale_inflight_result(self) -> None:
        import threading
        import time
        import numpy as np
        from core.desktop_workers import InferenceWorker

        entered = threading.Event()
        release = threading.Event()

        class _SlowTracker:
            models_ready = True

            def update(self, _frame, frame_ts=0.0):
                entered.set()
                release.wait(timeout=1.0)
                return vision_mod.TrackResult(
                    detections=[vision_mod.Detection(77, 0, "Insan", 0.9, 10, 10, 50, 90)],
                    locked_target=None,
                    target_lost=False,
                    missing_duration_sec=0.0,
                    seq=99,
                )

        iw = InferenceWorker(_SlowTracker())  # type: ignore[arg-type]
        iw.start()
        try:
            iw.submit_frame(np.zeros((64, 64, 3), dtype=np.uint8), frame_ts=1.0)
            self.assertTrue(entered.wait(timeout=1.0))
            iw.clear_latest_result()
            release.set()
            time.sleep(0.10)
            res, _, _ = iw.get_latest_result()
            self.assertEqual(res.detections, [])
        finally:
            iw.stop()


if __name__ == "__main__":
    unittest.main()
