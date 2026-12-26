"""Integration & security tests for FastAPI/WebSocket server and shared process lock."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

HAS_WEB_DEPS = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("uvicorn") is not None
    and importlib.util.find_spec("websockets") is not None
)
HAS_HTTPX = importlib.util.find_spec("httpx") is not None
HAS_REAL_CV2_NP = (
    importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("numpy") is not None
)

# Allow importing engine/server when optional desktop/cv deps aren't in this Python
for mod_name, attrs in (
    ("cv2", {}),
    ("numpy", {"zeros": lambda *_a, **_k: None, "full": lambda *_a, **_k: None, "ndarray": object, "uint8": int}),
    (
        "pygame",
        {
            "get_init": lambda: True,
            "init": lambda: None,
            "event": types.SimpleNamespace(pump=lambda: None),
            "joystick": types.SimpleNamespace(
                JoystickType=object, get_init=lambda: True, init=lambda: None, quit=lambda: None, get_count=lambda: 0
            ),
        },
    ),
    ("mss", {"mss": lambda: None}),
    ("ultralytics", {"YOLO": object}),
    (
        "torch",
        {
            "cuda": types.SimpleNamespace(is_available=lambda: False),
            "backends": types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        },
    ),
):
    if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
        m = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[mod_name] = m

from engine.process_lock import acquire_process_lock, release_process_lock
from server.security import SESSION_COOKIE_NAME, generate_session_token
from server.uploads import resolve_safe_upload_path, save_streamed_upload


class _StubADB:
    is_estop_latched = False
    supports_dual_touch = True


class _StubEngine:
    """Lightweight engine double for server HTTP/WS tests."""

    def __init__(self) -> None:
        self.adb = _StubADB()
        self.cmds = []
        self.disconnect_calls = 0
        self.connect_calls = 0
        self.reconnect_calls = 0
        self.estop_calls = 0
        self._seq = 1
        self._ev_listeners = []
        self._ack_listeners = []

    def add_event_listener(self, cb) -> None:
        self._ev_listeners.append(cb)

    def add_ack_listener(self, cb) -> None:
        self._ack_listeners.append(cb)

    def enqueue_command(self, cmd) -> None:
        self.cmds.append(cmd)
        if cmd.name == "emergency_stop":
            self.estop_calls += 1
        from engine.commands import CommandAck

        ack = CommandAck(cmd.cmd_id, True, "ok")
        for cb in self._ack_listeners:
            cb(ack)

    def get_state_snapshot(self):
        return {"schema_version": 1, "seq": self._seq, "ts": time.time(), "tracking_active": False}

    def get_latest_raw_frame(self):
        return (None, 0, 0.0)

    def get_diag_snapshot(self):
        return {"dt_p50_ms": 16.0, "dt_p99_ms": 17.5}

    def _collect_settings_dict(self):
        return {"safe_mode_enabled": True}

    def on_controller_connected(self) -> None:
        self.connect_calls += 1

    def on_controller_reconnected(self) -> None:
        self.reconnect_calls += 1

    def on_controller_disconnected(self) -> None:
        self.disconnect_calls += 1


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@unittest.skipUnless(HAS_WEB_DEPS, "fastapi/uvicorn/websockets not installed in this Python")
class TestWebServer(unittest.TestCase):
    def setUp(self) -> None:
        import uvicorn
        from server.app import create_app

        self._tmp = tempfile.TemporaryDirectory()
        self.web_dir = Path(self._tmp.name) / "web"
        self.web_dir.mkdir(parents=True, exist_ok=True)
        (self.web_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
        self.upload_dir = Path(self._tmp.name) / "uploads"

        self.port = _free_port()
        self.token = generate_session_token()
        self.engine = _StubEngine()
        self.app = create_app(
            self.engine,  # type: ignore[arg-type]
            port=self.port,
            session_token=self.token,
            web_dir=self.web_dir,
            upload_dir=self.upload_dir,
        )
        cfg = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=0.3) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

    def tearDown(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=2.0)
        self._tmp.cleanup()

    def _get_cookie(self) -> str:
        opener = urllib.request.build_opener(_NoRedirectHandler())
        try:
            opener.open(f"http://127.0.0.1:{self.port}/?token={self.token}")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 302)
            sc = err.headers.get("Set-Cookie", "")
            self.assertIn("HttpOnly", sc)
            self.assertIn("SameSite=strict", sc)
            return sc.split(";")[0]
        self.fail("Expected 302 redirect")
        return ""

    def test_health_token_cookie_csp_and_unauthorized_rejection(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read().decode()), {"ok": True})
            self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(r.headers.get("Referrer-Policy"), "no-referrer")
            self.assertIn("default-src 'self'", r.headers.get("Content-Security-Policy", ""))

        # Unauthenticated requests rejected
        for path in ("/", "/api/settings/schema", "/api/diag", "/video"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}")
            self.assertEqual(ctx.exception.code, 401)

        cookie = self._get_cookie()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/settings/schema",
            headers={"Cookie": cookie},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            keys = {item["key"] for item in data["schema"]}
            self.assertIn("rth_enabled", keys)
            self.assertIn("key_rth_toggle", keys)

    def test_ws_security_single_controller_ratelimit_size_and_disconnect_hover(self) -> None:
        import websockets

        cookie = self._get_cookie()
        ws_url = f"ws://127.0.0.1:{self.port}/ws"
        origin_ok = f"http://127.0.0.1:{self.port}"

        async def _run():
            # Wrong origin rejected
            with self.assertRaises(Exception):
                async with websockets.connect(
                    ws_url,
                    additional_headers={"Cookie": cookie},
                    origin="http://evil.example.com",
                ):
                    pass

            # Controller connects
            async with websockets.connect(
                ws_url,
                additional_headers={"Cookie": cookie},
                origin=origin_ok,
            ) as ws1:
                await ws1.send(json.dumps({"t": "ping", "n": 1}))
                # Read pong (skip initial state if any)
                got_pong = False
                for _ in range(5):
                    msg = json.loads(await asyncio.wait_for(ws1.recv(), timeout=1.0))
                    if msg.get("t") == "pong":
                        got_pong = True
                        break
                self.assertTrue(got_pong)

                # Second WS is read-only
                async with websockets.connect(
                    ws_url,
                    additional_headers={"Cookie": cookie},
                    origin=origin_ok,
                ) as ws2:
                    await ws2.send(json.dumps({"t": "cmd", "id": 100, "name": "toggle_tracking", "args": {}}))
                    ack2 = None
                    for _ in range(5):
                        m = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
                        if m.get("t") == "ack":
                            ack2 = m
                            break
                    self.assertIsNotNone(ack2)
                    self.assertEqual(ack2["reason"], "read_only")

                # Rate limit (>50/sec) rejects normal cmds, emergency_stop exempt
                for i in range(1, 55):
                    await ws1.send(json.dumps({"t": "cmd", "id": i, "name": "recalibrate", "args": {}}))
                await ws1.send(json.dumps({"t": "cmd", "id": 999, "name": "emergency_stop", "args": {}}))
                reasons = []
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and len(reasons) < 55:
                    try:
                        m = json.loads(await asyncio.wait_for(ws1.recv(), timeout=0.2))
                        if m.get("t") == "ack":
                            reasons.append((m["id"], m["reason"]))
                    except asyncio.TimeoutError:
                        break
                self.assertIn("rate_limited", [r for _, r in reasons])
                self.assertTrue(any(cid == 999 and r == "ok" for cid, r in reasons))

                # 1.5s silence triggers disconnect -> hover
                t_silent = time.monotonic()
                with self.assertRaises(Exception):
                    while True:
                        await asyncio.wait_for(ws1.recv(), timeout=2.5)
                measured = time.monotonic() - t_silent
                self.assertGreaterEqual(measured, 1.35)
                self.assertLessEqual(measured, 2.3)
                self.assertGreaterEqual(self.engine.disconnect_calls, 1)

        asyncio.run(_run())

    def test_upload_validation_and_process_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            udir = Path(tmp) / "uploads"
            with self.assertRaises(ValueError):
                resolve_safe_upload_path(udir, "../evil.mp4")
            ok, _fn, reason = save_streamed_upload(udir, "bad.exe", [b"1234"])
            self.assertFalse(ok)
            self.assertEqual(reason, "invalid_extension")

            # Shared process lock: stale dead PID cleaned, live PID rejected
            lock_p = Path(tmp) / ".neo_autonomy.lock"
            lock_p.write_text("999999", encoding="utf-8")
            acquired = acquire_process_lock(Path(tmp))
            self.assertEqual(int(acquired.read_text()), os.getpid())
            release_process_lock(acquired)
            self.assertFalse(lock_p.exists())

    def test_settings_schema_includes_rth_tab(self) -> None:
        from engine.settings_schema import SETTINGS_SCHEMA

        visible = [item for item in SETTINGS_SCHEMA if not item.get("hidden", False)]
        tabs = {item["tab"] for item in visible}
        keys = {item["key"] for item in visible}
        self.assertIn("Hibrit RTH", tabs)
        self.assertIn("rth_enabled", keys)
        self.assertIn("key_rth_toggle", keys)

    def test_web_main_browser_flags_default_app_and_no_browser(self) -> None:
        from unittest.mock import MagicMock, patch
        import web_main

        url = "http://127.0.0.1:12345/?token=abc"
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / ".web_profile"

            # Default mode: opens system default browser via webbrowser.open(url, new=2)
            with patch.object(web_main.webbrowser, "open") as mock_open, patch.object(
                web_main, "_find_chrome_or_edge"
            ) as mock_find:
                web_main._launch_browser(url, pdir)
                mock_open.assert_called_once_with(url, new=2)
                mock_find.assert_not_called()

            # App mode with Chrome present: launches --app subprocess
            with patch.object(web_main, "_find_chrome_or_edge", return_value="/usr/bin/chrome"), patch.object(
                web_main.subprocess, "Popen"
            ) as mock_popen, patch.object(web_main.webbrowser, "open") as mock_open:
                web_main._launch_browser(url, pdir, mode="app")
                mock_popen.assert_called_once()
                mock_open.assert_not_called()

            # --no-browser CLI flag skips _launch_browser; default CLI calls mode="default"
            fake_engine = MagicMock()
            fake_engine.run_loop.return_value = None
            with patch.object(web_main, "acquire_process_lock", return_value=Path(tmp) / ".lock"), patch.object(
                web_main, "release_process_lock"
            ), patch.object(web_main, "FlightEngine", return_value=fake_engine), patch.object(
                web_main, "create_app", return_value=MagicMock()
            ), patch.object(web_main.uvicorn, "Server") as mock_srv, patch.object(
                web_main, "_wait_for_health", return_value=True
            ), patch.object(web_main, "_launch_browser") as mock_launch:
                mock_srv.return_value.run.return_value = None
                rc1 = web_main.main(["--source", "window", "--no-browser"])
                self.assertEqual(rc1, 0)
                self.assertEqual(mock_srv.call_args.args[0].ws_max_size, 65536)
                mock_launch.assert_not_called()

                rc2 = web_main.main(["--source", "window"])
                self.assertEqual(rc2, 0)
                mock_launch.assert_called_once()
                self.assertEqual(mock_launch.call_args.kwargs.get("mode"), "default")

    def test_diag_includes_system_cpu_and_ram(self) -> None:
        cookie = self._get_cookie()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/diag",
            headers={"Cookie": cookie},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            self.assertIn("system", data)
            sys_block = data["system"]
            self.assertIn("proc_cpu_pct", sys_block)
            self.assertIn("proc_ram_mb", sys_block)
            self.assertIn("sys_ram_pct", sys_block)

    def test_post_calibrate_auto_endpoint(self) -> None:
        cookie = self._get_cookie()
        self.engine.auto_calibrate_from_frame = lambda: {  # type: ignore[attr-defined]
            "ok": True,
            "message": "Sol ve sağ sanal joystickler otomatik olarak kalibre edildi.",
            "left": {"cx": 256.0, "cy": 432.0, "radius_px": 72},
            "right": {"cx": 1024.0, "cy": 432.0, "radius_px": 72},
            "frame_w": 1280,
            "frame_h": 576,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/calibrate/auto",
            data=b"{}",
            method="POST",
            headers={"Cookie": cookie, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            self.assertTrue(data["ok"])
            self.assertEqual(data["left"]["cx"], 256.0)
            self.assertEqual(data["right"]["cx"], 1024.0)

    def test_primary_ws_disconnect_grace_reconnect_vs_shutdown_and_broadcast(self) -> None:
        import uvicorn
        import websockets
        from server.app import create_app

        shutdown_calls = 0

        def _on_shutdown() -> None:
            nonlocal shutdown_calls
            shutdown_calls += 1

        eng2 = _StubEngine()
        port2 = _free_port()
        tok2 = "test_token_lifecycle_9876543210"
        app2 = create_app(
            eng2,  # type: ignore[arg-type]
            port=port2,
            session_token=tok2,
            disconnect_timeout_sec=5.0,
            controller_shutdown_grace_sec=0.35,
            on_server_shutdown_requested=_on_shutdown,
        )
        srv2 = uvicorn.Server(uvicorn.Config(app2, host="127.0.0.1", port=port2, log_level="error"))
        th2 = threading.Thread(target=srv2.run, daemon=True)
        th2.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port2}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None

            opener = urllib.request.build_opener(_NoRedirect())
            cookie2 = None
            try:
                opener.open(f"http://127.0.0.1:{port2}/?token={tok2}")
            except urllib.error.HTTPError as e:
                cookie2 = e.headers.get("Set-Cookie", "").split(";", 1)[0]
            assert cookie2

            ws_url = f"ws://127.0.0.1:{port2}/ws"
            origin_ok = f"http://127.0.0.1:{port2}"

            async def _run():
                # 1. Primary connects, secondary connects & closes -> no HOVER, no shutdown
                ws1 = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                ws2 = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                await ws2.close()
                await asyncio.sleep(0.45)
                self.assertEqual(eng2.disconnect_calls, 0)
                self.assertEqual(shutdown_calls, 0)

                # 2. Primary disconnects -> immediate HOVER, reconnects within grace -> stays alive
                await ws1.close()
                await asyncio.sleep(0.10)
                self.assertEqual(eng2.disconnect_calls, 1)
                ws1b = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                await asyncio.sleep(0.45)
                self.assertEqual(shutdown_calls, 0)

                # 3. POST /api/shutdown broadcasts {"type": "server_shutdown"} to connected client
                req_sd = urllib.request.Request(
                    f"http://127.0.0.1:{port2}/api/shutdown",
                    data=b"{}",
                    method="POST",
                    headers={"Cookie": cookie2},
                )
                await asyncio.to_thread(urllib.request.urlopen, req_sd)
                got_shutdown_msg = False
                for _ in range(10):
                    raw = await asyncio.wait_for(ws1b.recv(), timeout=1.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "server_shutdown":
                        got_shutdown_msg = True
                        break
                self.assertTrue(got_shutdown_msg)
                await ws1b.close()

            asyncio.run(_run())
        finally:
            srv2.should_exit = True
            th2.join(timeout=2.0)

        # 4. Separate grace-expiry check without /api/shutdown
        shutdown_calls2 = 0

        def _on_shutdown2() -> None:
            nonlocal shutdown_calls2
            shutdown_calls2 += 1

        eng3 = _StubEngine()
        port3 = _free_port()
        tok3 = "test_token_grace_expiry_123456"
        app3 = create_app(
            eng3,  # type: ignore[arg-type]
            port=port3,
            session_token=tok3,
            disconnect_timeout_sec=5.0,
            controller_shutdown_grace_sec=0.30,
            on_server_shutdown_requested=_on_shutdown2,
        )
        srv3 = uvicorn.Server(uvicorn.Config(app3, host="127.0.0.1", port=port3, log_level="error"))
        th3 = threading.Thread(target=srv3.run, daemon=True)
        th3.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port3}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            class _NoRedirect3(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None

            opener3 = urllib.request.build_opener(_NoRedirect3())
            cookie3 = None
            try:
                opener3.open(f"http://127.0.0.1:{port3}/?token={tok3}")
            except urllib.error.HTTPError as e:
                cookie3 = e.headers.get("Set-Cookie", "").split(";", 1)[0]
            assert cookie3

            async def _run3():
                ws = await websockets.connect(
                    f"ws://127.0.0.1:{port3}/ws",
                    additional_headers={"Cookie": cookie3},
                    origin=f"http://127.0.0.1:{port3}",
                )
                await ws.close()
                await asyncio.sleep(0.45)

            asyncio.run(_run3())
            self.assertEqual(eng3.disconnect_calls, 1)
            self.assertEqual(shutdown_calls2, 1)
        finally:
            srv3.should_exit = True
            th3.join(timeout=2.0)

    def test_liquid_glass_ui_static_assets_and_selftest(self):
        import uvicorn
        from server.app import create_app

        real_web_dir = Path(__file__).resolve().parent.parent / "web"
        port = _free_port()
        tok = generate_session_token()
        app = create_app(_StubEngine(), port=port, session_token=tok, web_dir=real_web_dir, upload_dir=self.upload_dir)  # type: ignore[arg-type]
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            opener = urllib.request.build_opener(_NoRedirectHandler())
            cookie = ""
            try:
                opener.open(f"http://127.0.0.1:{port}/?token={tok}")
            except urllib.error.HTTPError as err:
                cookie = err.headers.get("Set-Cookie", "").split(";", 1)[0]
            self.assertTrue(cookie)

            selftest_js = ""
            for path in [
                "/",
                "/static/css/styles.css",
                "/static/js/main.js",
                "/static/js/flightEngine.js",
                "/static/js/canvasHud.js",
                "/static/js/wsClient.js",
                "/static/js/blackbox.js",
                "/static/assets/targets/person_1.png",
                "/static/assets/targets/person_2.png",
                "/static/assets/targets/car_1.png",
                "/static/selftest.html",
                "/static/selftest.js",
            ]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    headers={"Cookie": cookie},
                )
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    self.assertEqual(r.status, 200, f"GET {path} failed: {r.status}")
                    csp = r.headers.get("Content-Security-Policy", "")
                    self.assertIn("default-src 'self'", csp)
                    if path == "/static/selftest.js":
                        selftest_js = r.read().decode("utf-8")

            self.assertNotIn("./modules/", selftest_js)
        finally:
            srv.should_exit = True
            th.join(timeout=2.0)

    def test_post_sim_infer_endpoint_decodes_jpeg_and_returns_detections(self) -> None:
        import cv2
        import numpy as np

        if not hasattr(cv2, "imdecode"):
            return

        cookie = self._get_cookie()
        self.engine.infer_simulation_frame = lambda frame, allowed=None: {  # type: ignore[attr-defined]
            "ok": True,
            "detections": [{"x1": 100.0, "y1": 80.0, "x2": 200.0, "y2": 280.0, "conf": 0.91, "className": "person"}],
            "inf_ms": 9.5,
        }
        img = np.zeros((32, 64, 3), dtype=np.uint8)
        ok_enc, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok_enc)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/sim/infer",
            data=bytes(buf),
            method="POST",
            headers={"Cookie": cookie, "Content-Type": "image/jpeg", "X-Allowed-Classes": "person"},
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            self.assertEqual(r.status, 200)
            payload = json.loads(r.read().decode("utf-8"))
            self.assertTrue(payload["ok"])
            self.assertEqual(len(payload["detections"]), 1)

    def test_emergency_hover_beacon_endpoint(self):
        # Unauthenticated request must fail closed
        req_unauth = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/emergency_hover",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_unauth, timeout=2.0)
        self.assertEqual(ctx.exception.code, 401)

        cookie = self._get_cookie()
        before_estop = self.engine.estop_calls
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/emergency_hover",
            data=b"{}",
            method="POST",
            headers={"Cookie": cookie, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            self.assertEqual(r.status, 200)
            self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])
        self.assertEqual(self.engine.estop_calls, before_estop + 1)
        self.assertEqual(self.engine.cmds[-1].name, "emergency_stop")


class TestPreviewNotifications(unittest.TestCase):
    def test_waiters_wake_on_frame_cancel_and_shutdown(self) -> None:
        from server.video import PreviewEncoder
        async def check():
            preview = PreviewEncoder(lambda: (None, 0, 0))
            wait1 = asyncio.create_task(preview.wait_for_jpeg(0))
            wait2 = asyncio.create_task(preview.wait_for_jpeg(0))
            cancelled = asyncio.create_task(preview.wait_for_jpeg(0))
            await asyncio.sleep(0)
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            with preview._lock:
                preview._latest_jpeg = b"jpeg"
                preview._latest_seq = 1
            preview._notify_waiters()
            self.assertEqual(await asyncio.wait_for(wait1, 1), (b"jpeg", 1))
            self.assertEqual(await asyncio.wait_for(wait2, 1), (b"jpeg", 1))
            pending = asyncio.create_task(preview.wait_for_jpeg(1))
            await asyncio.sleep(0)
            preview.stop()
            await asyncio.wait_for(pending, 1)
            self.assertEqual(len(preview._waiters), 0)
        asyncio.run(check())

    @unittest.skipUnless(HAS_REAL_CV2_NP, "cv2 and numpy required for JPEG preview encoding")
    def test_encoder_publishes_jpeg_to_waiter(self) -> None:
        import numpy as np
        from server.video import PreviewEncoder
        async def check():
            frame = np.full((180, 320, 3), 128, dtype=np.uint8)
            preview = PreviewEncoder(lambda: (frame, 1, time.monotonic()), target_fps=30)
            preview.add_client()
            preview.start()
            try:
                jpeg, seq = await asyncio.wait_for(preview.wait_for_jpeg(0), 2)
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
                self.assertGreater(seq, 0)
            finally:
                preview.remove_client()
                preview.stop()
        asyncio.run(check())

class TestPhase4UploadAndLock(unittest.TestCase):
    def test_async_upload_streams_bounds_and_cleans_on_cancel(self) -> None:
        from unittest.mock import patch
        from server.uploads import save_async_streamed_upload
        async def check(root):
            async def chunks():
                yield b"1234"
                files = list(root.glob(".upload_*.png"))
                self.assertEqual(len(files), 1)
                self.assertEqual(files[0].stat().st_size, 4)
                yield b"5678"
            with patch("server.uploads.MAX_UPLOAD_BYTES", 8), patch("server.uploads.validate_media_file", return_value=True):
                ok, name, reason = await save_async_streamed_upload(root, "test.png", chunks())
                self.assertTrue(ok, reason)
                self.assertEqual((root / name).read_bytes(), b"12345678")
            async def too_big():
                yield b"1234"
                yield b"56789"
            with patch("server.uploads.MAX_UPLOAD_BYTES", 8):
                ok, _, reason = await save_async_streamed_upload(root, "test.png", too_big())
                self.assertFalse(ok)
                self.assertEqual(reason, "file_too_large")
            async def cancelled():
                yield b"1234"
                raise asyncio.CancelledError()
            with self.assertRaises(asyncio.CancelledError):
                await save_async_streamed_upload(root, "test.png", cancelled())
            self.assertEqual(list(root.glob(".upload_*")), [])
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(check(Path(tmp)))

    def test_concurrent_process_lock_reclaims_stale_only_once(self) -> None:
        import concurrent.futures
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".neo_autonomy.lock").write_text("99999999")
            barrier = threading.Barrier(8)
            def acquire():
                barrier.wait()
                try:
                    return acquire_process_lock(root)
                except RuntimeError:
                    return None
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: acquire(), range(8)))
            winners = [p for p in results if p is not None]
            self.assertEqual(len(winners), 1)
            release_process_lock(winners[0])
            self.assertFalse((root / ".neo_autonomy.lock").exists())

    def test_windows_pid_exit_code(self) -> None:
        import ctypes
        from unittest.mock import patch
        from engine import process_lock
        class Kernel:
            code = 259
            def OpenProcess(self, *args): return 123
            def GetExitCodeProcess(self, handle, out):
                ctypes.cast(out, ctypes.POINTER(ctypes.c_ulong)).contents.value = self.code
                return 1
            def CloseHandle(self, handle): return 1
        kernel = Kernel()
        with patch.object(process_lock.sys, "platform", "win32"), patch.object(ctypes, "windll", types.SimpleNamespace(kernel32=kernel), create=True):
            self.assertTrue(process_lock._is_pid_alive(100))
            kernel.code = 0
            self.assertFalse(process_lock._is_pid_alive(100))
            kernel.OpenProcess = lambda *args: 0
            kernel.GetLastError = lambda: 5
            self.assertTrue(process_lock._is_pid_alive(100))
            kernel.GetLastError = lambda: 87
            self.assertFalse(process_lock._is_pid_alive(100))

    @unittest.skipUnless(HAS_WEB_DEPS and HAS_HTTPX, "fastapi/uvicorn/websockets/httpx required")
    def test_server_logs_upload_rtt_and_diagnostics(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from config import AppConfig
        from core.blackbox import BlackBoxRecorder
        from server.app import create_app
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = _StubEngine()
            engine.blackbox = BlackBoxRecorder(AppConfig(blackbox_logs_dir="recordings"), base_dir=root)
            session = engine.blackbox.logs_root / "flight_test"
            session.mkdir(parents=True)
            (session / "flight_report.md").write_text("report")
            port, token = 46781, generate_session_token()
            app = create_app(engine, port=port, session_token=token, upload_dir=root / "uploads")
            with TestClient(app, base_url=f"http://127.0.0.1:{port}") as client:
                client.cookies.set(SESSION_COOKIE_NAME, token)
                logs = client.get("/api/logs")
                self.assertEqual(logs.status_code, 200)
                self.assertEqual(logs.json()["sessions"][0]["id"], "flight_test")
                self.assertEqual(client.get("/api/logs/flight_test/report").json()["markdown"], "report")
                with patch("server.uploads.MAX_UPLOAD_BYTES", 8):
                    result = client.post("/api/demo/upload?filename=test.png", content=b"123456789")
                    self.assertEqual(result.status_code, 413)
                    result = client.post("/api/demo/upload?filename=test.png", content=b"invalid")
                    self.assertEqual(result.status_code, 400)
                self.assertEqual(list((root / "uploads").iterdir()), [])
                with client.websocket_connect(f"ws://127.0.0.1:{port}/ws", headers={"origin": f"http://127.0.0.1:{port}"}) as ws:
                    ws.send_json({"t": "ping", "n": 42, "rtt_ms": 123.5})
                    for _ in range(10):
                        if ws.receive_json().get("t") == "pong":
                            break
                    else:
                        self.fail("pong was not received")
                    self.assertEqual(client.get("/api/diag").json()["ws"]["rtt_ms"], 123.5)
                    ws.send_json({"t": "ping", "n": 43, "rtt_ms": 10 ** 400})
                    for _ in range(10):
                        if ws.receive_json().get("t") == "pong":
                            break
                    else:
                        self.fail("pong after invalid RTT was not received")
                    self.assertEqual(client.get("/api/diag").json()["ws"]["rtt_ms"], 123.5)
                    engine._ev_listeners[0]("critical", {"title": "test alarm"})
                    for _ in range(10):
                        if ws.receive_json().get("kind") == "critical":
                            break
                    else:
                        self.fail("engine event was not received")
                    entries = client.get("/api/diag/logs").json()["entries"]
                    self.assertTrue(any(e["kind"] == "ws_connected" for e in entries))
                    self.assertTrue(any(e["kind"] == "engine_event" and e["title"] == "test alarm" for e in entries))
                entries = client.get("/api/diag/logs").json()["entries"]
                self.assertTrue(any(e["kind"] == "ws_disconnected" for e in entries))

    def test_stale_lock_reclamation_is_exclusive_across_processes(self) -> None:
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".neo_autonomy.lock").write_text("99999999")
            script = '''
import os, sys, time
from pathlib import Path
from engine.process_lock import acquire_process_lock, release_process_lock
root = Path(sys.argv[1])
(root / ("ready_" + str(os.getpid()))).touch()
while not (root / "go").exists(): time.sleep(.005)
try:
    path = acquire_process_lock(root)
except RuntimeError:
    print("rejected", flush=True)
else:
    print("acquired", flush=True)
    time.sleep(1.0)
    release_process_lock(path)
'''
            procs = [subprocess.Popen([sys.executable, "-c", script, str(root)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(5)]
            deadline = time.monotonic() + 10
            while len(list(root.glob("ready_*"))) < 5 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(len(list(root.glob("ready_*"))), 5)
            (root / "go").touch()
            outputs = []
            for proc in procs:
                out, err = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, err)
                outputs.append(out)
            self.assertEqual(sum("acquired" in out for out in outputs), 1)
            self.assertEqual(sum("rejected" in out for out in outputs), 4)
            self.assertFalse((root / ".neo_autonomy.lock").exists())


class TestAuditPhase4ServerSecurity(unittest.TestCase):
    def test_preview_encoder_survives_frame_getter_exception(self) -> None:
        from server.video import PreviewEncoder

        calls = {"n": 0}

        def _flaky_getter():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient frame error")
            return (None, 0, 0.0)

        preview = PreviewEncoder(_flaky_getter, target_fps=30)
        preview.add_client()
        preview.start()
        try:
            time.sleep(0.12)
            self.assertTrue(preview._thread is not None and preview._thread.is_alive())
            self.assertGreaterEqual(calls["n"], 2)
        finally:
            preview.remove_client()
            preview.stop()

    def test_measure_scene_perf_reads_preview_key(self) -> None:
        from unittest.mock import patch
        from tools import measure_scene_perf

        fake_diag = json.dumps(
            {
                "system": {"proc_cpu_pct": 12.5, "proc_ram_mb": 140.0},
                "preview": {"encode_ms": 3.5, "preview_fps": 28.0, "clients": 1},
            }
        ).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return fake_diag

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            res = measure_scene_perf.poll_diag("http://127.0.0.1:8000", "neo_session=abc", 1, 0.0)
        self.assertEqual(res["encode_avg_ms"], 3.5)
        self.assertEqual(res["preview_fps_avg"], 28.0)
        self.assertEqual(res["clients_max"], 1)

    @unittest.skipUnless(HAS_WEB_DEPS and HAS_HTTPX, "fastapi/uvicorn/websockets/httpx required")
    def test_single_use_bootstrap_origin_and_nan_validation(self) -> None:
        from fastapi.testclient import TestClient
        from server.app import create_app

        port, token = 46782, generate_session_token()
        engine = _StubEngine()
        app = create_app(engine, port=port, session_token=token)
        with TestClient(app, base_url=f"http://127.0.0.1:{port}") as client:
            r1 = client.get(f"/?token={token}", follow_redirects=False)
            self.assertEqual(r1.status_code, 302)
            # Second bootstrap attempt with same token must fail (single-use)
            r2 = client.get(f"/?token={token}", follow_redirects=False)
            self.assertEqual(r2.status_code, 401)
            # Cross-origin POST must be rejected (403)
            r_orig = client.post(
                "/api/emergency_hover",
                headers={"Origin": "http://127.0.0.1:9999"},
                json={},
            )
            self.assertEqual(r_orig.status_code, 403)
            # Invalid Host must be rejected (403)
            r_host = client.get("/api/diag", headers={"Host": "evil.example.com"})
            self.assertEqual(r_host.status_code, 403)


if __name__ == "__main__":
    unittest.main()
