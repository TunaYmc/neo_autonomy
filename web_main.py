"""Web UI entry point: starts FlightEngine on main thread, uvicorn in background, Chrome --app."""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from typing import Optional
import webbrowser

import uvicorn

from config import AppConfig
from engine.flight_engine import FlightEngine
from engine.frame_source import AutoFallbackFrameSource, DirectStreamSource, WindowCaptureSource
from engine.process_lock import acquire_process_lock, release_process_lock
from server.app import MAX_WS_MSG_BYTES, create_app
from server.security import generate_session_token

_ACTIVE_ENGINE: Optional[FlightEngine] = None
_LOCK_PATH: Optional[Path] = None


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_chrome_or_edge() -> Optional[str]:
    if sys.platform == "win32":
        candidates = []
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if base:
                candidates.extend(
                    [
                        os.path.join(base, "Google", "Chrome", "Application", "chrome.exe"),
                        os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                    ]
                )
        try:
            import winreg  # type: ignore

            for exe_name in ("chrome.exe", "msedge.exe"):
                for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    try:
                        with winreg.OpenKey(
                            hive,
                            rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}",
                        ) as k:
                            val, _ = winreg.QueryValueEx(k, "")
                            if val:
                                candidates.append(val)
                    except OSError:
                        pass
        except Exception:
            pass
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    if sys.platform == "darwin":
        for p in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ):
            if os.path.isfile(p):
                return p
        return None

    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _wait_for_health(port: int, timeout_sec: float = 15.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.05)
    return False


def _launch_browser(url: str, profile_dir: Path, mode: str = "default") -> None:
    if mode == "app":
        exe = _find_chrome_or_edge()
        if exe:
            profile_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                exe,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--window-size=1380,820",
                "--no-first-run",
                "--disable-features=Translate",
            ]
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError as exc:
                print(f"[WEB] Tarayıcı başlatılamadı ({exc}), sistem varsayılan tarayıcısına düşülüyor.")
        else:
            print("[WEB] UYARI: Chrome/Edge bulunamadı — sistem varsayılan tarayıcısı açılıyor.")
    webbrowser.open(url, new=2)


def _global_excepthook(exc_type, exc_value, exc_tb) -> None:  # noqa: ANN001
    if _ACTIVE_ENGINE is not None:
        try:
            _ACTIVE_ENGINE.adb.release_touch(emergency=True)
        except Exception:
            pass
    sys.stderr.write("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    if _ACTIVE_ENGINE is not None:
        try:
            _ACTIVE_ENGINE.adb.release_touch(emergency=True)
        except Exception:
            pass
    tname = args.thread.name if args.thread is not None else "unknown"
    err_text = "".join(
        traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
    )
    sys.stderr.write(f"[WEB-THREAD-ERR] {tname}: {err_text}\n")


def _signal_handler(_signum, _frame) -> None:  # noqa: ANN001
    if _ACTIVE_ENGINE is not None:
        _ACTIVE_ENGINE._shutdown_requested = True
        _ACTIVE_ENGINE._stop_event.set()


def main(argv: Optional[list[str]] = None) -> int:
    global _ACTIVE_ENGINE, _LOCK_PATH
    parser = argparse.ArgumentParser(description="Neo Autonomy Web Kontrol Arayüzü")
    parser.add_argument(
        "--source",
        choices=("direct", "window"),
        default="direct",
        help="Video akış kaynağı: direct (PyAV H.264) veya window (pencere yakalama)",
    )
    parser.add_argument(
        "--browser",
        choices=("default", "app"),
        default="default",
        help="Tarayıcı açılış modu: default (sistem varsayılan tarayıcısı) veya app (Chrome/Edge uygulama penceresi)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Tarayıcıyı otomatik açma; yalnızca yerel URL'yi yazdır.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Yerel HTTP portu (0 = otomatik boş port).",
    )
    cli_args = parser.parse_args(argv)

    print("[WEB] Neo Autonomy Ground Control & 60 FPS Simulator başlatılıyor...")
    root_dir = Path(__file__).resolve().parent
    try:
        _LOCK_PATH = acquire_process_lock(root_dir)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    sys.excepthook = _global_excepthook
    threading.excepthook = _thread_excepthook
    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)
    _enable_windows_dpi_awareness()

    engine = None
    app = None
    server = None
    srv_thread = None
    try:
        if cli_args.port != 0 and not (1 <= cli_args.port <= 65535):
            print(f"[WEB-ERR] Geçersiz port: {cli_args.port}", file=sys.stderr)
            return 1
        port = cli_args.port if cli_args.port > 0 else _find_free_port()
        token = generate_session_token()
        cfg = AppConfig()
        if cli_args.source == "direct":
            engine = FlightEngine(cfg, load_models_async=True, start_workers=False)
            direct_src = DirectStreamSource(
                max_size=cfg.scrcpy_max_size,
                bitrate=cfg.scrcpy_bitrate,
                max_fps=cfg.scrcpy_max_fps,
                device_serial=cfg.adb_device_serial,
            )
            win_src = WindowCaptureSource(engine.scrcpy, engine.capture_worker)
            engine.frame_source = AutoFallbackFrameSource(direct_src, win_src)
            engine.inference_worker.start()
            engine.health_worker.start()
            engine.dualsense.start()
            engine.start_watchdog()
        else:
            engine = FlightEngine(cfg, load_models_async=True, start_workers=True)
        _ACTIVE_ENGINE = engine

        def _request_engine_shutdown() -> None:
            print("[WEB] Birincil tarayıcı sekmesi kapandı (2.5 sn içinde yeniden bağlanılmadı); güvenli kapanış başlatılıyor.")
            try:
                engine.adb.release_touch(emergency=True)
            except Exception:
                pass
            engine._shutdown_requested = True
            engine._stop_event.set()

        app = create_app(
            engine,
            port=port,
            session_token=token,
            controller_shutdown_grace_sec=2.5,
            on_server_shutdown_requested=_request_engine_shutdown,
        )
        uv_config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning", access_log=False, ws_max_size=MAX_WS_MSG_BYTES
        )
        server = uvicorn.Server(uv_config)
        srv_thread = threading.Thread(
            target=server.run, name="UvicornServerThread", daemon=True
        )
        srv_thread.start()

        if not _wait_for_health(port, timeout_sec=15.0):
            print(
                f"[WEB-ERR] Sunucu 127.0.0.1:{port} üzerinde 15 sn içinde hazır olmadı.",
                file=sys.stderr,
            )
            return 1

        launch_url = f"http://127.0.0.1:{port}/?token={token}"
        if not cli_args.no_browser:
            _launch_browser(launch_url, root_dir / ".web_profile", mode=cli_args.browser)
            print(
                f"[WEB] Arayüz hazır: http://127.0.0.1:{port}/ "
                "(Sekme kapatılırsa ~1.5 sn içinde otomatik HOVER devreye girer.)"
            )
        else:
            print(
                f"[WEB] Arayüz hazır: http://127.0.0.1:{port}/ "
                "(Tek seferlik açılış bağlantısı hazır; --no-browser modunda tarayıcı açılmadı.)"
            )

        # Main thread runs DualSense + control loop (SDL2 requirement)
        engine.run_loop()
        return 0
    finally:
        notify_shutdown = getattr(app.state, "notify_server_shutdown", None) if app is not None else None
        if callable(notify_shutdown):
            notify_shutdown()
            time.sleep(0.15)
        if server is not None:
            server.should_exit = True
        if engine is not None:
            engine.shutdown()
        if srv_thread is not None:
            srv_thread.join(timeout=2.0)
        release_process_lock(_LOCK_PATH)


if __name__ == "__main__":
    sys.exit(main())
