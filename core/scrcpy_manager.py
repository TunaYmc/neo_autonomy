"""Cross-platform (macOS Quartz + Windows user32) scrcpy capture & Demo Video reader."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import cv2
import mss
import numpy as np

if sys.platform == "darwin":
    try:
        import Quartz  # type: ignore
    except ImportError:
        Quartz = None
    try:
        import objc  # type: ignore
    except ImportError:
        objc = None
else:
    Quartz = None
    objc = None


@contextmanager
def _macos_autorelease_pool() -> Iterator[None]:
    """Drain PyObjC NSAutoreleasePool in worker threads so Quartz/CoreGraphics objects never leak."""
    if sys.platform == "darwin" and objc is not None and hasattr(objc, "autorelease_pool"):
        with objc.autorelease_pool():
            yield
    else:
        yield


def _win_no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


class _WIN32_BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
    ("biClrUsed", wintypes.DWORD),
    ("biClrImportant", wintypes.DWORD),
    ]


class _WIN32_PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


_WIN32_WNDENUMPROC = (
    ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    if sys.platform == "win32"
    else None
)
_WIN32_APIS_READY: bool = False


def _ensure_win32_apis():
    """Configure Win32 user32/gdi32/kernel32 ctypes signatures once per process."""
    global _WIN32_APIS_READY
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    if _WIN32_APIS_READY:
        return user32, gdi32, kernel32

    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    if _WIN32_WNDENUMPROC is not None:
        user32.EnumWindows.argtypes = [_WIN32_WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_WIN32_PROCESSENTRY32W),
    ]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_WIN32_PROCESSENTRY32W),
    ]
    kernel32.Process32NextW.restype = wintypes.BOOL

    _WIN32_APIS_READY = True
    return user32, gdi32, kernel32


def compute_client_bounds(
    client_left: int,
    client_top: int,
    client_right: int,
    client_bottom: int,
    screen_x: int,
    screen_y: int,
) -> Optional[Dict[str, int]]:
    """Compute mss capture dict from Windows GetClientRect + ClientToScreen."""
    width = client_right - client_left
    height = client_bottom - client_top
    if width <= 50 or height <= 50:
        return None
    return {
        "left": int(screen_x),
        "top": int(screen_y),
        "width": int(width),
        "height": int(height),
    }


class ScrcpyManager:
    """Manages live scrcpy window capture (macOS & Windows) and demo video/image."""

    _IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def __init__(
        self,
        window_title: str = "DJI_NEO_FEED",
        max_size: int = 1280,
        bitrate: str = "4M",
        max_fps: int = 60,
        bounds_cache_sec: float = 0.5,
        device_serial: Optional[str] = None,
        headless_mode: bool = False,
        stream_rotation_deg: int = 0,
    ) -> None:
        self.window_title = window_title
        self.max_size = max_size
        self.bitrate = bitrate
        self.max_fps = max(15, int(max_fps))
        self.bounds_cache_sec = max(0.0, float(bounds_cache_sec))
        self.device_serial: Optional[str] = device_serial.strip() if device_serial else None
        self.headless_mode: bool = bool(headless_mode)
        self.stream_rotation_deg: int = int(stream_rotation_deg) % 360

        self._scrcpy_proc: Optional[subprocess.Popen[bytes]] = None
        self._ffmpeg_proc: Optional[subprocess.Popen[bytes]] = None
        self._headless_sock: Optional[socket.socket] = None
        self._headless_fwd_port: Optional[int] = None
        self._headless_fifo_path: Optional[str] = None
        self._headless_pump_thread: Optional[threading.Thread] = None
        self._headless_thread: Optional[threading.Thread] = None
        self._headless_stop = threading.Event()
        self._headless_lock = threading.Lock()
        self._headless_latest_frame: Optional[np.ndarray] = None
        self._headless_latest_jpeg: Optional[bytes] = None
        self._headless_frame_seq: int = 0
        self._headless_stream_fps: float = 0.0
        self._headless_frame_ms: float = 0.0
        self._headless_prev_ts: float = 0.0
        self._sct: Optional[mss.mss] = None
        self._logged_step2: bool = False
        self._logged_step3: bool = False
        self._logged_err: bool = False
        self._logged_win_err: bool = False
        self._logged_mss_err: bool = False
        self._tried_minimal_fallback: bool = False
        self._last_hwnd: Optional[int] = None
        self._macos_window_id: Optional[int] = None
        self._borderless: bool = True
        self._diag_count: int = 0
        self._last_diag_ts: float = 0.0
        self._cached_bounds: Optional[Dict[str, int]] = None
        self._cached_bounds_ts: float = 0.0
        self._last_sig_check_ts: float = 0.0

        self._demo_mode: bool = False
        self.is_running: bool = False
        self.last_frame_is_stale: bool = False
        self.last_fresh_frame_ts: float = 0.0
        self.dropped_frames: int = 0
        self._last_frame_sig: Optional[np.ndarray] = None
        self._demo_cap: Optional[cv2.VideoCapture] = None
        self._demo_image: Optional[np.ndarray] = None
        self._demo_path: Optional[str] = None
        self._demo_fps: float = 30.0
        self._last_demo_frame_ts: float = 0.0
        self._last_demo_frame: Optional[np.ndarray] = None

    @staticmethod
    def is_scrcpy_installed() -> bool:
        return shutil.which("scrcpy") is not None

    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    @property
    def demo_path(self) -> Optional[str]:
        return self._demo_path

    def _spawn_scrcpy(self, cmd: list[str]) -> bool:
        if self._is_headless_linux():
            return self._spawn_headless_scrcpy_stream(cmd)
        try:
            # Strip SDL_VIDEODRIVER=dummy (set for pygame in dualsense_guard) so scrcpy
            # creates a real OS window instead of rendering to SDL's dummy/offscreen driver.
            env = os.environ.copy()
            env.pop("SDL_VIDEODRIVER", None)
            env.pop("SDL_RENDER_DRIVER", None)
            # Do NOT pass CREATE_NO_WINDOW to scrcpy itself: on Windows it can interfere with SDL/GUI
            self._scrcpy_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            self.is_running = True
            print(f"[SCRCPY-STEP 1] Surec baslatildi (PID: {self._scrcpy_proc.pid})")
            threading.Thread(
                target=self._drain_pipe,
                args=(self._scrcpy_proc.stderr, "[SCRCPY-ERR]"),
                daemon=True,
            ).start()
            threading.Thread(
                target=self._drain_pipe,
                args=(self._scrcpy_proc.stdout, "[SCRCPY-OUT]"),
                daemon=True,
            ).start()
            return True
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            print(f"[SCRCPY-ERR] Baslatma hatasi: {exc}")
            self._scrcpy_proc = None
            self.is_running = False
            return False

    @staticmethod
    def _drain_pipe(pipe, prefix: str) -> None:
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    print(f"{prefix} {line}")
        except Exception:
            pass

    def _is_headless_linux(self) -> bool:
        return sys.platform.startswith("linux") and (
            self.headless_mode
            or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
        )

    @staticmethod
    def build_ffmpeg_headless_cmd(
        ffmpeg_exe: str,
        rotation_deg: int = 0,
        input_format: str = "matroska",
        input_path: str = "pipe:0",
    ) -> list[str]:
        """Build low-latency ffmpeg MJPEG pipe command with optional transpose rotation."""
        cmd = [
            ffmpeg_exe,
            "-loglevel",
            "warning",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-threads",
            "1",
            "-probesize",
            "32768",
            "-analyzeduration",
            "100000",
            "-f",
            input_format,
            "-i",
            input_path,
        ]
        rot = int(rotation_deg) % 360
        if rot == 90:
            cmd.extend(["-vf", "transpose=1"])
        elif rot == 180:
            cmd.extend(["-vf", "transpose=1,transpose=1"])
        elif rot == 270:
            cmd.extend(["-vf", "transpose=2"])
        cmd.extend(
            [
                "-flush_packets",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "5",
                "-",
            ]
        )
        return cmd

    def set_stream_rotation(self, rotation_deg: int, restart_if_running: bool = True) -> int:
        """Set stream rotation (0/90/180/270) and restart headless ffmpeg/scrcpy if active."""
        deg = (int(rotation_deg) // 90 * 90) % 360
        if deg == self.stream_rotation_deg:
            return deg
        self.stream_rotation_deg = deg
        if restart_if_running and self._is_headless_linux() and self.is_running and not self._demo_mode:
            self.stop_live_scrcpy()
            self.start_live_scrcpy()
        return deg

    def rotate_stream_90(self) -> int:
        return self.set_stream_rotation((self.stream_rotation_deg + 90) % 360)

    def get_latest_raw_jpeg(self) -> Optional[bytes]:
        """Return latest MJPEG bytes directly without re-encoding."""
        with self._headless_lock:
            return self._headless_latest_jpeg

    def _wake_device_screen(self) -> None:
        """Nudge Android display awake so MediaCodec emits an immediate keyframe."""
        adb_exe = shutil.which("adb")
        if adb_exe is None:
            return
        cmd = [adb_exe]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        cmd.extend(["shell", "input", "keyevent", "224"])
        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    @staticmethod
    def _parse_bitrate_bps(bitrate: str) -> int:
        s = str(bitrate).strip().upper()
        try:
            if s.endswith("M"):
                return int(float(s[:-1]) * 1_000_000)
            if s.endswith("K"):
                return int(float(s[:-1]) * 1_000)
            return int(float(s))
        except ValueError:
            return 4_000_000

    def _spawn_headless_raw_h264_stream(self) -> bool:
        """Stream raw Annex-B H.264 directly from scrcpy-server TCP socket into ffmpeg (no MKV buffering)."""
        from core.adb_bridge import ADBBridge

        adb_exe = shutil.which("adb")
        ffmpeg_exe = shutil.which("ffmpeg")
        found = ADBBridge._find_scrcpy_server_and_version()
        if adb_exe is None or ffmpeg_exe is None or found is None:
            return False

        server_path, version = found
        adb_prefix = [adb_exe, "-s", self.device_serial] if self.device_serial else [adb_exe]
        try:
            self._headless_stop.clear()
            with self._headless_lock:
                self._headless_latest_frame = None
                self._headless_latest_jpeg = None
            self._wake_device_screen()

            push_res = subprocess.run(
                [*adb_prefix, "push", server_path, "/data/local/tmp/scrcpy-video-server.jar"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if push_res.returncode != 0:
                return False

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tmp_s:
                tmp_s.bind(("127.0.0.1", 0))
                port = int(tmp_s.getsockname()[1])

            scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
            fwd_res = subprocess.run(
                [*adb_prefix, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if fwd_res.returncode != 0:
                return False
            self._headless_fwd_port = port

            eff_max = min(int(self.max_size), 768)
            eff_fps = min(int(self.max_fps), 30)
            bps = self._parse_bitrate_bps(self.bitrate)
            srv_cmd = [
                *adb_prefix,
                "shell",
                "CLASSPATH=/data/local/tmp/scrcpy-video-server.jar",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                version,
                f"scid={scid}",
                "log_level=warn",
                "video=true",
                "audio=false",
                "control=false",
                "video_codec=h264",
                "video_codec_options=i-frame-interval=1,repeat-previous-frame-after:long=100000",
                f"max_size={eff_max}",
                f"max_fps={eff_fps}",
                f"video_bit_rate={bps}",
                "tunnel_forward=true",
                "send_device_meta=false",
                "send_frame_meta=false",
                "send_dummy_byte=false",
                "cleanup=false",
            ]
            self._scrcpy_proc = subprocess.Popen(
                srv_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            threading.Thread(
                target=self._drain_pipe,
                args=(self._scrcpy_proc.stderr, "[SCRCPY-VID-ERR]"),
                daemon=True,
            ).start()

            sock: Optional[socket.socket] = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if self._scrcpy_proc.poll() is not None:
                    break
                try:
                    cand = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                    peek = cand.recv(4, socket.MSG_PEEK)
                    if peek:
                        cand.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        cand.settimeout(1.0)
                        sock = cand
                        break
                    cand.close()
                except OSError:
                    time.sleep(0.05)

            if sock is None:
                self.stop_live_scrcpy()
                return False

            self._headless_sock = sock
            ff_cmd = self.build_ffmpeg_headless_cmd(
                ffmpeg_exe, self.stream_rotation_deg, input_format="h264"
            )
            self._ffmpeg_proc = subprocess.Popen(
                ff_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.is_running = True
            print(f"[SCRCPY-HEADLESS] Raw H264 akisi baslatildi (port={port}, max_size={eff_max})")
            threading.Thread(
                target=self._drain_pipe,
                args=(self._ffmpeg_proc.stderr, "[FFMPEG-ERR]"),
                daemon=True,
            ).start()
            self._headless_pump_thread = threading.Thread(
                target=self._pump_h264_sock_to_ffmpeg,
                args=(sock, self._ffmpeg_proc, False),
                name="ScrcpyH264Pump",
                daemon=True,
            )
            self._headless_pump_thread.start()
            self._headless_thread = threading.Thread(
                target=self._read_headless_mjpeg_loop,
                name="ScrcpyHeadlessReader",
                daemon=True,
            )
            self._headless_thread.start()
            return True
        except Exception as exc:
            print(f"[SCRCPY-HEADLESS-ERR] Raw H264 baslatma hatasi: {exc}")
            self.stop_live_scrcpy()
            return False

    def _recv_exact(self, sock: socket.socket, size: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < size and not self._headless_stop.is_set():
            try:
                chunk = sock.recv(size - len(buf))
                if not chunk:
                    return None
                buf.extend(chunk)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return None
        return bytes(buf) if len(buf) == size else None

    def _pump_h264_sock_to_ffmpeg(
        self, sock: socket.socket, ff_proc: subprocess.Popen[bytes], framed: bool = False
    ) -> None:
        if ff_proc.stdin is None:
            return
        if framed:
            pkt_count = 0
            try:
                codec_hdr = self._recv_exact(sock, 12)
                if codec_hdr is None:
                    print("[SCRCPY-HEADLESS-ERR] Codec meta basligi alinamadi")
                    return
                while not self._headless_stop.is_set():
                    frame_hdr = self._recv_exact(sock, 12)
                    if frame_hdr is None:
                        if not self._headless_stop.is_set():
                            print(f"[SCRCPY-HEADLESS-ERR] H264 soketi kapandi (paket={pkt_count})")
                        break
                    pts_flags, pkt_size = struct.unpack(">QI", frame_hdr)
                    if pkt_size == 0 or pkt_size > 16_000_000:
                        print(f"[SCRCPY-HEADLESS-ERR] Gecersiz paket boyutu: {pkt_size}")
                        break
                    payload = self._recv_exact(sock, pkt_size)
                    if payload is None:
                        if not self._headless_stop.is_set():
                            print(f"[SCRCPY-HEADLESS-ERR] H264 paket govdesi kesildi (paket={pkt_count})")
                        break
                    is_config = bool(pts_flags & (1 << 63))
                    if is_config:
                        ff_proc.stdin.write(payload)
                    else:
                        # Append H.264 AUD so ffmpeg h264_parser flushes the frame immediately.
                        ff_proc.stdin.write(payload + b"\x00\x00\x00\x01\x09\xf0")
                        pkt_count += 1
                    ff_proc.stdin.flush()
            except OSError as exc:
                if not self._headless_stop.is_set():
                    print(f"[SCRCPY-HEADLESS-ERR] ffmpeg stdin yazma hatasi: {exc}")
            finally:
                try:
                    ff_proc.stdin.close()
                except Exception:
                    pass
            return

        synced = False
        sync_buf = bytearray()
        total_bytes = 0
        chunk_count = 0
        while not self._headless_stop.is_set():
            try:
                data = sock.recv(16384)
                if not data:
                    if not self._headless_stop.is_set():
                        print(f"[SCRCPY-HEADLESS-ERR] Raw H264 soketi kapandi (chunks={chunk_count}, bytes={total_bytes})")
                    break
                chunk_count += 1
                total_bytes += len(data)
                if chunk_count == 50:
                    print(f"[SCRCPY-HEADLESS] H264 akisi aktif (chunks={chunk_count}, bytes={total_bytes})")
                if not synced:
                    sync_buf.extend(data)
                    if len(sync_buf) < 12:
                        continue
                    for tag in (b"h264", b"h265", b"av01"):
                        h_idx = sync_buf.find(tag)
                        if 0 <= h_idx <= 4:
                            if len(sync_buf) < h_idx + 12:
                                h_idx = -2
                            else:
                                del sync_buf[: h_idx + 12]
                            break
                    else:
                        h_idx = -1
                    if h_idx == -2:
                        continue
                    idx4 = sync_buf.find(b"\x00\x00\x00\x01")
                    idx3 = sync_buf.find(b"\x00\x00\x01")
                    cands = [i for i in (idx4, idx3) if i >= 0]
                    if not cands:
                        if len(sync_buf) > 65536:
                            del sync_buf[:-4]
                        continue
                    idx = min(cands)
                    synced = True
                    payload = bytes(sync_buf[idx:])
                    print(f"[SCRCPY-HEADLESS] H264 sync ok (offset={idx}, head={payload[:16].hex()})")
                    sync_buf.clear()
                    ff_proc.stdin.write(payload)
                    ff_proc.stdin.flush()
                else:
                    ff_proc.stdin.write(data)
                    ff_proc.stdin.flush()
            except (TimeoutError, socket.timeout):
                continue
            except OSError as exc:
                if not self._headless_stop.is_set():
                    print(f"[SCRCPY-HEADLESS-ERR] Raw H264 akis hatasi: {exc} (chunks={chunk_count}, bytes={total_bytes})")
                break
        try:
            ff_proc.stdin.close()
        except Exception:
            pass

    def _spawn_headless_scrcpy_stream(self, cmd: list[str]) -> bool:
        """Fallback: run scrcpy --no-window -> named FIFO -> ffmpeg (no stdout log corruption)."""
        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
        fifo_path = os.path.join(
            tempfile.gettempdir(), f"neo_scrcpy_{os.getpid()}_{random.randint(100, 999)}.mkv"
        )
        try:
            if os.path.exists(fifo_path):
                os.unlink(fifo_path)
            os.mkfifo(fifo_path)
            self._headless_fifo_path = fifo_path
            fifo_cmd = [
                f"--record={fifo_path}" if a == "--record=-" else a for a in cmd
            ]
        except Exception:
            fifo_path = ""
            fifo_cmd = cmd

        try:
            self._headless_stop.clear()
            with self._headless_lock:
                self._headless_latest_frame = None
                self._headless_latest_jpeg = None
            self._wake_device_screen()
            if fifo_path:
                self._scrcpy_proc = subprocess.Popen(
                    fifo_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                ff_cmd = self.build_ffmpeg_headless_cmd(
                    ffmpeg_exe, self.stream_rotation_deg, input_path=fifo_path
                )
                self._ffmpeg_proc = subprocess.Popen(
                    ff_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            else:
                self._scrcpy_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                ff_cmd = self.build_ffmpeg_headless_cmd(ffmpeg_exe, self.stream_rotation_deg)
                self._ffmpeg_proc = subprocess.Popen(
                    ff_cmd,
                    stdin=self._scrcpy_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if self._scrcpy_proc.stdout is not None:
                    self._scrcpy_proc.stdout.close()
            self.is_running = True
            print(f"[SCRCPY-HEADLESS] Arka plan akisi baslatildi (PID: {self._scrcpy_proc.pid})")
            threading.Thread(
                target=self._drain_pipe,
                args=(self._scrcpy_proc.stderr, "[SCRCPY-ERR]"),
                daemon=True,
            ).start()
            threading.Thread(
                target=self._drain_pipe,
                args=(self._ffmpeg_proc.stderr, "[FFMPEG-ERR]"),
                daemon=True,
            ).start()
            self._headless_thread = threading.Thread(
                target=self._read_headless_mjpeg_loop,
                name="ScrcpyHeadlessReader",
                daemon=True,
            )
            self._headless_thread.start()
            return True
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            print(f"[SCRCPY-HEADLESS-ERR] Baslatma hatasi: {exc}")
            self.stop_live_scrcpy()
            return False

    def _read_headless_mjpeg_loop(self) -> None:
        proc = self._ffmpeg_proc
        if proc is None or proc.stdout is None:
            return
        fd = proc.stdout.fileno()
        buf = bytearray()
        while not self._headless_stop.is_set():
            try:
                chunk = os.read(fd, 16384)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            # Drain to the latest complete JPEG in buf so queued frames never add latency.
            latest_jpg: Optional[bytes] = None
            while True:
                start = buf.find(b"\xff\xd8")
                if start < 0:
                    if len(buf) > 1048576:
                        buf.clear()
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end < 0:
                    if start > 0:
                        del buf[:start]
                    break
                latest_jpg = bytes(buf[start : end + 2])
                del buf[: end + 2]
            if latest_jpg is not None:
                arr = np.frombuffer(latest_jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None and frame.size > 0:
                    now_ts = time.monotonic()
                    with self._headless_lock:
                        self._headless_latest_frame = frame
                        self._headless_latest_jpeg = latest_jpg
                        self._headless_frame_seq += 1
                        if self._headless_prev_ts > 0.0:
                            dt_ms = (now_ts - self._headless_prev_ts) * 1000.0
                            if 1.0 <= dt_ms <= 2000.0:
                                inst_fps = 1000.0 / dt_ms
                                self._headless_frame_ms = (
                                    dt_ms if self._headless_frame_ms == 0.0 else (0.8 * self._headless_frame_ms + 0.2 * dt_ms)
                                )
                                self._headless_stream_fps = (
                                    inst_fps if self._headless_stream_fps == 0.0 else (0.8 * self._headless_stream_fps + 0.2 * inst_fps)
                                )
                        self._headless_prev_ts = now_ts
                    self.last_fresh_frame_ts = now_ts
                    self.last_frame_is_stale = False
                    if not self._logged_step3:
                        self._logged_step3 = True
                        print(f"[SCRCPY-STEP 3] Ilk headless kare alindi: {frame.shape[1]}x{frame.shape[0]}")
                    elif self._headless_frame_seq in (2, 30):
                        print(
                            f"[SCRCPY-HEADLESS] Kare akisi aktif (seq={self._headless_frame_seq}, "
                            f"fps={self._headless_stream_fps:.1f}, ms={self._headless_frame_ms:.1f})"
                        )

    def start_live_scrcpy(self, minimal: bool = False) -> bool:
        """Launch `scrcpy` subprocess with fixed window title and borderless bounds."""
        self.stop_demo_video()
        if self._scrcpy_proc is not None and self._scrcpy_proc.poll() is None:
            return True

        self._logged_step2 = False
        self._logged_step3 = False
        self._logged_err = False
        self._last_hwnd = None
        self._macos_window_id = None
        self._borderless = not minimal
        if not minimal:
            self._tried_minimal_fallback = False
        self._diag_count = 0
        self._last_diag_ts = time.monotonic()

        exe = shutil.which("scrcpy") or "scrcpy"
        if minimal and self._is_headless_linux():
            eff_max = min(int(self.max_size), 768)
            cmd = [
                exe,
                "--no-window",
                "--no-audio",
                f"--max-size={eff_max}",
                f"--max-fps={self.max_fps}",
                "--record=-",
                "--record-format=mkv",
            ]
            if self.device_serial:
                cmd.extend(["--serial", self.device_serial])
            return self._spawn_scrcpy(cmd)
        if minimal:
            cmd = [
                exe,
                "--window-title",
                self.window_title,
                "--max-size",
                str(self.max_size),
            ]
        elif sys.platform == "darwin":
            cmd = [
                exe,
                f"--window-title={self.window_title}",
                "--max-size=1600",
                f"--video-bit-rate={self.bitrate}",
                f"--max-fps={self.max_fps}",
                "--no-audio",
                "--window-borderless",
                "--window-width=1280",
                "--window-height=576",
            ]
        elif self._is_headless_linux():
            if not minimal and self._spawn_headless_raw_h264_stream():
                return True
            eff_max = min(int(self.max_size), 768)
            cmd = [
                exe,
                "--no-window",
                "--no-audio",
                "--video-codec=h264",
                f"--max-size={eff_max}",
                f"--max-fps={min(int(self.max_fps), 30)}",
                f"--video-bit-rate={self.bitrate}",
                "--record=-",
                "--record-format=mkv",
            ]
            if self.device_serial:
                cmd.extend(["--serial", self.device_serial])
            return self._spawn_scrcpy(cmd)
        else:
            cmd = [
                exe,
                f"--window-title={self.window_title}",
                f"--max-size={self.max_size}",
                f"--max-fps={self.max_fps}",
                "--no-audio",
                "--window-borderless",
                "--window-x=0",
                "--window-y=0",
                "--window-width=1280",
                "--window-height=576",
            ]
        if self.device_serial:
            cmd.extend(["--serial", self.device_serial])
        return self._spawn_scrcpy(cmd)

    def stop_live_scrcpy(self) -> None:
        self._cached_bounds = None
        self._cached_bounds_ts = 0.0
        self.is_running = False
        self._headless_stop.set()
        if self._headless_sock is not None:
            try:
                self._headless_sock.close()
            except OSError:
                pass
            self._headless_sock = None
        if self._headless_fwd_port is not None:
            adb_exe = shutil.which("adb")
            if adb_exe is not None:
                adb_prefix = [adb_exe, "-s", self.device_serial] if self.device_serial else [adb_exe]
                try:
                    subprocess.run(
                        [*adb_prefix, "forward", "--remove", f"tcp:{self._headless_fwd_port}"],
                        capture_output=True,
                        timeout=1.5,
                        check=False,
                    )
                except Exception:
                    pass
            self._headless_fwd_port = None
        if self._headless_pump_thread is not None:
            self._headless_pump_thread.join(timeout=1.0)
            self._headless_pump_thread = None
        if self._headless_fifo_path is not None:
            try:
                if os.path.exists(self._headless_fifo_path):
                    os.unlink(self._headless_fifo_path)
            except OSError:
                pass
            self._headless_fifo_path = None
        if self._ffmpeg_proc is not None:
            try:
                self._ffmpeg_proc.terminate()
                self._ffmpeg_proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                self._ffmpeg_proc.kill()
            finally:
                self._ffmpeg_proc = None
        if self._headless_thread is not None:
            self._headless_thread.join(timeout=1.0)
            self._headless_thread = None
        with self._headless_lock:
            self._headless_latest_frame = None
            self._headless_latest_jpeg = None
            self._headless_frame_seq = 0
            self._headless_prev_ts = 0.0
            self._headless_frame_ms = 0.0
            self._headless_stream_fps = 0.0
        if self._scrcpy_proc is not None:
            try:
                self._scrcpy_proc.terminate()
                self._scrcpy_proc.wait(timeout=1.5)
            except (OSError, subprocess.SubprocessError):
                self._scrcpy_proc.kill()
            finally:
                self._scrcpy_proc = None

    def start_demo_video(self, video_path: str) -> bool:
        """Open a demo video (.mp4/.mov/.avi) or static image (.png/.jpg/.webp/.bmp)."""
        self.stop_live_scrcpy()
        self.stop_demo_video()

        if Path(video_path).suffix.lower() in self._IMAGE_EXTENSIONS:
            try:
                raw_bytes = np.fromfile(video_path, dtype=np.uint8)
                img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            except Exception:
                img = None
            if img is None:
                return False
            self._demo_image = img
            self._demo_path = video_path
            self._demo_mode = True
            self.is_running = True
            self.last_frame_is_stale = False
            return True

        # Use FFmpeg backend on Windows to avoid Media Foundation COM/handle leaks
        if sys.platform == "win32":
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        self._demo_fps = fps if fps and fps > 1.0 else 30.0
        self._demo_cap = cap
        self._demo_path = video_path
        self._demo_mode = True
        self.is_running = True
        self._last_demo_frame_ts = 0.0
        return True

    def stop_demo_video(self) -> None:
        self._demo_mode = False
        self.is_running = False
        self._demo_path = None
        self._demo_image = None
        self._last_demo_frame = None
        if self._demo_cap is not None:
            self._demo_cap.release()
            self._demo_cap = None

    # ------------------------------------------------------------------
    # Platform Window Bounds Lookup
    # ------------------------------------------------------------------
    def find_scrcpy_window_bounds(self) -> Optional[Dict[str, int]]:
        now = time.monotonic()
        if (
            self._cached_bounds is not None
            and self.bounds_cache_sec > 0.0
            and (now - self._cached_bounds_ts) < self.bounds_cache_sec
            and self._scrcpy_proc is not None
            and self._scrcpy_proc.poll() is None
        ):
            return self._cached_bounds

        bounds: Optional[Dict[str, int]] = None
        if sys.platform == "darwin":
            bounds = self._find_bounds_macos()
        elif sys.platform == "win32":
            bounds = self._find_bounds_windows()

        if bounds is not None:
            self._cached_bounds = bounds
            self._cached_bounds_ts = now
        else:
            self._cached_bounds = None
            self._cached_bounds_ts = 0.0
        return bounds

    def _find_bounds_macos(self) -> Optional[Dict[str, int]]:
        if self._scrcpy_proc is None:
            return None
        if self._scrcpy_proc.poll() is not None:
            if not self._tried_minimal_fallback:
                self._tried_minimal_fallback = True
                print("[SCRCPY-FALLBACK] Minimal argumanlarla yeniden deneniyor...")
                self.start_live_scrcpy(minimal=True)
                return None
            if not self._logged_err:
                self._logged_err = True
                print(f"[SCRCPY-ERR] scrcpy sureci kapandi (kod: {self._scrcpy_proc.returncode})")
            return None
        if Quartz is None:
            return None
        with _macos_autorelease_pool():
            window_list = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly,
                Quartz.kCGNullWindowID,
            )
            if not window_list:
                return None

            for win in window_list:
                name = win.get("kCGWindowName", "") or ""
                owner = win.get("kCGWindowOwnerName", "") or ""
                if self.window_title in name or owner.lower() == "scrcpy":
                    bounds = win.get("kCGWindowBounds")
                    if not bounds:
                        continue
                    left = int(bounds.get("X", 0))
                    top = int(bounds.get("Y", 0))
                    width = int(bounds.get("Width", 0))
                    height = int(bounds.get("Height", 0))
                    if width > 50 and height > 80:
                        # Trim 28 pt titlebar only when bordered (minimal fallback); 0 pt when borderless
                        titlebar_pt = 0 if self._borderless else 28
                        wid = win.get("kCGWindowNumber")
                        self._macos_window_id = int(wid) if wid is not None else None
                        if not self._logged_step2:
                            self._logged_step2 = True
                            print(f"[SCRCPY-STEP 2] Pencere bulundu (macOS: {width}x{height - titlebar_pt})")
                        return {
                            "left": left,
                            "top": top + titlebar_pt,
                            "width": width,
                            "height": height - titlebar_pt,
                        }
            return None

    def _capture_window_macos(self, window_id: int) -> Optional[np.ndarray]:
        """Capture scrcpy window via Quartz CGWindowListCreateImage inside an autorelease pool."""
        if Quartz is None or window_id <= 0:
            return None
        with _macos_autorelease_pool():
            img_ref = None
            provider = None
            raw_data = None
            buf = None
            arr = None
            bgra = None
            try:
                image_opts = Quartz.kCGWindowImageBoundsIgnoreFraming | int(
                    getattr(Quartz, "kCGWindowImageNominalResolution", 0)
                )
                img_ref = Quartz.CGWindowListCreateImage(
                    Quartz.CGRectNull,
                    Quartz.kCGWindowListOptionIncludingWindow,
                    window_id,
                    image_opts,
                )
                if img_ref is None:
                    return None
                w = int(Quartz.CGImageGetWidth(img_ref))
                h = int(Quartz.CGImageGetHeight(img_ref))
                bpr = int(Quartz.CGImageGetBytesPerRow(img_ref))
                if w <= 0 or h <= 0 or bpr < w * 4:
                    return None
                provider = Quartz.CGImageGetDataProvider(img_ref)
                raw_data = Quartz.CGDataProviderCopyData(provider)
                buf = memoryview(raw_data)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, bpr // 4, 4))
                bgra = arr[:, :w, :]
                bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                if not self._borderless and h > 28:
                    bgr = bgr[28:, :, :]
                return bgr if bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr)
            except Exception:
                return None
            finally:
                del bgra, arr, buf, raw_data, provider, img_ref

    def _find_bounds_windows(self) -> Optional[Dict[str, int]]:
        """Locate scrcpy HWND via FindWindowW fast-path, then EnumWindows by scrcpy* exe/PID/title."""
        if self._scrcpy_proc is None:
            return None

        if self._scrcpy_proc.poll() is not None:
            if not self._tried_minimal_fallback:
                self._tried_minimal_fallback = True
                print("[SCRCPY-FALLBACK] Minimal argumanlarla yeniden deneniyor...")
                self.start_live_scrcpy(minimal=True)
                return None
            if not self._logged_err:
                self._logged_err = True
                print(f"[SCRCPY-ERR] scrcpy sureci kapandi (kod: {self._scrcpy_proc.returncode})")
            return None

        try:
            user32, _, kernel32 = _ensure_win32_apis()
            WNDENUMPROC = _WIN32_WNDENUMPROC or ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
            )

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            img_buf = ctypes.create_unicode_buffer(512)

            def _get_proc_basename(pid: int) -> str:
                h_proc = kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, pid
                )
                if not h_proc:
                    return ""
                try:
                    size = wintypes.DWORD(512)
                    if kernel32.QueryFullProcessImageNameW(
                        h_proc, 0, img_buf, ctypes.byref(size)
                    ):
                        return os.path.basename(img_buf.value).lower()
                finally:
                    kernel32.CloseHandle(h_proc)
                return ""

            def _collect_scrcpy_pids(root_pid: int) -> Tuple[set[int], Dict[int, str]]:
                """Return root_pid plus any scrcpy* PIDs via Toolhelp32 (avoids recycled PPID false matches)."""
                pids: set[int] = {root_pid} if root_pid > 0 else set()
                exe_map: Dict[int, str] = {}
                TH32CS_SNAPPROCESS = 0x00000002
                snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
                INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
                if not snap or snap == INVALID_HANDLE_VALUE:
                    return pids, exe_map
                try:
                    pe = _WIN32_PROCESSENTRY32W()
                    pe.dwSize = ctypes.sizeof(_WIN32_PROCESSENTRY32W)
                    if kernel32.Process32FirstW(snap, ctypes.byref(pe)):
                        while True:
                            p = int(pe.th32ProcessID)
                            exe_name = (pe.szExeFile or "").lower()
                            exe_map[p] = exe_name
                            if exe_name.startswith("scrcpy"):
                                pids.add(p)
                            if not kernel32.Process32NextW(snap, ctypes.byref(pe)):
                                break
                finally:
                    kernel32.CloseHandle(snap)
                return pids, exe_map

            # 1. Fast-path: direct FindWindowW by exact window title (must be visible)
            hwnd = user32.FindWindowW(None, self.window_title)
            if hwnd and not user32.IsWindowVisible(hwnd):
                hwnd = None

            # 2. Fallback: EnumWindows for visible scrcpy* / target PID / title,
            #    then visible large (>=200x200) SDL* window (excluding own Python PID)
            enum_visited = 0
            diag_candidates: list[str] = []
            diag_large_windows: list[str] = []
            matched_info = ""
            scrcpy_pids: set[int] = set()
            exe_map: Dict[int, str] = {}
            if not hwnd:
                target_pid = self._scrcpy_proc.pid if self._scrcpy_proc is not None else -1
                own_pid = os.getpid()
                scrcpy_pids, exe_map = _collect_scrcpy_pids(target_pid)
                found_hwnd: Optional[int] = None
                sdl_fallback_hwnd: Optional[int] = None
                sdl_fallback_info = ""
                title_buf = ctypes.create_unicode_buffer(256)
                class_buf = ctypes.create_unicode_buffer(128)

                def _enum_cb(hwnd_val, _lparam):
                    nonlocal found_hwnd, sdl_fallback_hwnd, sdl_fallback_info, matched_info, enum_visited
                    enum_visited += 1
                    try:
                        if not user32.IsWindowVisible(hwnd_val):
                            return True
                        pid_c = wintypes.DWORD(0)
                        user32.GetWindowThreadProcessId(hwnd_val, ctypes.byref(pid_c))
                        pid = int(pid_c.value)
                        if pid == 0 or pid == own_pid:
                            return True
                        user32.GetWindowTextW(hwnd_val, title_buf, 256)
                        user32.GetClassNameW(hwnd_val, class_buf, 128)
                        win_title = title_buf.value or ""
                        cls_name = class_buf.value or ""
                        proc_name = exe_map.get(pid) or _get_proc_basename(pid)
                        is_scrcpy_match = (
                            pid in scrcpy_pids
                            or proc_name.startswith("scrcpy")
                            or (self.window_title in win_title)
                        )
                        is_sdl_cls = cls_name.startswith("SDL")
                        r = wintypes.RECT()
                        ok_rect = bool(user32.GetClientRect(hwnd_val, ctypes.byref(r)))
                        cw = (r.right - r.left) if ok_rect else 0
                        ch = (r.bottom - r.top) if ok_rect else 0
                        if is_scrcpy_match or is_sdl_cls:
                            if user32.IsIconic(hwnd_val):
                                user32.ShowWindow(hwnd_val, 4)  # SW_SHOWNOACTIVATE
                                ok_rect = bool(user32.GetClientRect(hwnd_val, ctypes.byref(r)))
                                cw = (r.right - r.left) if ok_rect else 0
                                ch = (r.bottom - r.top) if ok_rect else 0
                            info = (
                                f"hwnd={hwnd_val} pid={pid} exe={proc_name or '?'} "
                                f"cls={cls_name or '?'} title={win_title!r} "
                                f"rect={cw}x{ch} vis=True"
                            )
                            diag_candidates.append(info)
                            if is_scrcpy_match and ok_rect and cw > 50 and ch > 50:
                                found_hwnd = int(hwnd_val)
                                matched_info = info
                                return False
                            if (
                                is_sdl_cls
                                and sdl_fallback_hwnd is None
                                and ok_rect
                                and cw >= 200
                                and ch >= 200
                            ):
                                sdl_fallback_hwnd = int(hwnd_val)
                                sdl_fallback_info = info
                        elif ok_rect and cw > 100 and ch > 100 and len(diag_large_windows) < 12:
                            diag_large_windows.append(
                                f"hwnd={hwnd_val} pid={pid} exe={proc_name or '?'} "
                                f"cls={cls_name or '?'} title={win_title!r} rect={cw}x{ch}"
                            )
                    except Exception as cb_exc:
                        if not self._logged_win_err:
                            self._logged_win_err = True
                            print(f"[SCRCPY-WIN-ERR] enum_cb: {cb_exc}")
                    return True

                cb_ref = WNDENUMPROC(_enum_cb)
                user32.EnumWindows(cb_ref, 0)
                if found_hwnd:
                    hwnd = found_hwnd
                elif sdl_fallback_hwnd:
                    hwnd = sdl_fallback_hwnd
                    matched_info = sdl_fallback_info

            if not hwnd:
                now_mono = time.monotonic()
                if self._diag_count < 3 and (now_mono - self._last_diag_ts) >= 3.0:
                    self._diag_count += 1
                    self._last_diag_ts = now_mono
                    tpid = self._scrcpy_proc.pid if self._scrcpy_proc is not None else None
                    tpoll = self._scrcpy_proc.poll() if self._scrcpy_proc is not None else None
                    texe = exe_map.get(tpid, "?") if tpid else "?"
                    cand_str = "; ".join(diag_candidates[:5]) if diag_candidates else "none"
                    large_str = "; ".join(diag_large_windows) if diag_large_windows else "none"
                    print(
                        f"[SCRCPY-DIAG] target_pid={tpid}({texe}) scrcpy_pids={sorted(scrcpy_pids)} "
                        f"poll={tpoll} visited={enum_visited} candidates=[{cand_str}] "
                        f"large=[{large_str}]"
                    )
                return None

            if not self._logged_step2:
                self._logged_step2 = True
                extra = f" ({matched_info})" if matched_info else ""
                print(f"[SCRCPY-STEP 2] Pencere bulundu (HWND: {hwnd}){extra}")

            # Keep window visible on-screen (so DWM keeps rendering) behind main app
            if self._last_hwnd != hwnd:
                self._last_hwnd = hwnd
                HWND_BOTTOM = wintypes.HWND(1)
                SWP_NOSIZE = 0x0001
                SWP_NOMOVE = 0x0002
                SWP_NOACTIVATE = 0x0010
                SWP_SHOWWINDOW = 0x0040
                user32.SetWindowPos(
                    hwnd,
                    HWND_BOTTOM,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                )

            rect = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return None

            pt = wintypes.POINT(0, 0)
            if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                return None

            return compute_client_bounds(
                rect.left, rect.top, rect.right, rect.bottom, pt.x, pt.y
            )
        except Exception as exc:
            if not self._logged_win_err:
                self._logged_win_err = True
                print(f"[SCRCPY-WIN-ERR] {exc}")
            return None

    # ------------------------------------------------------------------
    # Frame Acquisition
    # ------------------------------------------------------------------
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._demo_mode:
            return self._read_demo_frame()
        return self._read_scrcpy_frame()

    def _read_demo_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_running:
            return (False, None)
        if self._demo_image is not None:
            self.last_frame_is_stale = False
            return (True, self._demo_image)
        if self._demo_cap is None:
            return (False, None)

        now = time.perf_counter()
        frame_interval = 1.0 / max(1.0, self._demo_fps)
        if (
            self._last_demo_frame is not None
            and self._last_demo_frame_ts > 0.0
            and (now - self._last_demo_frame_ts) < frame_interval * 0.85
        ):
            self.last_frame_is_stale = False
            return (True, self._last_demo_frame)

        ok, frame = self._demo_cap.read()
        if not ok or frame is None:
            # Rewind existing VideoCapture once; never recreate VideoCapture or start QTimer
            self._demo_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._demo_cap.read()
            if not ok or frame is None:
                self.is_running = False
                self.stop_demo_video()
                return (False, None)
            print("[DEMO-LOOP] Video basa sarildi")

        self._last_demo_frame = frame
        self._last_demo_frame_ts = now
        self.last_frame_is_stale = False
        return (True, frame)

    def _capture_window_windows(
        self, hwnd: int, width: int, height: int
    ) -> Optional[np.ndarray]:
        """Capture scrcpy client area directly via PrintWindow (works behind MainWindow)."""
        if width <= 0 or height <= 0:
            return None

        user32, gdi32, _ = _ensure_win32_apis()

        wnd_dc = None
        mem_dc = None
        hbmp = None
        old_obj = None
        try:
            wnd_dc = user32.GetDC(hwnd)
            if not wnd_dc:
                return None
            mem_dc = gdi32.CreateCompatibleDC(wnd_dc)
            if not mem_dc:
                return None
            hbmp = gdi32.CreateCompatibleBitmap(wnd_dc, width, height)
            if not hbmp:
                return None
            old_obj = gdi32.SelectObject(mem_dc, hbmp)

            # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3: captures behind other windows
            ok = bool(user32.PrintWindow(hwnd, mem_dc, 3))
            if not ok:
                ok = bool(user32.PrintWindow(hwnd, mem_dc, 2))
            if not ok:
                ok = bool(
                    gdi32.BitBlt(mem_dc, 0, 0, width, height, wnd_dc, 0, 0, 0x00CC0020)
                )
            if not ok:
                return None

            bmi = _WIN32_BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_WIN32_BITMAPINFOHEADER)
            bmi.biWidth = width
            bmi.biHeight = -height  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = ctypes.create_string_buffer(width * height * 4)
            lines = gdi32.GetDIBits(
                mem_dc, hbmp, 0, height, buf, ctypes.byref(bmi), 0
            )
            if lines <= 0:
                return None

            bgra = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        finally:
            if old_obj and mem_dc:
                gdi32.SelectObject(mem_dc, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            if wnd_dc:
                user32.ReleaseDC(hwnd, wnd_dc)

    def _read_scrcpy_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._is_headless_linux():
            scrcpy_dead = self._scrcpy_proc is not None and self._scrcpy_proc.poll() is not None
            ffmpeg_dead = self._ffmpeg_proc is not None and self._ffmpeg_proc.poll() is not None
            if (scrcpy_dead or ffmpeg_dead) and not self._tried_minimal_fallback:
                self._tried_minimal_fallback = True
                print("[SCRCPY-HEADLESS-FALLBACK] Minimal argumanlarla yeniden deneniyor...")
                self.stop_live_scrcpy()
                self.start_live_scrcpy(minimal=True)
                return (False, None)
            with self._headless_lock:
                bgr = self._headless_latest_frame
            if bgr is None:
                return (False, None)
        else:
            bounds = self.find_scrcpy_window_bounds()
            if bounds is None:
                return (False, None)

        try:
            if self._is_headless_linux():
                pass
            elif sys.platform == "win32" and self._last_hwnd:
                bgr = self._capture_window_windows(
                    self._last_hwnd, bounds["width"], bounds["height"]
                )
                if bgr is None:
                    return (False, None)
            elif sys.platform == "darwin" and self._macos_window_id:
                bgr = self._capture_window_macos(self._macos_window_id)
                if bgr is None:
                    with _macos_autorelease_pool():
                        if self._sct is None:
                            self._sct = mss.mss()
                        raw = self._sct.grab(bounds)
                        bgra = np.asarray(raw, dtype=np.uint8)
                        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                        del bgra, raw
            else:
                if self._sct is None:
                    self._sct = mss.mss()
                raw = self._sct.grab(bounds)
                bgra = np.asarray(raw, dtype=np.uint8)
                bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            now_sig = time.monotonic()
            if (now_sig - self._last_sig_check_ts) >= 0.1:
                self._last_sig_check_ts = now_sig
                small_gray = cv2.cvtColor(
                    cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                if self._last_frame_sig is not None:
                    diff = float(
                        np.mean(
                            np.abs(
                                small_gray.astype(np.int16)
                                - self._last_frame_sig.astype(np.int16)
                            )
                        )
                    )
                    self.last_frame_is_stale = diff < 0.05
                else:
                    self.last_frame_is_stale = False
                self._last_frame_sig = small_gray
            if not self.last_frame_is_stale:
                self.last_fresh_frame_ts = now_sig
            if not self._logged_step3:
                self._logged_step3 = True
                print(f"[SCRCPY-STEP 3] Ilk kare alindi: {bgr.shape[1]}x{bgr.shape[0]}")
            return (True, bgr)
        except Exception as exc:
            self.dropped_frames += 1
            if not self._logged_mss_err:
                self._logged_mss_err = True
                print(f"[SCRCPY-MSS-ERR] {exc}")
            return (False, None)

    def close(self) -> None:
        self.stop_demo_video()
        self.stop_live_scrcpy()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
