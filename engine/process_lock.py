"""Shared single-instance process lock (.neo_autonomy.lock) for desktop entry points."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
from typing import Optional

LOCK_FILENAME = ".neo_autonomy.lock"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
            try:
                kernel.OpenProcess.restype = ctypes.c_void_p
            except AttributeError:
                pass
            handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)
            if not handle:
                # ERROR_INVALID_PARAMETER means no such PID; any other error is inconclusive.
                try:
                    return int(kernel.GetLastError()) != 87
                except Exception:
                    return True
            try:
                exit_code = ctypes.c_ulong()
                if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code)):
                    return True  # Unknown status is not evidence that the process is dead.
                return exit_code.value == 259  # STILL_ACTIVE
            finally:
                kernel.CloseHandle(ctypes.c_void_p(handle))
        except Exception:
            return True  # Fail closed if process status cannot be established.
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True  # Unknown status must not cause a live lock to be stolen.


@contextmanager
def _lock_directory(base: Path):
    """Serialize stale cleanup and creation without an additional persistent lock file."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        try:
            kernel.CreateMutexW.restype = ctypes.c_void_p
        except AttributeError:
            pass
        name = "Global\\NeoAutonomy_" + hashlib.sha256(os.path.normcase(str(base)).encode("utf-8")).hexdigest()
        handle = kernel.CreateMutexW(None, False, ctypes.c_wchar_p(name))
        if not handle:
            raise OSError("process_lock_mutex_create_failed")
        try:
            result = kernel.WaitForSingleObject(ctypes.c_void_p(handle), 10000)
            if result not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
                raise OSError("process_lock_mutex_timeout")
            try:
                yield
            finally:
                kernel.ReleaseMutex(ctypes.c_void_p(handle))
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    else:
        import fcntl
        fd = os.open(base, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def acquire_process_lock(root_dir: Optional[Path] = None) -> Path:
    """Atomically acquire a lock, safely reclaiming a lock owned by a dead PID."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    lock_path = base / LOCK_FILENAME
    with _lock_directory(base):
        for _ in range(2):
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                try:
                    old_pid = int(lock_path.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    raise RuntimeError(f"Kilit dosyası okunamıyor; güvenli başlatma durduruldu: {lock_path}")
                if old_pid <= 0 or _is_pid_alive(old_pid):
                    raise RuntimeError(
                        f"UYARI: NEO AUTONOMY ZATEN ÇALIŞIYOR (PID={old_pid}, {lock_path}). "
                        "AYNI TELEFONA İKİ SÜRECİN DOKUNMASINI ÖNLEMEK İÇİN BAŞLATMA DURDURULDU."
                    )
                lock_path.unlink()
                print(f"[LOCK] Ölü sürece ait eski kilit dosyası ({LOCK_FILENAME}, PID={old_pid}) temizlendi.")
                continue
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(str(os.getpid()))
            except BaseException:
                lock_path.unlink(missing_ok=True)
                raise
            return lock_path
    raise RuntimeError(f"Süreç kilidi alınamadı: {lock_path}")


def release_process_lock(lock_path: Optional[Path]) -> None:
    if lock_path is None:
        return
    try:
        with _lock_directory(lock_path.parent.resolve()):
            if lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                lock_path.unlink()
    except OSError:
        pass
