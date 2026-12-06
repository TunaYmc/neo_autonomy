"""Application entry point with global exception safety hook and dark theme."""

from __future__ import annotations

import ctypes
import signal
import sys
import threading
import traceback
from typing import Any, Optional

from engine.process_lock import acquire_process_lock, release_process_lock


def _enable_windows_dpi_awareness() -> None:
    """Prevent Windows DPI scaling mismatch between ClientToScreen and mss pixels."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (-4)
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass

_ACTIVE_WINDOW: Optional[Any] = None


def _apply_dark_palette(app: Any) -> None:
    from PySide6.QtGui import QColor, QPalette

    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0D0D0F"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#F5F5F7"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#1C1C1E"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#2C2C2E"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#F5F5F7"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#2C2C2E"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F5F5F7"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#0A84FF"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)


def _global_excepthook(exc_type, exc_value, exc_tb) -> None:  # noqa: ANN001
    """Ensure ADB touch is released on any unhandled exception before exiting."""
    if _ACTIVE_WINDOW is not None:
        try:
            _ACTIVE_WINDOW.adb.release_touch(emergency=True)
        except Exception:
            pass

    err_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    sys.stderr.write(err_text)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(
                None,
                "Beklenmeyen Hata (Güvenli Hover Aktif)",
                f"Uygulamada bir hata oluştu. Güvenlik için sanal joystick bırakıldı:\n\n{exc_value}",
            )
    except ImportError:
        pass


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    """Release ADB touch and log unhandled exceptions in background worker threads."""
    tname = args.thread.name if args.thread is not None else "unknown"
    if _ACTIVE_WINDOW is not None:
        try:
            _ACTIVE_WINDOW.adb.release_touch(emergency=True)
        except Exception:
            pass
        try:
            _ACTIVE_WINDOW.thread_error_occurred.emit(
                f"Arka plan iş parçacığı ({tname}) durdu: {args.exc_value}"
            )
        except Exception:
            pass
    err_text = "".join(
        traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
    )
    sys.stderr.write(f"[THREAD-ERR] {tname}: {err_text}\n")


def _signal_handler(signum, _frame) -> None:  # noqa: ANN001
    """Release ADB touch immediately on SIGINT / SIGTERM before quitting."""
    if _ACTIVE_WINDOW is not None:
        try:
            _ACTIVE_WINDOW.adb.release_touch(emergency=True)
        except Exception:
            pass
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.quit()
    except ImportError:
        pass


def main(argv: Optional[list[str]] = None) -> int:
    global _ACTIVE_WINDOW
    qt_args = sys.argv[1:] if argv is None else argv
    lock_path = acquire_process_lock()

    sys.excepthook = _global_excepthook
    threading.excepthook = _thread_excepthook
    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    _enable_windows_dpi_awareness()
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication([sys.argv[0], *qt_args])
    _apply_dark_palette(app)

    window = MainWindow()
    _ACTIVE_WINDOW = window
    window.show()

    try:
        return app.exec()
    finally:
        release_process_lock(lock_path)


if __name__ == "__main__":
    sys.exit(main())
