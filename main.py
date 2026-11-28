"""Application entry point with global exception safety hook and dark theme."""

from __future__ import annotations

import sys
import traceback
from typing import Optional

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from ui.main_window import MainWindow

_ACTIVE_WINDOW: Optional[MainWindow] = None


def _apply_dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0B0F17"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#F8FAFC"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#141B29"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#1E293B"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#F8FAFC"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1E293B"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F8FAFC"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#38BDF8"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#0B0F17"))
    app.setPalette(palette)


def _global_excepthook(exc_type, exc_value, exc_tb) -> None:  # noqa: ANN001
    """Ensure ADB touch is released on any unhandled exception before exiting."""
    if _ACTIVE_WINDOW is not None:
        try:
            _ACTIVE_WINDOW.adb.release_touch()
        except Exception:
            pass

    err_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    sys.stderr.write(err_text)
    if QApplication.instance() is not None:
        QMessageBox.critical(
            None,
            "Beklenmeyen Hata (Güvenli Hover Aktif)",
            f"Uygulamada bir hata oluştu. Güvenlik için sanal joystick bırakıldı:\n\n{exc_value}",
        )


def main() -> int:
    global _ACTIVE_WINDOW
    sys.excepthook = _global_excepthook

    app = QApplication(sys.argv)
    _apply_dark_palette(app)

    window = MainWindow()
    _ACTIVE_WINDOW = window
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
