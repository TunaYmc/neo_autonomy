#!/usr/bin/env python3
"""Pre-flight environment & hardware check for Neo Autonomy."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path


def _check(label: str, ok: bool, detail: str = "") -> bool:
    status = "OK" if ok else "WARN"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {label}{suffix}")
    return ok


def main() -> int:
    print("=== Neo Autonomy Doctor ===")
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    ok_all = _check("Python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0])

    for mod in ("cv2", "numpy", "fastapi", "uvicorn", "websockets", "pygame"):
        try:
            __import__(mod)
            _check(f"Module '{mod}'", True)
        except Exception as exc:
            ok_all = False
            _check(f"Module '{mod}'", False, str(exc))

    for opt_mod in ("ultralytics", "av", "mss"):
        try:
            __import__(opt_mod)
            _check(f"Module '{opt_mod}'", True)
        except Exception as exc:
            _check(f"Module '{opt_mod}'", False, str(exc))

    try:
        import torch

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "MPS"
        elif torch.cuda.is_available():
            dev = f"CUDA ({torch.cuda.get_device_name(0)})"
        else:
            dev = "CPU"
        _check("PyTorch device", True, dev)
    except Exception as exc:
        ok_all = False
        _check("PyTorch", False, str(exc))

    for tool in ("adb", "scrcpy"):
        path = shutil.which(tool)
        _check(f"CLI '{tool}'", path is not None, path or "not found on PATH")

    root = Path(__file__).resolve().parent.parent
    for w in ("yolov8n.pt", "yolov8n-pose.pt"):
        wp = root / w
        _check(f"Weights '{w}'", wp.is_file(), f"{wp.stat().st_size // 1024} KB" if wp.is_file() else "missing (auto-downloads on first run)")

    cal = root / "calibration_profile.json"
    _check("calibration_profile.json", cal.is_file(), "present" if cal.is_file() else "not calibrated yet")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
