"""Safe streaming demo media upload & validation for .web_uploads/."""

from __future__ import annotations

from pathlib import Path
import secrets
from typing import Iterable, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

ALLOWED_DEMO_EXTS = {".mp4", ".mov", ".avi", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024


def resolve_safe_upload_path(upload_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside upload_dir; raises ValueError on traversal."""
    base = upload_dir.resolve()
    clean_name = Path(filename).name
    if not clean_name or clean_name != filename:
        raise ValueError("path_rejected")
    target = (base / clean_name).resolve()
    target.relative_to(base)
    return target


def validate_media_file(path: Path) -> bool:
    """Verify uploaded file is a readable image or video using cv2 when available."""
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if cv2 is None:
        return True
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        img = cv2.imread(str(path))
        return img is not None and img.size > 0
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        return bool(ok and frame is not None and frame.size > 0)
    finally:
        cap.release()


def save_streamed_upload(
    upload_dir: Path, original_name: str, chunks: Iterable[bytes]
) -> Tuple[bool, str, str]:
    """Stream chunks into randomized filename inside upload_dir and validate."""
    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")

    upload_dir.mkdir(parents=True, exist_ok=True)
    rand_name = f"demo_{secrets.token_hex(12)}{ext}"
    dest = upload_dir / rand_name
    total = 0
    try:
        with dest.open("wb") as fh:
            for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("file_too_large")
                fh.write(chunk)
        if total <= 0 or not validate_media_file(dest):
            dest.unlink(missing_ok=True)
            return (False, "", "invalid_media")
        return (True, rand_name, "ok")
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        return (False, "", str(exc))
    except OSError:
        dest.unlink(missing_ok=True)
        return (False, "", "write_failed")

async def save_async_streamed_upload(upload_dir: Path, original_name: str, chunks):
    """Stream an ASGI request to a temporary file and publish only valid media."""
    import asyncio
    import os
    import tempfile

    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")
    temp_path = None
    total = 0

    async def finish_in_thread(func, *args):
        # A cancelled HTTP request must not close/unlink a file while its write is running.
        task = asyncio.create_task(asyncio.to_thread(func, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    try:
        upload_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".upload_", suffix=ext, dir=upload_dir)
        temp_path = Path(name)
        with os.fdopen(fd, "wb", buffering=0) as fh:
            def write_all(chunk):
                remaining = memoryview(chunk)
                while remaining:
                    written = fh.write(remaining)
                    if not written:
                        raise OSError("short_write")
                    remaining = remaining[written:]

            async for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    return (False, "", "file_too_large")
                await finish_in_thread(write_all, chunk)
        if total <= 0:
            return (False, "", "invalid_media")
        try:
            valid_media = await finish_in_thread(validate_media_file, temp_path)
        except Exception:
            valid_media = False
        if not valid_media:
            return (False, "", "invalid_media")
        rand_name = f"demo_{secrets.token_hex(12)}{ext}"
        os.replace(temp_path, upload_dir / rand_name)
        temp_path = None
        # Prune oldest uploaded files beyond 10 files or 1 GB total directory quota
        try:
            existing = sorted(
                (p for p in upload_dir.glob("demo_*") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
            )
            total_bytes = sum(p.stat().st_size for p in existing)
            while (len(existing) > 10 or total_bytes > 4 * MAX_UPLOAD_BYTES) and len(existing) > 1:
                oldest = existing.pop(0)
                try:
                    sz = oldest.stat().st_size
                    oldest.unlink(missing_ok=True)
                    total_bytes -= sz
                except OSError:
                    break
        except OSError:
            pass
        return (True, rand_name, "ok")
    except OSError:
        return (False, "", "write_failed")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
