"""FastAPI + WebSocket application for Neo Autonomy Web UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
import mimetypes
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Set

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

from engine.commands import Command, CommandAck
from engine.flight_engine import FlightEngine
from engine.settings_schema import SETTINGS_SCHEMA
from engine.state import SCHEMA_VERSION
from server.security import (
    SESSION_COOKIE_NAME,
    SlidingWindowRateLimiter,
    build_security_headers,
    is_allowed_host,
    is_allowed_origin,
    verify_token,
)
from server.uploads import resolve_safe_upload_path, save_async_streamed_upload
from server.video import PreviewEncoder

CONTROLLER_DISCONNECT_TIMEOUT_SEC: float = 1.5
MAX_WS_MSG_BYTES: int = 65536
MAX_EVENT_QUEUE_SIZE: int = 128


class _WSClientSlot:
    """Per-client WS state with bounded event/ack queue and latest-only state."""

    def __init__(self, ws: WebSocket, is_controller: bool) -> None:
        self.ws = ws
        self.is_controller = is_controller
        self.event_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(
            maxsize=MAX_EVENT_QUEUE_SIZE
        )
        self.overflowed = False
        self.last_rx_ts = time.monotonic()
        self.sent_state_seq = 0
        self.sent_states = 0
        self.dropped_states = 0
        self.last_rtt_ms = 0.0


def create_app(
    engine: FlightEngine,
    *,
    port: int,
    session_token: str,
    web_dir: Optional[Path] = None,
    upload_dir: Optional[Path] = None,
    disconnect_timeout_sec: float = CONTROLLER_DISCONNECT_TIMEOUT_SEC,
    controller_shutdown_grace_sec: float = 2.5,
    on_server_shutdown_requested: Optional[Callable[[], None]] = None,
) -> FastAPI:
    root_dir = Path(__file__).resolve().parent.parent
    static_root = (web_dir or (root_dir / "web")).resolve()
    uploads_root = (upload_dir or (root_dir / ".web_uploads")).resolve()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        nonlocal ws_loop
        ws_loop = asyncio.get_running_loop()
        preview.start()
        try:
            yield
        finally:
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
            preview.stop()

    app = FastAPI(
        title="Neo Autonomy Web",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    sec_headers = build_security_headers(port)
    preview = PreviewEncoder(engine.get_latest_raw_frame, target_width=640, target_fps=30.0, jpeg_quality=70)

    clients: Set[_WSClientSlot] = set()
    controller_slot: Optional[_WSClientSlot] = None
    had_controller: bool = False
    event_seq: int = 0
    ws_loop: Optional[asyncio.AbstractEventLoop] = None
    disconnect_triggered: bool = False
    shutdown_grace_task: Optional[asyncio.Task[Any]] = None
    shutdown_notified: bool = False
    from collections import deque as _deque
    _diag_ring: Any = _deque(maxlen=200)

    def _record_diag(kind: str, **fields: Any) -> None:
        _diag_ring.append({"ts": time.time(), "kind": kind, **fields})

    async def _broadcast_server_shutdown() -> None:
        nonlocal shutdown_notified
        if shutdown_notified:
            return
        shutdown_notified = True
        payload = json.dumps({"type": "server_shutdown"})
        for s in list(clients):
            try:
                await s.ws.send_text(payload)
            except Exception:
                pass

    def _notify_server_shutdown_sync() -> None:
        if ws_loop is not None and ws_loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_broadcast_server_shutdown(), ws_loop)
            try:
                fut.result(timeout=0.25)
            except Exception:
                pass

    app.state.notify_server_shutdown = _notify_server_shutdown_sync

    def _require_cookie(request: Request) -> None:
        cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not verify_token(cookie, session_token):
            raise HTTPException(status_code=401, detail="unauthorized")

    def _broadcast_event(kind: str, payload: Dict[str, Any]) -> None:
        nonlocal event_seq
        event_seq += 1
        _record_diag("engine_event", event=str(kind), title=str(payload.get("title", ""))[:200])
        msg = {
            "t": "event",
            "schema_version": SCHEMA_VERSION,
            "seq": event_seq,
            "kind": kind,
            "d": payload,
        }
        for slot in list(clients):
            try:
                slot.event_queue.put_nowait(msg)
            except asyncio.QueueFull:
                slot.overflowed = True

    def _broadcast_ack(ack: CommandAck) -> None:
        msg = {
            "t": "ack",
            "schema_version": SCHEMA_VERSION,
            "id": ack.cmd_id,
            "ok": ack.ok,
            "reason": ack.reason,
            "d": ack.data,
        }
        for slot in list(clients):
            if slot.is_controller:
                try:
                    slot.event_queue.put_nowait(msg)
                except asyncio.QueueFull:
                    slot.overflowed = True

    def _on_engine_event(kind: str, payload: Dict[str, Any]) -> None:
        if ws_loop is not None and not ws_loop.is_closed():
            ws_loop.call_soon_threadsafe(_broadcast_event, kind, payload)

    def _on_engine_ack(ack: CommandAck) -> None:
        if ws_loop is not None and not ws_loop.is_closed():
            ws_loop.call_soon_threadsafe(_broadcast_ack, ack)

    engine.add_event_listener(_on_engine_event)
    engine.add_ack_listener(_on_engine_ack)
    bootstrap_consumed = False

    @app.middleware("http")
    async def _security_headers_mw(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") or path in ("/", "/video"):
            host_hdr = request.headers.get("host", "")
            if not host_hdr or not is_allowed_host(host_hdr, port):
                return JSONResponse({"detail": "forbidden_host"}, status_code=403)
        if request.method in ("POST", "PUT", "DELETE", "PATCH") and path.startswith("/api/"):
            origin_hdr = request.headers.get("origin")
            if origin_hdr is not None and not is_allowed_origin(origin_hdr, port):
                return JSONResponse({"detail": "forbidden_origin"}, status_code=403)
        response = await call_next(request)
        for k, v in sec_headers.items():
            response.headers[k] = v
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    async def get_health() -> JSONResponse:
        return JSONResponse({"ok": True})

    @app.get("/")
    async def get_index(request: Request, token: Optional[str] = None):
        nonlocal bootstrap_consumed
        if token is not None:
            if bootstrap_consumed or not verify_token(token, session_token):
                raise HTTPException(status_code=401, detail="invalid_token")
            bootstrap_consumed = True
            resp = RedirectResponse(url="/", status_code=302)
            resp.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=session_token,
                httponly=True,
                samesite="strict",
                path="/",
            )
            return resp

        _require_cookie(request)
        idx = static_root / "index.html"
        if idx.is_file():
            return FileResponse(str(idx), media_type="text/html; charset=utf-8")
        return HTMLResponse("<!doctype html><html><body><h1>Neo Autonomy Web</h1></body></html>")

    @app.get("/static/{rel_path:path}")
    async def get_static(request: Request, rel_path: str):
        _require_cookie(request)
        try:
            target = (static_root / rel_path).resolve()
            target.relative_to(static_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="forbidden")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="not_found")
        ctype, _ = mimetypes.guess_type(str(target))
        return FileResponse(str(target), media_type=ctype or "application/octet-stream")

    @app.get("/api/settings/schema")
    async def get_settings_schema(request: Request) -> JSONResponse:
        _require_cookie(request)
        visible = [item for item in SETTINGS_SCHEMA if not item.get("hidden", False)]
        cur_vals = engine._collect_settings_dict()
        filtered_vals = {item["key"]: cur_vals.get(item["key"]) for item in visible}
        return JSONResponse({"schema": visible, "values": filtered_vals})

    @app.post("/api/demo/upload")
    async def post_demo_upload(request: Request, filename: str = "") -> JSONResponse:
        _require_cookie(request)
        orig_name = filename or request.headers.get("x-filename", "")
        if not orig_name:
            raise HTTPException(status_code=400, detail="missing_filename")
        ok, saved_name, reason = await save_async_streamed_upload(
            uploads_root, orig_name, request.stream()
        )
        if not ok:
            code = 413 if reason == "file_too_large" else 400
            raise HTTPException(status_code=code, detail=reason)
        return JSONResponse({"ok": True, "filename": saved_name})

    @app.get("/api/diag")
    async def get_diag(request: Request) -> JSONResponse:
        _require_cookie(request)
        diag = engine.get_diag_snapshot()
        diag["preview"] = preview.get_stats()
        diag["system"] = engine._metrics_sampler.snapshot_dict() if hasattr(engine, "_metrics_sampler") else {
            "proc_cpu_pct": 0.0,
            "proc_ram_mb": 0.0,
            "sys_ram_pct": 0.0,
        }
        diag["ws"] = {
            "clients": len(clients),
            "controller_connected": controller_slot is not None,
            "target_hz": 30,
            "sent_states": sum(c.sent_states for c in clients),
            "dropped_states": sum(c.dropped_states for c in clients),
            "rtt_ms": round(controller_slot.last_rtt_ms, 1) if controller_slot else 0.0,
        }
        return JSONResponse(diag)

    @app.post("/api/shutdown")
    async def post_shutdown(request: Request) -> JSONResponse:
        _require_cookie(request)
        await _broadcast_server_shutdown()
        await asyncio.sleep(0.15)
        engine.enqueue_command(Command(int(time.time() * 1000), "shutdown", {}))
        return JSONResponse({"ok": True})

    @app.post("/api/emergency_hover")
    async def post_emergency_hover(request: Request) -> JSONResponse:
        _require_cookie(request)
        engine.enqueue_command(Command(int(time.time() * 1000), "emergency_stop", {}))
        adb = getattr(engine, "adb", None)
        if adb is not None and hasattr(adb, "release_touch"):
            try:
                await asyncio.to_thread(adb.release_touch, True)
            except Exception:
                pass
        return JSONResponse({"ok": True})

    @app.post("/api/tracking/toggle")
    async def post_tracking_toggle(request: Request) -> JSONResponse:
        _require_cookie(request)
        cmd_id = int(time.time_ns() // 1000)
        print(f"[HTTP-CMD] /api/tracking/toggle (id={cmd_id})", flush=True)
        rej = engine.enqueue_command(Command(cmd_id, "toggle_tracking", {}))
        if rej is not None:
            return JSONResponse({"ok": False, "reason": rej.reason}, status_code=409)
        return JSONResponse({"ok": True, "queued": True})

    @app.post("/api/calibrate/auto")
    async def post_auto_calibrate(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not hasattr(engine, "auto_calibrate_from_frame"):
            raise HTTPException(status_code=501, detail="not_supported")
        res = await asyncio.to_thread(engine.auto_calibrate_from_frame)
        code = 409 if res.get("reason") == "tracking_active" else 200
        return JSONResponse(res, status_code=code)

    @app.post("/api/sim/infer")
    async def post_sim_infer(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not hasattr(engine, "infer_simulation_frame"):
            raise HTTPException(status_code=501, detail="not_supported")
        buf = bytearray()
        async for chunk in request.stream():
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > 512 * 1024:
                raise HTTPException(status_code=400, detail="invalid_frame_size")
        raw = bytes(buf)
        if not raw:
            raise HTTPException(status_code=400, detail="invalid_frame_size")
        import cv2
        import numpy as np

        def _decode(buf: bytes):
            arr = np.frombuffer(buf, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

        frame = await asyncio.to_thread(_decode, raw)
        if frame is None:
            raise HTTPException(status_code=400, detail="invalid_image")
        classes_hdr = request.headers.get("X-Allowed-Classes", "")
        allowed = [c.strip() for c in classes_hdr.split(",") if c.strip()] or None
        res = await asyncio.to_thread(engine.infer_simulation_frame, frame, allowed)
        return JSONResponse(res)

    @app.post("/api/sim/select")
    async def post_sim_select(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not hasattr(engine, "select_simulation_target"):
            raise HTTPException(status_code=501, detail="not_supported")
        try:
            body = await request.json()
            fx = float(body.get("fx", -1))
            fy = float(body.get("fy", -1))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(status_code=400, detail="invalid_payload")
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise HTTPException(status_code=400, detail="invalid_payload")
        res = await asyncio.to_thread(engine.select_simulation_target, fx, fy)
        return JSONResponse(res)

    @app.post("/api/sim/rth")
    async def post_sim_rth(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not hasattr(engine, "step_simulation_rth"):
            raise HTTPException(status_code=501, detail="not_supported")
        try:
            body = await request.json()
            action = str(body.get("action", "step"))
            dt = float(body.get("dt", 0.05))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(status_code=400, detail="invalid_payload")
        if not math.isfinite(dt) or dt < 0.0 or dt > 1.0:
            raise HTTPException(status_code=400, detail="invalid_payload")
        res = await asyncio.to_thread(engine.step_simulation_rth, action=action, dt=dt)
        return JSONResponse(res)

    @app.post("/api/sim/pilot_save")
    async def post_sim_pilot_save(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not hasattr(engine, "save_simulation_pilot_profile"):
            raise HTTPException(status_code=501, detail="not_supported")
        return JSONResponse(await asyncio.to_thread(engine.save_simulation_pilot_profile))

    import re as _re

    _session_id_re = _re.compile(r"^[A-Za-z0-9_.-]+$")
    _logs_root = Path(getattr(getattr(engine, "blackbox", None), "logs_root", Path("logs")))

    def _safe_session_dir(session_id: str) -> Path:
        if not _session_id_re.match(session_id) or ".." in session_id:
            raise HTTPException(status_code=400, detail="invalid_session_id")
        target = (_logs_root / session_id).resolve()
        root_resolved = _logs_root.resolve()
        if target.parent != root_resolved or not target.is_dir():
            raise HTTPException(status_code=404, detail="session_not_found")
        return target

    @app.get("/api/logs")
    async def get_logs(request: Request) -> JSONResponse:
        _require_cookie(request)
        if not _logs_root.is_dir():
            return JSONResponse({"sessions": []})
        sessions = []
        for entry in sorted(_logs_root.iterdir(), key=lambda p: p.name, reverse=True):
            if not entry.is_dir() or not entry.name.startswith("flight_"):
                continue
            sessions.append({
                "id": entry.name,
                "has_report": (entry / "flight_report.md").is_file(),
                "has_telemetry": (entry / "telemetry.csv").is_file(),
                "has_meta": (entry / "session_meta.json").is_file(),
            })
            if len(sessions) >= 100:
                break
        return JSONResponse({"sessions": sessions})

    @app.get("/api/logs/{session_id}/report")
    async def get_log_report(session_id: str, request: Request) -> JSONResponse:
        _require_cookie(request)
        sdir = _safe_session_dir(session_id)
        report_path = sdir / "flight_report.md"
        if not report_path.is_file():
            raise HTTPException(status_code=404, detail="report_not_found")
        text = await asyncio.to_thread(report_path.read_text, "utf-8", "replace")
        return JSONResponse({"id": session_id, "markdown": text})

    @app.get("/api/logs/{session_id}/telemetry")
    async def get_log_telemetry(session_id: str, request: Request) -> FileResponse:
        _require_cookie(request)
        sdir = _safe_session_dir(session_id)
        csv_path = sdir / "telemetry.csv"
        if not csv_path.is_file():
            raise HTTPException(status_code=404, detail="telemetry_not_found")
        return FileResponse(str(csv_path), media_type="text/csv", filename=f"{session_id}_telemetry.csv")

    @app.get("/api/diag/logs")
    async def get_diag_logs(request: Request) -> JSONResponse:
        _require_cookie(request)
        return JSONResponse({"entries": list(_diag_ring)})

    @app.get("/video")
    async def get_video(request: Request) -> StreamingResponse:
        _require_cookie(request)

        async def _mjpeg_gen():
            preview.add_client()
            last_seq = -1
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        jpg, seq = await asyncio.wait_for(preview.wait_for_jpeg(last_seq), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if preview._stop_event.is_set():
                        break
                    if jpg is not None and seq != last_seq:
                        last_seq = seq
                        hdr = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        yield hdr + jpg + b"\r\n"
            finally:
                preview.remove_client()

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        nonlocal controller_slot, had_controller, disconnect_triggered, shutdown_grace_task
        cookie = ws.cookies.get(SESSION_COOKIE_NAME)
        origin = ws.headers.get("origin")
        host = ws.headers.get("host")
        if (
            not verify_token(cookie, session_token)
            or not is_allowed_origin(origin, port)
            or not is_allowed_host(host, port)
        ):
            print(
                f"[WS] reddedildi (1008): cookie_ok={verify_token(cookie, session_token)} "
                f"origin={origin} host={host} port={port}",
                flush=True,
            )
            await ws.close(code=1008)
            return

        await ws.accept()

        # First valid WS is controller; subsequent WS are read-only (no auto-transfer)
        is_ctrl = False
        if controller_slot is None and not had_controller:
            is_ctrl = True
            had_controller = True
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
                shutdown_grace_task = None
            slot = _WSClientSlot(ws, is_controller=True)
            controller_slot = slot
            disconnect_triggered = False
            engine.on_controller_connected()
        elif controller_slot is None and had_controller:
            # Reconnecting controller (or read-only? Reconnecting original controller regains control safely with tracking OFF)
            is_ctrl = True
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
                shutdown_grace_task = None
            slot = _WSClientSlot(ws, is_controller=True)
            controller_slot = slot
            disconnect_triggered = False
            engine.on_controller_reconnected()
        else:
            slot = _WSClientSlot(ws, is_controller=False)

        clients.add(slot)
        _record_diag("ws_connected", controller=slot.is_controller, clients=len(clients))
        print(f"[WS] bağlandı (ctrl={slot.is_controller}, total={len(clients)})", flush=True)
        limiter = SlidingWindowRateLimiter(max_per_sec=50)

        async def _sender_loop() -> None:
            nonlocal disconnect_triggered
            last_state_push = 0.0
            try:
                while True:
                    if slot.overflowed:
                        await ws.close(code=1008)
                        return
                    # Drain queued events/acks immediately (<= 50 ms)
                    while not slot.event_queue.empty():
                        ev = slot.event_queue.get_nowait()
                        await ws.send_text(json.dumps(ev))
                    now = time.monotonic()
                    if (now - last_state_push) >= (1.0 / 30.0):
                        last_state_push = now
                        snap = engine.get_state_snapshot()
                        cur_seq = int(snap.get("seq", 0))
                        if cur_seq > slot.sent_state_seq:
                            if slot.sent_state_seq > 0 and cur_seq > slot.sent_state_seq + 1:
                                slot.dropped_states += cur_seq - slot.sent_state_seq - 1
                            slot.sent_state_seq = cur_seq
                            slot.sent_states += 1
                            await ws.send_text(
                                json.dumps(
                                    {
                                        "t": "state",
                                        "schema_version": SCHEMA_VERSION,
                                        "seq": cur_seq,
                                        "d": snap,
                                    }
                                )
                            )
                    if slot.is_controller and not disconnect_triggered:
                        if (now - slot.last_rx_ts) >= disconnect_timeout_sec:
                            disconnect_triggered = True
                            engine.on_controller_disconnected()
                            await ws.close(code=1001)
                            return
                    await asyncio.sleep(0.008)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[WEB-WS-ERR] sender_loop: {exc}")

        async def _recv_loop() -> None:
            while True:
                raw = await ws.receive_text()
                if len(raw.encode("utf-8")) > MAX_WS_MSG_BYTES:
                    await ws.close(code=1009)
                    break
                slot.last_rx_ts = time.monotonic()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    try:
                        slot.event_queue.put_nowait(
                            {
                                "t": "ack",
                                "schema_version": SCHEMA_VERSION,
                                "id": 0,
                                "ok": False,
                                "reason": "invalid_json",
                                "d": {},
                            }
                        )
                    except asyncio.QueueFull:
                        slot.overflowed = True
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("t")
                if mtype == "ping":
                    rtt = msg.get("rtt_ms")
                    if isinstance(rtt, (int, float)) and not isinstance(rtt, bool) and 0 <= rtt <= 60000 and math.isfinite(rtt):
                        slot.last_rtt_ms = float(rtt)
                    n = msg.get("n", 0)
                    try:
                        slot.event_queue.put_nowait(
                            {"t": "pong", "schema_version": SCHEMA_VERSION, "n": n}
                        )
                    except asyncio.QueueFull:
                        slot.overflowed = True
                    continue
                if mtype == "cmd":
                    cmd_id = msg.get("id")
                    name = msg.get("name")
                    args = msg.get("args", {})
                    valid_cmd_id = isinstance(cmd_id, int) and not isinstance(cmd_id, bool)
                    if not valid_cmd_id or not isinstance(name, str) or not isinstance(args, dict):
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id if valid_cmd_id else 0,
                                    "ok": False,
                                    "reason": "invalid_args",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if not slot.is_controller:
                        if name == "toggle_tracking":
                            print(f"[WS-CMD-REJECT] toggle_tracking id={cmd_id} reason=read_only", flush=True)
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id,
                                    "ok": False,
                                    "reason": "read_only",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if name not in ("emergency_stop", "stop_control") and not limiter.allow():
                        if name == "toggle_tracking":
                            print(f"[WS-CMD-REJECT] toggle_tracking id={cmd_id} reason=rate_limited", flush=True)
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id,
                                    "ok": False,
                                    "reason": "rate_limited",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if name == "demo_start":
                        fname = str(args.get("filename", ""))
                        try:
                            safe_p = resolve_safe_upload_path(uploads_root, fname)
                        except ValueError:
                            try:
                                slot.event_queue.put_nowait(
                                    {
                                        "t": "ack",
                                        "schema_version": SCHEMA_VERSION,
                                        "id": cmd_id,
                                        "ok": False,
                                        "reason": "path_rejected",
                                        "d": {},
                                    }
                                )
                            except asyncio.QueueFull:
                                slot.overflowed = True
                            continue
                        args = {"file_path": str(safe_p)}
                    if name == "toggle_tracking":
                        print(
                            f"[WS-CMD] toggle_tracking rx (id={cmd_id}, ctrl={slot.is_controller}, "
                            f"sim_interlock={getattr(engine, '_simulation_interlock', False)})",
                            flush=True,
                        )
                    engine.enqueue_command(Command(cmd_id=cmd_id, name=name, args=args))

        sender_task = asyncio.create_task(_sender_loop())
        recv_task = asyncio.create_task(_recv_loop())
        try:
            done, pending = await asyncio.wait(
                {sender_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception() if not t.cancelled() else None
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            recv_task.cancel()
            clients.discard(slot)
            _record_diag("ws_disconnected", controller=slot.is_controller, clients=len(clients))
            if slot is controller_slot:
                controller_slot = None
                if not disconnect_triggered:
                    disconnect_triggered = True
                    engine.on_controller_disconnected()
                if (
                    on_server_shutdown_requested is not None
                    and controller_shutdown_grace_sec > 0.0
                    and not shutdown_notified
                ):
                    if shutdown_grace_task is not None and not shutdown_grace_task.done():
                        shutdown_grace_task.cancel()

                    async def _grace_shutdown() -> None:
                        try:
                            await asyncio.sleep(controller_shutdown_grace_sec)
                            if controller_slot is None and not shutdown_notified:
                                on_server_shutdown_requested()
                        except asyncio.CancelledError:
                            return

                    shutdown_grace_task = asyncio.create_task(_grace_shutdown())

    return app
