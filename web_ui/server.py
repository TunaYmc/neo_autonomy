"""Lightweight offline FastAPI server for headless Raspberry Pi control (no PySide6)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.autonomy_engine import AutonomyEngine

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

# Plain-Turkish 3-tab settings schema (strictly free of technical jargon)
SETTINGS_SCHEMA: List[Dict[str, Any]] = [
    # Tab 1: Uçuş & Kontrol
    {
        "tab": "Uçuş & Kontrol",
        "key": "safe_mode_enabled",
        "type": "bool",
        "title": "Güvenli Mod",
        "desc": "Açıkken hızı yarıda tutar; tırmanış ve yakınlaşma hareketlerini kilitler.",
    },
    {
        "tab": "Uçuş & Kontrol",
        "key": "safe_mode_speed_limit",
        "type": "float",
        "title": "Güvenli Mod Hız Sınırı",
        "desc": "Güvenli Mod açıkken uygulanacak en yüksek hız seviyesi (0.20 - 1.00).",
        "min": 0.20,
        "max": 1.00,
        "step": 0.05,
    },
    {
        "tab": "Uçuş & Kontrol",
        "key": "yaw_search_enabled",
        "type": "bool",
        "title": "Kayıpta Dönerek Arama",
        "desc": "Hedef kaybolduğunda dronun yerinde yavaşça dönerek hedefi aramasını sağlar.",
    },
    {
        "tab": "Uçuş & Kontrol",
        "key": "blackbox_enabled",
        "type": "bool",
        "title": "Uçuş Kaydı (Kara Kutu)",
        "desc": "Uçuş verilerini ve önemli anları sonradan incelemek için diske kaydeder.",
    },
    {
        "tab": "Uçuş & Kontrol",
        "key": "use_ncnn_models",
        "type": "bool",
        "title": "Hızlı İşlemci Modu",
        "desc": "Açıkken Raspberry Pi için hızlandırılmış yapay zeka modelini kullanır.",
    },
    # Tab 2: Hibrit RTH
    {
        "tab": "Hibrit RTH",
        "key": "rth_enabled",
        "type": "bool",
        "title": "Eve Dönüş Özelliği",
        "desc": "Pilotu bulup havada bekleme özelliğini kullanıma açar.",
    },
    {
        "tab": "Hibrit RTH",
        "key": "pilot_max_capture_height_ratio",
        "type": "select",
        "title": "Pilot Tanıma Uzaklığı",
        "desc": "Dronun seni kaydedebilmesi için ne kadar uzakta durman gerektiğini belirler. Ev içinde dar odada deneme yaparken 'Ev İçi' seçeneğini seç; dışarıda uçarken mutlaka 'Dış Mekan'a geri al.",
        "options": [
            {"label": "Dış Mekan — Normal Mesafe (Önerilen)", "value": 0.65},
            {"label": "Ev İçi — Yakın Mesafe Testi", "value": 0.85},
        ],
    },
    {
        "tab": "Hibrit RTH",
        "key": "rth_climb_enabled",
        "type": "bool",
        "title": "Arama Öncesi Yükselme",
        "desc": "Açıkken ve Güvenli Mod kapalıyken tarama öncesi güvenli yüksekliğe çıkar.",
    },
    {
        "tab": "Hibrit RTH",
        "key": "rth_approach_enabled",
        "type": "bool",
        "title": "Pilota Yaklaşma",
        "desc": "Pilot bulunduktan sonra güvenli mesafeye kadar otomatik yaklaşır.",
    },
    {
        "tab": "Hibrit RTH",
        "key": "rth_step_scan_steps",
        "type": "int",
        "title": "Tarama Adım Sayısı",
        "desc": "Dronun etrafında tam tur atarken durup bakacağı adım sayısı.",
        "min": 4,
        "max": 24,
    },
    {
        "tab": "Hibrit RTH",
        "key": "rth_max_total_duration_sec",
        "type": "float",
        "title": "En Uzun Eve Dönüş Süresi (sn)",
        "desc": "Bu süre dolarsa dron aramayı durdurup havada sabit bekler.",
        "min": 10.0,
        "max": 90.0,
        "step": 5.0,
    },
    # Tab 3: Güvenlik & Tuşlar
    {
        "tab": "Güvenlik & Tuşlar",
        "key": "phone_battery_critical_pct",
        "type": "int",
        "title": "Kritik Telefon Pil Seviyesi (%)",
        "desc": "Telefon pili bu seviyenin altına inerse eve dönüşü durdurur.",
        "min": 5,
        "max": 40,
    },
    {
        "tab": "Güvenlik & Tuşlar",
        "key": "low_battery_pct",
        "type": "int",
        "title": "Düşük Pil Uyarı Seviyesi (%)",
        "desc": "Telefon pili bu seviyenin altına düştüğünde ekranda uyarı gösterir.",
        "min": 10,
        "max": 50,
    },
    {
        "tab": "Güvenlik & Tuşlar",
        "key": "dualsense_rth_hold_sec",
        "type": "float",
        "title": "Oyun Kolu Eve Dönüş Basılı Tutma (sn)",
        "desc": "Eve dönüşü başlatmak için oyun kolu tuşuna basılı tutma süresi.",
        "min": 0.30,
        "max": 3.00,
        "step": 0.10,
    },
    {
        "tab": "Güvenlik & Tuşlar",
        "key": "dualsense_rth_button",
        "type": "int",
        "title": "Oyun Kolu Eve Dönüş Tuşu",
        "desc": "Eve dönüşü başlatan oyun kolu tuş numarası.",
        "min": 0,
        "max": 15,
    },
    {
        "tab": "Güvenlik & Tuşlar",
        "key": "dualsense_estop_button",
        "type": "int",
        "title": "Oyun Kolu Acil Durdurma Tuşu",
        "desc": "Acil durdurma yapan oyun kolu tuş numarası.",
        "min": 0,
        "max": 15,
    },
]


class WebHandlers:
    """Framework-agnostic endpoint handlers used by FastAPI routes and unit tests."""

    def __init__(
        self,
        engine: AutonomyEngine,
        shutdown_executor: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.engine = engine
        self.shutdown_executor = shutdown_executor

    def index_html(self) -> str:
        return _STATIC_INDEX.read_text(encoding="utf-8")

    def status(self) -> dict:
        return self.engine.get_status_snapshot()

    def action(self, action_name: str) -> TupleStatusDict:
        act = action_name.strip().lower()
        if act == "lock_pilot":
            ok, msg = self.engine.lock_pilot()
        elif act == "reset_pilot":
            self.engine.reset_pilot()
            ok, msg = True, "Pilot kaydı sıfırlandı."
        elif act == "toggle_capture":
            self.engine.set_pilot_capture_mode(not self.engine._pilot_capture_mode)
            ok, msg = True, "Pilot kayıt modu değiştirildi."
        elif act == "toggle_tracking":
            ok, msg = self.engine.toggle_tracking()
        elif act == "trigger_rth":
            ok, msg = self.engine.trigger_rth()
        elif act == "cancel_rth":
            ok, msg = self.engine.cancel_rth("USER_CANCEL", emergency=True)
        elif act == "emergency_stop":
            ok, msg = self.engine.emergency_stop()
        elif act == "rotate_stream":
            deg = self.engine.rotate_stream()
            ok, msg = True, f"Ekran yönü {deg}° olarak ayarlandı."
        else:
            return {"ok": False, "message": f"Bilinmeyen komut: {action_name}", "status": 400}
        return {"ok": bool(ok), "message": msg, "status": 200 if ok else 400}

    def get_settings(self) -> dict:
        return {"schema": SETTINGS_SCHEMA, "values": self.engine.collect_settings_dict()}

    def post_settings(self, payload: Dict[str, Any]) -> dict:
        self.engine.apply_settings_dict(payload, save=True)
        return {"ok": True, "values": self.engine.collect_settings_dict()}

    def get_calibration(self) -> dict:
        return self.engine.get_calibration()

    def post_calibration(self, payload: Dict[str, Any]) -> dict:
        return {"ok": True, "calibration": self.engine.update_calibration(payload)}

    def system_shutdown(self) -> dict:
        return self.engine.shutdown_system(shutdown_executor=self.shutdown_executor)


TupleStatusDict = Dict[str, Any]


def create_app(
    engine: AutonomyEngine,
    shutdown_executor: Optional[Callable[[], Any]] = None,
):
    """Create FastAPI application for the offline Raspberry Pi control panel."""
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    handlers = WebHandlers(engine, shutdown_executor=shutdown_executor)
    app = FastAPI(title="DJI Neo Yer İstasyonu", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def get_index() -> HTMLResponse:
        return HTMLResponse(content=handlers.index_html())

    @app.get("/video_feed")
    async def get_video_feed() -> StreamingResponse:
        async def _frame_gen():
            import time as _time
            last_seq = -1
            last_sent_ts = 0.0
            while True:
                jpg = engine.get_latest_jpeg()
                cur_seq = engine.scrcpy._headless_frame_seq
                now_ts = _time.monotonic()
                if jpg is not None and (cur_seq != last_seq or (now_ts - last_sent_ts) >= 0.5):
                    last_seq = cur_seq
                    last_sent_ts = now_ts
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpg + b"\r\n"
                await asyncio.sleep(0.01)

        return StreamingResponse(
            _frame_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/status")
    async def get_status() -> JSONResponse:
        return JSONResponse(content=handlers.status())

    @app.post("/api/action/{action_name}")
    async def post_action(action_name: str) -> JSONResponse:
        res = handlers.action(action_name)
        if res.get("status", 200) >= 400:
            raise HTTPException(status_code=int(res["status"]), detail=res["message"])
        return JSONResponse(content={"ok": res["ok"], "message": res["message"]})

    @app.get("/api/settings")
    async def get_settings() -> JSONResponse:
        return JSONResponse(content=handlers.get_settings())

    @app.post("/api/settings")
    async def post_settings(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        return JSONResponse(content=handlers.post_settings(payload))

    @app.get("/api/calibration")
    async def get_calibration() -> JSONResponse:
        return JSONResponse(content=handlers.get_calibration())

    @app.post("/api/calibration")
    async def post_calibration(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
        return JSONResponse(content=handlers.post_calibration(payload))

    @app.post("/api/system/shutdown")
    async def post_system_shutdown() -> JSONResponse:
        return JSONResponse(content=handlers.system_shutdown())

    return app
