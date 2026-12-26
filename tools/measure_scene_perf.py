#!/usr/bin/env python3
"""Faz 0 / Faz 4 performans ölçüm betiği (motor dt, inference, MJPEG encode CPU/RAM)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * pct))))
    return float(s[idx])


def poll_diag(base_url: str, cookie: str, samples: int, interval: float) -> Dict[str, Any]:
    cpu_vals: List[float] = []
    ram_vals: List[float] = []
    enc_vals: List[float] = []
    fps_vals: List[float] = []
    clients_vals: List[int] = []

    for _ in range(samples):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/diag",
            headers={"Cookie": cookie} if cookie else {},
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        sys_blk = data.get("system") or {}
        vid_blk = data.get("preview") or {}
        cpu_vals.append(float(sys_blk.get("proc_cpu_pct", 0.0)))
        ram_vals.append(float(sys_blk.get("proc_ram_mb", 0.0)))
        enc_vals.append(float(vid_blk.get("encode_ms", 0.0)))
        fps_vals.append(float(vid_blk.get("preview_fps", 0.0)))
        clients_vals.append(int(vid_blk.get("clients", 0)))
        time.sleep(interval)

    return {
        "samples": samples,
        "cpu_avg_pct": round(sum(cpu_vals) / max(1, len(cpu_vals)), 2),
        "cpu_p95_pct": round(percentile(cpu_vals, 0.95), 2),
        "ram_avg_mb": round(sum(ram_vals) / max(1, len(ram_vals)), 2),
        "encode_avg_ms": round(sum(enc_vals) / max(1, len(enc_vals)), 2),
        "preview_fps_avg": round(sum(fps_vals) / max(1, len(fps_vals)), 2),
        "clients_max": max(clients_vals) if clients_vals else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Neo Autonomy Sahne Görünümü performans ölçüm betiği")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Sunucu adresi")
    parser.add_argument("--cookie", default="", help="Oturum çerezi (neo_session=...)")
    parser.add_argument("--samples", type=int, default=10, help="Örnek sayısı")
    parser.add_argument("--interval", type=float, default=0.5, help="Örnek aralığı (sn)")
    args = parser.parse_args()

    try:
        res = poll_diag(args.url, args.cookie, args.samples, args.interval)
    except Exception as exc:
        print(f"[MEASURE-ERR] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
