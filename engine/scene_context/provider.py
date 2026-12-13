"""Removable, lazy-loaded SceneContext (Çevre Algısı) provider interface & guard."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type


@dataclass(frozen=True)
class ScenePolygon:
    """2D/ground polygon representing road, sidewalk, building, or tree region."""

    kind: str  # "road" | "building" | "tree" | "ground"
    points: List[Tuple[float, float]]
    confidence: float = 1.0


@dataclass
class SceneContext:
    """Output of a SceneContextProvider for a single video frame."""

    ts: float = 0.0
    polygons: List[ScenePolygon] = field(default_factory=list)
    provider_name: str = "null"
    latency_ms: float = 0.0

    def to_ws_payload(self, max_bytes: int = 20480) -> Dict[str, Any]:
        """Serialize into a compact WS event payload capped at max_bytes."""
        polys = [
            {
                "kind": p.kind,
                "pts": [[round(float(x), 3), round(float(y), 3)] for x, y in p.points],
                "conf": round(float(p.confidence), 2),
            }
            for p in self.polygons
        ]
        payload: Dict[str, Any] = {
            "t": "scene_context",
            "ts": round(float(self.ts), 3),
            "provider": self.provider_name,
            "polygons": polys,
        }
        while len(json.dumps(payload, separators=(",", ":")).encode("utf-8")) > max_bytes and polys:
            polys.pop()
        return payload


class SceneContextProvider(ABC):
    """Abstract base class for optional road/building/tree perception backends."""

    name: str = "base"

    @abstractmethod
    def process(self, frame: Any, ts: float) -> SceneContext:
        """Process a BGR frame and return extracted SceneContext."""


class NullProvider(SceneContextProvider):
    """Default no-op provider when Çevre Algısı is disabled."""

    name = "null"

    def process(self, frame: Any, ts: float) -> SceneContext:
        return SceneContext(ts=float(ts), polygons=[], provider_name=self.name, latency_ms=0.0)


class SceneContextGuard:
    """Pure-logic auto-disable guard for latency overruns and runtime errors."""

    def __init__(
        self,
        max_latency_ms: float = 250.0,
        max_consecutive_overruns: int = 5,
        max_errors: int = 3,
    ) -> None:
        self.max_latency_ms = float(max_latency_ms)
        self.max_consecutive_overruns = max(1, int(max_consecutive_overruns))
        self.max_errors = max(1, int(max_errors))
        self.consecutive_overruns: int = 0
        self.error_count: int = 0
        self.disabled: bool = False
        self.disable_reason: Optional[str] = None

    def record_sample(self, latency_ms: float, ok: bool = True) -> bool:
        """Record a processing sample. Returns True if provider remains enabled."""
        if self.disabled:
            return False
        if not ok:
            self.error_count += 1
            if self.error_count >= self.max_errors:
                self.disabled = True
                self.disable_reason = "error_threshold"
                return False
            return True
        if float(latency_ms) > self.max_latency_ms:
            self.consecutive_overruns += 1
            if self.consecutive_overruns >= self.max_consecutive_overruns:
                self.disabled = True
                self.disable_reason = "latency_overrun"
                return False
        else:
            self.consecutive_overruns = 0
        return True

    def reset(self) -> None:
        self.consecutive_overruns = 0
        self.error_count = 0
        self.disabled = False
        self.disable_reason = None


_REGISTRY: Dict[str, Type[SceneContextProvider]] = {
    "null": NullProvider,
}


def register_provider(name: str, cls: Type[SceneContextProvider]) -> None:
    _REGISTRY[str(name).strip().lower()] = cls


def list_providers() -> List[str]:
    return sorted(_REGISTRY.keys())


def get_provider(name: str) -> SceneContextProvider:
    key = str(name or "null").strip().lower()
    cls = _REGISTRY.get(key, NullProvider)
    return cls()


def load_configured_provider(config_path: Optional[Path] = None) -> SceneContextProvider:
    p = config_path or (Path(__file__).resolve().parent / "config.json")
    name = "null"
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            name = str(data.get("provider", "null"))
    except Exception:
        name = "null"
    return get_provider(name)
