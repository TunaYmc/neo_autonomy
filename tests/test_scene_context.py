"""Unit & removability tests for the optional Çevre Algısı (engine/scene_context) package."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.scene_context import (
    NullProvider,
    SceneContext,
    SceneContextGuard,
    SceneContextProvider,
    ScenePolygon,
    get_provider,
    list_providers,
    load_configured_provider,
    register_provider,
)


class _DummyRoadProvider(SceneContextProvider):
    name = "dummy_road"

    def process(self, frame, ts: float) -> SceneContext:
        return SceneContext(
            ts=ts,
            polygons=[ScenePolygon(kind="road", points=[(0.0, 2.0), (1.0, 8.0)], confidence=0.9)],
            provider_name=self.name,
            latency_ms=12.5,
        )


class TestSceneContext(unittest.TestCase):
    def test_null_provider_and_registry(self):
        self.assertIn("null", list_providers())
        p = get_provider("null")
        self.assertIsInstance(p, NullProvider)
        ctx = p.process(None, 123.4)
        self.assertEqual(ctx.polygons, [])
        self.assertEqual(ctx.provider_name, "null")

        register_provider("dummy_road", _DummyRoadProvider)
        p2 = get_provider("dummy_road")
        ctx2 = p2.process(None, 5.0)
        self.assertEqual(len(ctx2.polygons), 1)
        self.assertEqual(ctx2.polygons[0].kind, "road")

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(json.dumps({"provider": "dummy_road"}), encoding="utf-8")
            loaded = load_configured_provider(cfg)
            self.assertEqual(loaded.name, "dummy_road")

    def test_guard_auto_disable_latency_and_errors(self):
        g = SceneContextGuard(max_latency_ms=250.0, max_consecutive_overruns=3, max_errors=2)
        self.assertTrue(g.record_sample(100.0, ok=True))
        self.assertTrue(g.record_sample(280.0, ok=True))
        self.assertTrue(g.record_sample(290.0, ok=True))
        self.assertTrue(g.record_sample(120.0, ok=True))  # resets consecutive count
        self.assertFalse(g.disabled)

        self.assertTrue(g.record_sample(300.0, ok=True))
        self.assertTrue(g.record_sample(300.0, ok=True))
        self.assertFalse(g.record_sample(300.0, ok=True))
        self.assertTrue(g.disabled)
        self.assertEqual(g.disable_reason, "latency_overrun")

        g.reset()
        self.assertFalse(g.disabled)
        self.assertTrue(g.record_sample(10.0, ok=False))
        self.assertFalse(g.record_sample(10.0, ok=False))
        self.assertTrue(g.disabled)
        self.assertEqual(g.disable_reason, "error_threshold")

    def test_ws_payload_size_limit(self):
        many_polys = [
            ScenePolygon(kind="road", points=[(float(i), float(j)) for j in range(40)], confidence=0.8)
            for i in range(60)
        ]
        ctx = SceneContext(ts=1.0, polygons=many_polys, provider_name="dummy", latency_ms=5.0)
        payload = ctx.to_ws_payload(max_bytes=20480)
        self.assertEqual(payload["t"], "scene_context")
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(encoded), 20480)

    def test_application_works_when_scene_context_module_removed(self):
        # Simulate deletion of engine/scene_context by blocking imports
        with mock.patch.dict(sys.modules, {"engine.scene_context": None, "engine.scene_context.provider": None}):
            import engine.commands  # noqa: F401
            import server.security  # noqa: F401
            self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
