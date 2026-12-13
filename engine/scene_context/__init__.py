"""Optional Çevre Algısı (Scene Context) package — safe to remove entirely."""

from engine.scene_context.provider import (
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

__all__ = [
    "NullProvider",
    "SceneContext",
    "SceneContextGuard",
    "SceneContextProvider",
    "ScenePolygon",
    "get_provider",
    "list_providers",
    "load_configured_provider",
    "register_provider",
]
