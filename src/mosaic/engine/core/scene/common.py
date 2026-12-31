"""
Engine-provided scene building blocks.

Only things the *engine* ships and every scene may share belong here —
right now that's the placeholder skybox. Asset bundles a scene author
picks (models, textures, materials) stay in the scene itself: this is a
general-purpose engine, scenes are user content, and each one imports its
own assets. A helper that exists to load one specific bundle would just
hide content that belongs in the scene.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.core.entity.registry import AssetRegistry

# the face order register_cubemap expects: +X, -X, +Y, -Y, +Z, -Z
SKY_FACE_NAMES = ("px", "nx", "py", "ny", "pz", "nz")


def register_sky(assets: AssetRegistry, name: str = "sky") -> None:
    """
    Register the placeholder skybox cubemap under `name`.

    Six procedural gradient faces (+X, -X, +Y, -Y, +Z, -Z); the sky pass
    draws them behind the world for whatever scene declares this cubemap.
    """
    sky_dir = important_directories["textures"] / "skybox"
    assets.register_cubemap(name, [sky_dir / f"{face}.png" for face in SKY_FACE_NAMES])
