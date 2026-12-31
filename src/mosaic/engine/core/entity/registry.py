"""
Asset registry — the engine's resource table: unique IDs for scene resources.

Deep asset management (loading, dedup, lifetime) is the engine's job, never
the scene's: a scene declares *which files* it needs under readable string
IDs (``"room"``, ``"viking"``) and the registry loads them (through the
path-keyed caches), interns each ID to a small integer once, and resolves
names in both directions.

Why IDs instead of object references:

* scene code — and future scene *files* — reference resources by name:
  portable, readable, serializable. Object identity is an implementation
  detail.
* the engine hands integers (`mesh_ids`/`material_ids` arrays) to the
  numpy data layer, and the renderer indexes its GPU uploads by those
  integers instead of hashing Python object identities — the aliasing
  hazard of identity keys disappears with them.

Registration is eager: the file loads at registration time, so a bad path
fails at build time, never at first draw. Registering the same *file* under
two names is allowed — the cache guarantees one loaded asset shared by both
names. Materials are the exception to eager file loading: they declare
already-loaded resources (by texture name), so registration only interns
the description.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglm import glm

from mosaic.engine.renderer.assets.cache import ModelCache, TextureCache
from mosaic.engine.renderer.assets.cubemap import Cubemap
from mosaic.engine.renderer.assets.material import Material

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.texture import Texture


class AssetRegistry:
    """
    String-ID ↔ API-agnostic resource table, owned by the engine.

    Every registered model/texture gets a stable integer ID — its position
    in the resource list, so IDs are dense, small, and stable for the run.
    Scenes author with string IDs; the data layer and the renderer consume
    integers. The path-keyed caches underneath guarantee that the same file
    registered twice loads exactly once.
    """

    _model_cache: ModelCache
    _texture_cache: TextureCache
    # name → interned ID, and ID → resource. The lists are the ID space:
    # an ID is simply the resource's position in its list.
    _model_names: dict[str, int]
    _model_resources: list[Mesh]
    _texture_names: dict[str, int]
    _texture_resources: list[Texture]
    _material_names: dict[str, int]
    _material_resources: list[Material]
    # cubemaps follow the same ID space as everything above — an ID is the
    # cubemap's position in this list. The faces themselves live in the
    # texture cache (shared with plain textures, loaded once per file).
    _cubemap_names: dict[str, int]
    _cubemap_resources: list[Cubemap]

    def __init__(self) -> None:
        self._model_cache = ModelCache()
        self._texture_cache = TextureCache()
        self._model_names = {}
        self._model_resources = []
        self._texture_names = {}
        self._texture_resources = []
        self._material_names = {}
        self._material_resources = []
        self._cubemap_names = {}
        self._cubemap_resources = []

    def register_model(self, name: str, path: Path) -> int:
        """
        Register a model file under `name` and return its integer ID.

        The OBJ loads immediately (through the cache), so a bad path fails
        here, at build time. Registering the same `name` twice is an error —
        IDs must be unique; registering the same *file* under two names is
        fine (the cache shares the one loaded Mesh).
        """
        # the cache returns the Model wrapper; the registry holds the inner
        # Mesh (pure geometry data) — what the scene actually draws
        return self.register_mesh(name, self._model_cache.get(path).mesh)

    def register_mesh(self, name: str, mesh: Mesh) -> int:
        """
        Register an in-memory Mesh under `name` and return its integer ID.

        The escape hatch for procedural geometry that has no file to load
        (debug shapes like the cube light markers) — `register_model` is
        the file-backed path. Same contract: unique name, eager.
        """
        if name in self._model_names:
            error = f"a model is already registered under the ID {name!r}"
            raise ValueError(error)
        self._model_resources.append(mesh)
        resource_id = len(self._model_resources) - 1
        self._model_names[name] = resource_id
        return resource_id

    def register_texture(self, name: str, path: Path) -> int:
        """
        Register a texture file under `name` and return its integer ID.

        Same contract as `register_model`: eager load, unique name, one
        loaded asset shared by duplicate registrations of the same file.
        """
        if name in self._texture_names:
            error = f"a texture is already registered under the ID {name!r}"
            raise ValueError(error)
        self._texture_resources.append(self._texture_cache.get(path))
        resource_id = len(self._texture_resources) - 1
        self._texture_names[name] = resource_id
        return resource_id

    def register_material(
        self,
        name: str,
        albedo: str,
        base_color: glm.vec3 | None = None,
        emissive: glm.vec3 | None = None,
        *,
        normal_map: str | None = None,
        orm_map: str | None = None,
        emissive_map: str | None = None,
        roughness: float = 0.5,
        metallic: float = 0.0,
    ) -> int:
        """
        Register a material under `name` and return its integer ID.

        `albedo` is the *texture name* the material samples (it must already
        be registered — the albedo resolves to that texture's interned ID,
        the same integer space the renderer indexes GPU uploads by). The
        optional tint/emissive default to white/black.

        The optional map names (`normal_map`, `orm_map`, `emissive_map`)
        resolve to interned texture IDs the same way, or stay None for an
        unbound slot; `roughness`/`metallic` are the scalar factors (glTF
        semantics: they multiply the ORM map's channels when one is bound).
        """
        if name in self._material_names:
            error = f"a material is already registered under the ID {name!r}"
            raise ValueError(error)

        def map_id(texture_name: str | None) -> int | None:
            return None if texture_name is None else self.texture_id(texture_name)

        self._material_resources.append(
            Material(
                albedo_id=self.texture_id(albedo),
                base_color=glm.vec3(1.0, 1.0, 1.0) if base_color is None else base_color,
                emissive=glm.vec3(0.0, 0.0, 0.0) if emissive is None else emissive,
                normal_map_id=map_id(normal_map),
                orm_map_id=map_id(orm_map),
                emissive_map_id=map_id(emissive_map),
                roughness=roughness,
                metallic=metallic,
            )
        )
        resource_id = len(self._material_resources) - 1
        self._material_names[name] = resource_id
        return resource_id

    def register_cubemap(self, name: str, face_paths: Sequence[Path]) -> int:
        """
        Register a cubemap under `name` and return its integer ID.

        `face_paths` are the six face images in cube order (+X, -X, +Y,
        -Y, +Z, -Z) — the order the GPU's direction-to-face math expects.
        Each face loads through the shared texture cache (one loaded image
        per file, same as plain textures), and the faces must share one
        size (a cubemap is a single GPU image with six layers).
        """
        if name in self._cubemap_names:
            error = f"a cubemap is already registered under the ID {name!r}"
            raise ValueError(error)
        faces = [self._texture_cache.get(path) for path in face_paths]
        cubemap = Cubemap(faces)
        self._cubemap_resources.append(cubemap)
        resource_id = len(self._cubemap_resources) - 1
        self._cubemap_names[name] = resource_id
        return resource_id

    @staticmethod
    def _require_id(kind: str, names: dict[str, int], name: str) -> int:
        """The interned ID for `name`, failing loudly when unregistered."""
        resource_id = names.get(name)
        if resource_id is None:
            error = f"no {kind} is registered under the ID {name!r}"
            raise ValueError(error)
        return resource_id

    def mesh_id(self, name: str) -> int:
        """
        The interned integer ID registered under `name`.

        The data layer's lookup (EntityStore.place resolves names once and
        keeps only integers afterwards); a typo fails loudly here.
        """
        return self._require_id("model", self._model_names, name)

    def texture_id(self, name: str) -> int:
        """The interned texture ID registered under `name` (see `mesh_id`)."""
        return self._require_id("texture", self._texture_names, name)

    def material_id(self, name: str) -> int:
        """The interned material ID registered under `name` (see `mesh_id`)."""
        return self._require_id("material", self._material_names, name)

    def mesh(self, name: str) -> Mesh:
        """The Mesh registered under `name`; a typo fails loudly at build time."""
        return self._model_resources[self.mesh_id(name)]

    def texture(self, name: str) -> Texture:
        """The Texture registered under `name` (see `mesh`)."""
        return self._texture_resources[self.texture_id(name)]

    def material(self, name: str) -> Material:
        """The Material registered under `name` (see `mesh`)."""
        return self._material_resources[self.material_id(name)]

    def cubemap_id(self, name: str) -> int:
        """The interned cubemap ID registered under `name` (see `mesh_id`)."""
        return self._require_id("cubemap", self._cubemap_names, name)

    def cubemap(self, name: str) -> Cubemap:
        """The Cubemap registered under `name` (see `mesh`)."""
        return self._cubemap_resources[self.cubemap_id(name)]

    def cubemap_at(self, resource_id: int) -> Cubemap:
        """The Cubemap behind an interned integer ID (see `mesh_at`)."""
        return self._cubemap_resources[resource_id]

    def cubemaps(self) -> Sequence[Cubemap]:
        """
        Every registered cubemap, in ID order.

        The renderer uploads all of them (SceneGpuAssets), the same way it
        uploads every mesh and texture it is handed — the registry is the
        resource table, not a per-scene view of it.
        """
        return self._cubemap_resources

    def mesh_at(self, resource_id: int) -> Mesh:
        """The Mesh behind an interned integer ID (the renderer's lookup)."""
        return self._model_resources[resource_id]

    def texture_at(self, resource_id: int) -> Texture:
        """The Texture behind an interned integer ID (see `mesh_at`)."""
        return self._texture_resources[resource_id]

    def material_at(self, resource_id: int) -> Material:
        """The Material behind an interned integer ID (see `mesh_at`)."""
        return self._material_resources[resource_id]

    def close(self) -> None:
        """Close every cached CPU texture (releases the pixel data)."""
        self._texture_cache.close()
