"""Engine Module."""

from typing import override

from pyglm import glm

from mosaic.engine.platform.platform import Platform
from mosaic.engine.renderer.assets.cache import ModelCache, TextureCache
from mosaic.engine.renderer.assets.scene import Scene, SceneEntity
from mosaic.engine.renderer.renderer import Renderer
from mosaic.engine.renderer.vulkan_renderer.vulkan_renderer import VulkanRenderer
from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.lifecycle.runnable import Runnable
from mosaic.engine.utils.path_utils import important_directories


class Engine(Closable, Runnable):
    """Manage the application lifecycle and render loop."""

    def __init__(self) -> None:
        self._platform = Platform()
        # the composition layer owns the scene and its asset caches: the
        # scene is API-agnostic content data (no backend types), so it is
        # built here and borrowed by the renderer — a future backend's
        # renderer consumes the same scene (see multi-mesh-rendering.md §5)
        self._model_cache = ModelCache()
        self._texture_cache = TextureCache()
        self._scene = self._build_scene()
        self._renderer = Renderer(driver=VulkanRenderer(self._platform.backend, self._scene))

    def _build_scene(self) -> Scene:
        """
        Build the demo scene: two entities sharing one mesh.

        Both entities reference the same viking room Mesh object, so
        ScenePass uploads it once (a single vertex/index buffer pair) and
        draws it twice with different transforms and textures — the
        identity-based dedup in action. Assets go through the caches, so
        the same file loaded twice yields the same object.

        Transforms are static for now (animation writes entity.model per
        frame later).
        """
        # the cache returns the Model wrapper; the scene holds the inner
        # Mesh (pure geometry data) — both entities reference the same
        # object, which is what the pass deduplicates on
        mesh = self._model_cache.get(important_directories["models"] / "viking_room.obj").mesh
        room_texture = self._texture_cache.get(
            important_directories["textures"] / "viking_room.png"
        )
        alt_texture = self._texture_cache.get(important_directories["textures"] / "texture.jpg")

        return Scene(
            entities=[
                SceneEntity(mesh=mesh, texture=room_texture, model=glm.mat4(1.0)),
                # second copy of the same mesh: scaled down and offset so
                # both are visible from the default camera
                SceneEntity(
                    mesh=mesh,
                    texture=alt_texture,
                    model=glm.translate(
                        glm.scale(glm.mat4(1.0), glm.vec3(0.5)), glm.vec3(1.0, 0.0, 0.0)
                    ),
                ),
            ]
        )

    @override
    def run(self) -> None:
        """Run the render loop until the window is closed."""
        while not self._platform.window.should_close:
            self._platform.poll_events()

            size = self._platform.window.handle_resize()
            if size is not None:
                self._renderer.resize(width=size[0], height=size[1])

            self._renderer.run()

    @override
    def close(self) -> None:
        """Close the engine and clean up resources."""
        self._renderer.close()
        # the engine owns the CPU-side textures (via the cache): release
        # their pixel data now that the renderer (and its passes) are gone
        self._texture_cache.close()
        self._platform.close()
