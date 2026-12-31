"""Vulkan rendering implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.platform.backend.vulkan.vulkan_backend import DrawFrameStatus
from mosaic.engine.renderer.render_driver import RenderDriver
from mosaic.engine.renderer.vulkan_renderer.passes.scene_pass import ScenePass
from mosaic.engine.renderer.vulkan_renderer.passes.sky_pass import SkyPass
from mosaic.engine.renderer.vulkan_renderer.present_targets import PresentTargets
from mosaic.engine.renderer.vulkan_renderer.render_targets import RenderTargets
from mosaic.engine.renderer.vulkan_renderer.scene_gpu_assets import SceneGpuAssets
from mosaic.engine.renderer.vulkan_renderer.vulkan_command_pool import VulkanCommandPool
from mosaic.engine.utils.config import get_config
from mosaic.engine.utils.telemetry.performance import measure_call
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.timestamps import TimestampProfiler

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.engine.core.camera.camera import Camera
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.core.light import Light
    from mosaic.engine.platform.backend.vulkan.vulkan_backend import VulkanBackend
    from mosaic.engine.renderer.vulkan_renderer.vulkan_cubemap import VulkanCubemap
    from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage

logger = logging.getLogger(__name__)


class VulkanRenderer(RenderDriver):
    """Record configured render stages and ask the backend to present each frame."""

    def __init__(
        self,
        backend: VulkanBackend,
        store: EntityStore,
        registry: AssetRegistry,
        camera: Camera,
        lights: Sequence[Light],
        sky_cubemap_name: str | None = None,
    ) -> None:
        self._backend = backend
        self._command_pool = VulkanCommandPool(
            backend.device, len(backend.swapchain.swapchain_images)
        )
        # the entity store, the resource table and the camera are borrowed
        # from the composition layer (Engine), not built here: they are
        # API-agnostic data (no backend types) and must survive pass
        # recreation (see scene-ownership.md)
        self._store = store
        self._registry = registry
        # the camera is borrowed from the Engine the same way: backend-agnostic
        # state (orientation + view/projection matrices) that the passes read
        # each frame in update() — no shader changes, the UBO already carries
        # view/proj per draw
        self._camera = camera
        # the scene's lights are borrowed the same way; the passes repack
        # them into their per-image lights UBOs each frame
        self._lights = lights
        # the GPU uploads of the referenced meshes/textures are owned here,
        # not by the passes: they depend only on the device, so they survive
        # pass recreation (resize) instead of being re-uploaded, and every
        # pass drawing the scene shares them (see SceneGpuAssets)
        self._gpu_assets = SceneGpuAssets(
            store, registry, backend.device, self._command_pool.command_pool
        )
        # the sky cubemap upload is resolved through the registry here (the
        # scene declares it by name; see Scene.sky_cubemap_name) and then
        # borrowed by the sky pass — it is scene content, uploaded once
        self._sky_cubemap: VulkanCubemap | None = None
        if sky_cubemap_name is not None:
            cubemap_id = registry.cubemap_id(sky_cubemap_name)
            self._sky_cubemap = self._gpu_assets.cubemap_for(cubemap_id)
        # the frame's depth/MSAA attachments live here (renderer-owned,
        # shared by every pass that records into them — see render_targets.py);
        # they are extent-sized, so resize() rebuilds them with the passes
        self._targets = RenderTargets(backend.device, backend.swapchain)
        self._passes = self._build_passes()
        # per-pass GPU timing (see TimestampProfiler): one timestamp pair per
        # pass per swapchain image, bracketing each stage inside the command
        # buffers recorded below
        self._profiler: TimestampProfiler | None = None
        self._create_profiler()
        self._record_command_buffers()

    def _build_passes(self) -> list[RenderStage]:
        """
        Build the render-stage list for the current swapchain, in record order.

        The order *is* the frame: the scene clears the attachments and draws
        the world, the sky draws over whatever depth the world left visible
        (same attachments, second rendering instance), and PresentTargets
        resolves (MSAA) and hands the swapchain image to the presentation
        engine. The sky pass exists only when the scene declared a sky.
        """
        passes: list[RenderStage] = [
            ScenePass(
                self._backend.device,
                self._backend.swapchain,
                self._targets,
                self._store,
                self._registry,
                self._gpu_assets,
                self._camera,
                self._lights,
            )
        ]
        if self._sky_cubemap is not None:
            passes.append(
                SkyPass(
                    self._backend.device,
                    self._backend.swapchain,
                    self._targets,
                    self._camera,
                    self._command_pool.command_pool,
                    self._sky_cubemap,
                )
            )
        passes.append(
            PresentTargets(
                self._backend.device,
                self._backend.swapchain,
                self._targets,
            )
        )
        return passes

    def _create_profiler(self) -> None:
        """
        Create the GPU timestamp profiler for the current pass set.

        One query pair per pass per swapchain image. Only created when
        ``--performance-metrics`` is on: the query pool allocation and the
        per-frame readback are pure profiler overhead otherwise.
        """
        if get_config().performance_metrics:
            self._profiler = TimestampProfiler(
                self._backend.device,
                2 * len(self._passes) * len(self._backend.swapchain.swapchain_images),
            )

    @override
    def run(self) -> None:
        """Render and present one frame."""
        # report the last completed frames' per-pass GPU times before this
        # frame's work is submitted (non-blocking readback — never stalls)
        self._log_gpu_pass_times()
        result = self._backend.draw_frame(
            self._command_pool.command_buffers,
            self._update_render_stages,
            self._record_render_stages,  # re-record after update
        )

        if result == DrawFrameStatus.RECREATE_SWAPCHAIN:
            self.resize()

    @override
    def close(self) -> None:
        """Release renderer resources while the Vulkan device is alive."""
        self._backend.wait_idle()
        # teardown in reverse creation order: the passes go first (they
        # record against the GPU assets and the render targets), then the
        # profiler, then the targets (which the passes read), then the GPU
        # asset uploads, and finally the command pool. The store and the
        # registry are borrowed, not owned here — their owner (Engine)
        # releases them.
        for render_stage in reversed(self._passes):
            render_stage.close()
        # the profiler was created after the passes, so it goes first here;
        # its query slots are only referenced by the command buffers (which
        # die with the pool below), and wait_idle() above guarantees nothing
        # is still executing against them
        if self._profiler is not None:
            self._profiler.close()
        self._targets.close()
        self._gpu_assets.close()
        self._command_pool.close()

    @override
    def resize(self) -> None:
        """
        Adopt the swapchain's new extent, keeping the passes alive.

        Ownership story: the renderer owns everything extent-dependent —
        swapchain, command pool, render targets, the recorded command
        buffers — while each pass owns everything extent-independent
        (pipeline, descriptor state, UBOs, uploads). A resize therefore
        tears down only the renderer-owned half: the swapchain is recreated,
        the pool and targets are rebuilt for the new extent, and every pass
        re-points its two borrowed references (see RenderStage.retarget)
        instead of being destroyed and rebuilt.

        One exception: passes size per-image state (descriptor sets, UBO
        rings) by the swapchain's image count, and a recreated swapchain is
        allowed to report a different one. When that happens the passes'
        sizing would be wrong, so they fall back to a full teardown and
        rebuild. The GPU asset uploads survive either way — they depend
        only on the device, never the swapchain.
        """
        self._backend.wait_for_framebuffer()
        self._backend.wait_idle()
        # the query pool goes with the old command buffers: wait_idle() above
        # drained every frame, so nothing references its slots anymore
        if self._profiler is not None:
            self._profiler.close()
            self._profiler = None
        self._command_pool.close()

        old_image_count = len(self._backend.swapchain.swapchain_images)
        self._backend.recreate_swapchain()
        # the targets cannot outlive the swapchain they were sized against
        # (see RenderTargets), so they go with it — before or after the
        # passes depend on either, nothing records in between
        self._targets.close()
        self._command_pool = VulkanCommandPool(
            self._backend.device, len(self._backend.swapchain.swapchain_images)
        )
        # the same store and GPU assets (and the sky cubemap upload) feed
        # the passes unchanged; only the targets are rebuilt for the extent
        self._targets = RenderTargets(self._backend.device, self._backend.swapchain)

        if len(self._backend.swapchain.swapchain_images) == old_image_count:
            # the common path: every pass survives, re-pointed at the new
            # swapchain and targets
            for render_stage in self._passes:
                render_stage.retarget(self._backend.swapchain, self._targets)
        else:
            # rare: the driver chose a different image count, so the
            # per-image arrays inside the passes are mis-sized — rebuild
            # them wholesale against the new swapchain
            for render_stage in reversed(self._passes):
                render_stage.close()
            self._passes = self._build_passes()

        # the profiler brackets one pair per pass per image, and the pass
        # set's shape can change on the rebuild path (e.g. the sky pass
        # appearing/disappearing), so it is recreated either way
        self._create_profiler()

        self._record_command_buffers()

    def _record_command_buffers(self) -> None:
        # One command buffer per swapchain image. The same per-image
        # recorder serves the per-frame re-record path (see
        # _record_render_stages), so the startup and per-frame recordings
        # can never drift apart.
        for image_index in range(len(self._command_pool.command_buffers)):
            self._record_command_buffer(image_index)

    def _record_command_buffer(self, image_index: int) -> None:
        """
        Reset, record every pass into, and end one image's command buffer.

        Called once per image at construction/resize, and again per frame
        after update() (push constants are baked into the command buffer at
        record time, so per-frame push-data changes need a fresh recording).
        Resetting a freshly allocated buffer is valid — the spec allows it
        from any state other than pending — so both callers share this body.
        """
        command_buffer = self._command_pool.command_buffers[image_index]
        check(
            self._backend.device.device.vkResetCommandBuffer(command_buffer, 0),
            "vkResetCommandBuffer",
        )
        check(
            self._backend.device.device.vkBeginCommandBuffer(
                command_buffer, vk.VkCommandBufferBeginInfo()
            ),
            "vkBeginCommandBuffer",
        )

        # query layout: [image][pass][begin, end] — one contiguous pool.
        # Every execution must find its query slots reset (Vulkan requires
        # it between uses); resetting at the head of the command buffer
        # makes each run reset exactly its own image's slots.
        stride = 2 * len(self._passes)
        if self._profiler is not None:
            self._profiler.reset(command_buffer, image_index * stride, stride)

        for pass_index, render_stage in enumerate(self._passes):
            # each image's command buffer writes only its own slots, and
            # an image is never in flight with itself, so the timestamps
            # need no extra synchronization (see TimestampProfiler). The
            # measure_call below measures the CPU cost of recording the
            # pass, not its GPU execution (the timestamp bracket does that)
            base = image_index * stride + 2 * pass_index
            if self._profiler is not None:
                self._profiler.begin(command_buffer, base)

            measure_call(
                f"{type(render_stage).__name__}.record",
                render_stage.record,
                command_buffer,
                image_index,
            )

            if self._profiler is not None:
                self._profiler.end(command_buffer, base + 1)

        check(
            self._backend.device.device.vkEndCommandBuffer(command_buffer),
            "vkEndCommandBuffer",
        )

    def _update_render_stages(self, image_index: int) -> None:
        for render_pass in self._passes:
            # update() is a pass's only per-frame CPU cost — timing it per
            # image keeps the profiling at the chokepoint every pass shares,
            # so new passes are measured without touching them
            measure_call(
                f"{type(render_pass).__name__}.update",
                render_pass.update,
                image_index,
            )

    def _record_render_stages(self, image_index: int) -> None:
        """
        Re-record the acquired image's command buffer after update().

        Push constants are baked into the command buffer at record time, so
        the per-frame refresh of the entity push rows (ScenePass.update) has
        to be followed by a fresh recording for the new values to reach the
        GPU. The backend calls this right after update() and before the
        submit; the frame fence guarantees the previous execution of this
        buffer has finished, so the reset is race-free.
        """
        self._record_command_buffer(image_index)

    def _log_gpu_pass_times(self) -> None:
        """
        Log each pass's last completed GPU execution time (INFO level).

        The read is non-blocking and availability-filtered (see
        TimestampProfiler): slots whose newest write is still in flight
        report None and are skipped, so every number shown comes from a
        finished execution — one or two frames old, the price of measuring
        the GPU without ever stalling it to do so.
        """
        profiler = self._profiler
        if profiler is None:
            return

        pass_count = len(self._passes)
        stride = 2 * pass_count  # [begin, end] pair per pass
        image_count = len(self._backend.swapchain.swapchain_images)
        ticks = profiler.read_ticks(0, stride * image_count)

        for image_index in range(image_count):
            parts: list[str] = []
            available = False
            for pass_index, render_stage in enumerate(self._passes):
                base = image_index * stride + 2 * pass_index
                start, stop = ticks[base], ticks[base + 1]
                name = type(render_stage).__name__
                if start is None or stop is None:
                    parts.append(f"{name}=n/a")
                else:
                    available = True
                    parts.append(f"{name}={profiler.to_ms(stop - start):.3f} ms")
            # images whose newest frame has not finished yet read all n/a —
            # only report the ones with at least one completed result
            if available:
                logger.info("GPU img=%d: %s", image_index, ", ".join(parts))
