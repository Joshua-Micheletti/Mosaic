"""Vulkan per-frame synchronization resources."""

from ctypes import byref
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain


class VulkanFrameSync(Closable):
    """Manage semaphores and fences used by the backend frame loop."""

    _device: VulkanDevice
    _gpu_objects: GpuObjects
    _image_available_semaphores: list[vk.VkSemaphore]
    _in_flight_fences: list[vk.VkFence]
    _render_finished_semaphores: list[vk.VkSemaphore]
    _current_frame: int
    _MAX_FRAMES_IN_FLIGHT: int

    @property
    def image_available_semaphores(self) -> list[vk.VkSemaphore]:
        return self._image_available_semaphores

    @property
    def in_flight_fences(self) -> list[vk.VkFence]:
        return self._in_flight_fences

    @property
    def render_finished_semaphores(self) -> list[vk.VkSemaphore]:
        return self._render_finished_semaphores

    @property
    def current_frame(self) -> int:
        return self._current_frame

    def __init__(
        self, device: VulkanDevice, swapchain: VulkanSwapchain, max_frames_in_flight: int = 2
    ) -> None:
        self._device = device
        # every semaphore/fence is registered here, so close() destroys them
        # all without a hand-written list (they have no dependencies)
        self._gpu_objects = GpuObjects(device.device)
        self._MAX_FRAMES_IN_FLIGHT = max_frames_in_flight
        self._create_sync_objects(swapchain)

    def advance_frame(self) -> None:
        """Advance the frame slot."""
        self._current_frame = (self._current_frame + 1) % self._MAX_FRAMES_IN_FLIGHT

    @override
    def close(self) -> None:
        """Destroy synchronization resources."""
        self._gpu_objects.close()

    def _create_sync_objects(self, swapchain: VulkanSwapchain) -> None:
        # per in-flight frame:
        # - image_available semaphore: signaled by vkAcquireNextImageKHR once
        #   the swapchain image can be rendered to
        # - in_flight fence: signaled by the GPU when frame N's work is done;
        #   created pre-signaled so the very first vkWaitForFences passes
        self._image_available_semaphores = []
        self._in_flight_fences = []
        semaphore_info = vk.VkSemaphoreCreateInfo()
        fence_info = vk.VkFenceCreateInfo(
            flags=vk.VkFenceCreateFlagBits.VK_FENCE_CREATE_SIGNALED_BIT
        )

        for _ in range(self._MAX_FRAMES_IN_FLIGHT):
            image_available = vk.VkSemaphore()
            fence = vk.VkFence()
            check(
                self._device.device.vkCreateSemaphore(semaphore_info, None, byref(image_available)),
                "vkCreateSemaphore",
            )
            check(
                self._device.device.vkCreateFence(fence_info, None, byref(fence)),
                "vkCreateFence",
            )
            self._image_available_semaphores.append(image_available)
            self._in_flight_fences.append(fence)
            self._gpu_objects.add(
                image_available,
                lambda handle: self._device.device.vkDestroySemaphore(handle, None),
            )
            self._gpu_objects.add(
                fence, lambda handle: self._device.device.vkDestroyFence(handle, None)
            )

        # per swapchain image: signaled when rendering into that image is
        # finished, waited on by the presentation engine before showing it
        self._render_finished_semaphores = []
        for _ in swapchain.swapchain_images:
            semaphore = vk.VkSemaphore()
            check(
                self._device.device.vkCreateSemaphore(semaphore_info, None, byref(semaphore)),
                "vkCreateSemaphore",
            )
            self._render_finished_semaphores.append(semaphore)
            self._gpu_objects.add(
                semaphore,
                lambda handle: self._device.device.vkDestroySemaphore(handle, None),
            )

        self._current_frame = 0
