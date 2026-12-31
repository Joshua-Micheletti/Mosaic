"""Vulkan Device Module."""

import logging
from ctypes import byref, c_char_p, c_float, c_uint32, c_void_p, cast, pointer
from typing import override

import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.debug import check

logger = logging.getLogger(__name__)


class VulkanDevice(Closable):
    """Vulkan Device Class."""

    _physical_device: vk.VkPhysicalDevice
    _device: vk.Device

    _graphics_family: int
    _graphics_queue: vk.VkQueue

    _present_family: int
    _present_queue: vk.VkQueue

    _memory_properties: vk.VkPhysicalDeviceMemoryProperties
    _physical_device_properties: vk.VkPhysicalDeviceProperties

    @property
    def physical_device(self) -> vk.VkPhysicalDevice:
        return self._physical_device

    @property
    def device(self) -> vk.Device:
        return self._device

    @property
    def graphics_family(self) -> int:
        return self._graphics_family

    @property
    def graphics_queue(self) -> vk.VkQueue:
        return self._graphics_queue

    @property
    def present_family(self) -> int:
        return self._present_family

    @property
    def present_queue(self) -> vk.VkQueue:
        return self._present_queue

    @property
    def memory_properties(self) -> vk.VkPhysicalDeviceMemoryProperties:
        return self._memory_properties

    @property
    def physical_device_properties(self) -> vk.VkPhysicalDeviceProperties:
        return self._physical_device_properties

    def __init__(self, instance: vk.Instance, surface: vk.VkSurfaceKHR) -> None:
        self._instance = instance
        self._pick_physical_device(instance, surface)
        self._create_logical_device(instance)

    @override
    def close(self) -> None:
        """Close the device."""
        self._device.vkDestroyDevice(None)

    def find_supported_format(
        self,
        candidates: list[vk.VkFormat],
        tiling: vk.VkImageTiling,
        features: vk.VkFormatFeatureFlagBits,
    ) -> vk.VkFormat:
        """
        Utility for finding a supported format in the physical device.

        Args:
            candidates (list[vk.VkFormat]): List of available formats to choose from
            tiling (vk.VkImageTiling): How the tiling is set for the format
            features (vk.VkFormatFeatureFlagBits): Feature flags the format must
            support under the given tiling

        Raises:
            ValueError: If the tiling provided isn't in the available options
            RuntimeError: If no supported format was found

        Returns:
            vk.VkFormat: The best fit for a supported format

        """
        if tiling not in (
            vk.VkImageTiling.VK_IMAGE_TILING_LINEAR,
            vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
        ):
            error = f"Unsupported image tiling: {tiling}"
            raise ValueError(error)

        for format_candidate in candidates:
            props = vk.VkFormatProperties()
            self._instance.vkGetPhysicalDeviceFormatProperties(
                self._physical_device, format_candidate, byref(props)
            )

            if tiling == vk.VkImageTiling.VK_IMAGE_TILING_LINEAR:
                supported_features = props.linearTilingFeatures
            else:
                supported_features = props.optimalTilingFeatures

            if (supported_features & features) == features:
                return format_candidate

        error = "No candidate format supports the requested tiling and features"
        raise RuntimeError(error)

    def _pick_physical_device(self, instance: vk.Instance, surface: vk.VkSurfaceKHR) -> None:
        # enumerate twice: first call fills in the device count, second fills the array
        count = c_uint32(0)
        instance.vkEnumeratePhysicalDevices(byref(count), None)
        if count.value == 0:
            error = "No Vulkan-capable GPU found"
            raise RuntimeError(error)
        devices = (vk.VkPhysicalDevice * count.value)()
        instance.vkEnumeratePhysicalDevices(byref(count), devices)

        # pick the best device that can both render and present to the surface
        best = None
        for pd in devices:
            gfx, present = self._find_queue_families(pd, instance, surface)
            if gfx is None or present is None:
                continue
            props = vk.VkPhysicalDeviceProperties()
            instance.vkGetPhysicalDeviceProperties(pd, props)
            # VK_MAKE_VERSION(1, 3, 0): the engine requires Vulkan 1.3
            if props.apiVersion < ((1 << 22) | (3 << 12)):
                continue
            # prefer a discrete GPU over integrated ones when several qualify
            score = (
                2
                if props.deviceType == vk.VkPhysicalDeviceType.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                else 1
            )
            if best is None or score > best[0]:
                best = (score, pd, gfx, present, props.deviceName.decode(errors="ignore"))

        if best is None:
            error = "No Vulkan 1.3 GPU with both graphics and present support found"
            raise RuntimeError(error)

        _, pd, gfx, present, name = best
        self._physical_device, self._graphics_family, self._present_family = pd, gfx, present

        self._memory_properties = vk.VkPhysicalDeviceMemoryProperties()
        instance.vkGetPhysicalDeviceMemoryProperties(
            self._physical_device,
            byref(self._memory_properties),
        )

        self._physical_device_properties = vk.VkPhysicalDeviceProperties()
        instance.vkGetPhysicalDeviceProperties(
            self._physical_device,
            byref(self._physical_device_properties),
        )

        logger.info("Using GPU: %s (graphics family=%s, present family=%s)", name, gfx, present)

        # startup visibility for push-constant budgets: the spec minimum is
        # 128 bytes and the engine's per-draw material block (MaterialPush
        # in renderer/vulkan_renderer/ubo.py, 112 bytes) must fit — the log
        # makes any tighter adapter limit obvious early instead of failing
        # at pipeline creation. (No import of ubo.py here: platform must
        # not depend on the renderer layer.)
        logger.info(
            "maxPushConstantsSize: %d bytes (spec minimum: 128)",
            self._physical_device_properties.limits.maxPushConstantsSize,
        )

    def _create_logical_device(self, instance: vk.Instance) -> None:
        # one VkDeviceQueueCreateInfo per *unique* family index is required by
        # the spec; a set collapses graphics == present into a single entry
        unique_families = {self._graphics_family, self._present_family}
        priority = c_float(1.0)
        queue_infos = [
            vk.VkDeviceQueueCreateInfo(
                queueFamilyIndex=fam, queueCount=1, pQueuePriorities=pointer(priority)
            )
            for fam in unique_families
        ]
        queue_infos_arr = (vk.VkDeviceQueueCreateInfo * len(queue_infos))(*queue_infos)

        device_extensions = [b"VK_KHR_swapchain"]
        ext_arr = (c_char_p * len(device_extensions))(*device_extensions)
        features = vk.VkPhysicalDeviceFeatures()  # extended with samplerAnisotropy below

        # enable vulkan 1.3 features for synchronization2 and dynamic rendering,
        # 1.1 features for shaderDrawParameters, and 1.2 features for
        # hostQueryReset (timestamp profiling resets its query pool from the
        # host before the first command-buffer execution; see
        # utils/vulkan/timestamps.py). In the current headers hostQueryReset
        # lives in the 1.2 features struct, *not* the 1.1 one — the 1.1 struct
        # was trimmed during the 1.4 spec revision.
        supported_13 = vk.VkPhysicalDeviceVulkan13Features()
        supported_11 = vk.VkPhysicalDeviceVulkan11Features(
            pNext=cast(pointer(supported_13), c_void_p)
        )
        supported_12 = vk.VkPhysicalDeviceVulkan12Features(
            pNext=cast(pointer(supported_11), c_void_p), hostQueryReset=vk.VK_TRUE
        )
        supported_features = vk.VkPhysicalDeviceFeatures2(
            pNext=cast(pointer(supported_12), c_void_p)
        )
        instance.vkGetPhysicalDeviceFeatures2(self._physical_device, supported_features)

        if not supported_11.shaderDrawParameters:
            error = "Selected GPU does not support shaderDrawParameters"
            raise RuntimeError(error)
        if not supported_13.synchronization2 or not supported_13.dynamicRendering:
            error = "Selected GPU does not support synchronization2 and dynamicRendering"
            raise RuntimeError(error)
        if not supported_features.features.samplerAnisotropy:
            error = "Selected GPU does not support samplerAnisotropy"
            raise RuntimeError(error)
        if not supported_12.hostQueryReset:
            error = "Selected GPU does not support hostQueryReset"
            raise RuntimeError(error)

        features.samplerAnisotropy = vk.VK_TRUE
        enabled_13 = vk.VkPhysicalDeviceVulkan13Features(
            synchronization2=vk.VK_TRUE, dynamicRendering=vk.VK_TRUE
        )
        enabled_11 = vk.VkPhysicalDeviceVulkan11Features(
            pNext=cast(pointer(enabled_13), c_void_p), shaderDrawParameters=vk.VK_TRUE
        )
        enabled_12 = vk.VkPhysicalDeviceVulkan12Features(
            pNext=cast(pointer(enabled_11), c_void_p), hostQueryReset=vk.VK_TRUE
        )

        create_info = vk.VkDeviceCreateInfo(
            pNext=cast(pointer(enabled_12), c_void_p),
            queueCreateInfoCount=len(queue_infos),
            pQueueCreateInfos=queue_infos_arr,
            enabledExtensionCount=len(device_extensions),
            ppEnabledExtensionNames=ext_arr,
            pEnabledFeatures=pointer(features),
        )

        raw_device = vk.VkDevice()
        check(
            instance.vkCreateDevice(self._physical_device, create_info, None, raw_device),
            "vkCreateDevice",
        )
        self._device = vk.Device(raw_device)

        graphics_queue = vk.VkQueue()
        self._device.vkGetDeviceQueue(self._graphics_family, 0, byref(graphics_queue))
        self._graphics_queue = graphics_queue

        present_queue = vk.VkQueue()
        self._device.vkGetDeviceQueue(self._present_family, 0, byref(present_queue))
        self._present_queue = present_queue

    def _find_queue_families(
        self, physical_device: vk.VkPhysicalDevice, instance: vk.Instance, surface: vk.VkSurfaceKHR
    ) -> tuple[int | None, int | None]:
        count = c_uint32(0)
        instance.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, byref(count), None)
        families = (vk.VkQueueFamilyProperties * count.value)()
        instance.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, byref(count), families)

        graphics_family = present_family = None
        for i, fam in enumerate(families):
            if fam.queueFlags & vk.VkQueueFlagBits.VK_QUEUE_GRAPHICS_BIT:
                graphics_family = i
            supported = c_uint32(0)
            instance.vkGetPhysicalDeviceSurfaceSupportKHR(
                physical_device, i, surface, byref(supported)
            )
            if supported.value:
                present_family = i
            if graphics_family is not None and present_family is not None:
                break

        return graphics_family, present_family
