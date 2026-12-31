"""Vulkan Surface."""

import logging
from ctypes import _Pointer, byref, c_char_p, c_void_p, pointer
from typing import TYPE_CHECKING, override

import glfw
import vulkan_py as vk

from mosaic.engine.utils.config import get_config
from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.debug import check

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ty_extensions._internal import Unknown

    from mosaic.engine.platform.window.window import Window


class VulkanSurface(Closable):
    """Vulkan Surface Class."""

    _instance_handle: vk.VkInstance
    _instance: vk.Instance
    _debug_callback_fn: Unknown
    _debug_messenger: vk.VkDebugUtilsMessengerEXT | None
    _surface: vk.VkSurfaceKHR

    @property
    def instance(self) -> vk.Instance:
        return self._instance

    @property
    def surface(self) -> vk.VkSurfaceKHR:
        return self._surface

    def __init__(self, window: Window) -> None:
        self._init_instance()
        self._init_debug()
        self._init_surface(window)

    @override
    def close(self) -> None:
        """Closing routine."""
        self._instance.vkDestroySurfaceKHR(self._surface, None)
        if self._debug_messenger is not None:
            self._instance.vkDestroyDebugUtilsMessengerEXT(self._debug_messenger, None)
        self._instance.vkDestroyInstance(None)

    def _init_instance(self) -> None:
        # get the extensions required by GLFW
        extensions = glfw.get_required_instance_extensions()

        # create the application info
        app_info = vk.VkApplicationInfo(
            pApplicationName=b"app",  # We need to pass strings in bytes form
            applicationVersion=1,
            pEngineName=b"No Engine",  # Same here
            engineVersion=1,
            apiVersion=(1 << 22) | (4 << 12),  # This tells Vulkan that we'll use API version 1.4
        )

        # the validation layer and the debug messenger are development
        # tools: they only exist under --verbose, so an end-user launch
        # never pays the layer lookup (and its WARNING fallback) nor the
        # messenger setup. Verbose is also the only mode that logs
        # validation messages at all (see _debug_callback).
        validation = get_config().verbose

        # format the extension list in bytes, plus the debug utils when it
        # is enabled (the messenger below needs it)
        exts_bytes = [ext.encode("utf-8") for ext in extensions]
        if validation:
            exts_bytes.append(b"VK_EXT_debug_utils")
        ext_array = (c_char_p * len(exts_bytes))(*exts_bytes)

        # create the info for the instance (no layers unless validation)
        create_info = vk.VkInstanceCreateInfo(
            pApplicationInfo=pointer(app_info),
            enabledExtensionCount=len(exts_bytes),
            ppEnabledExtensionNames=ext_array,
        )
        if validation:
            # create the list of layers in bytes
            layer_bytes = [b"VK_LAYER_KHRONOS_validation"]
            create_info.enabledLayerCount = len(layer_bytes)
            create_info.ppEnabledLayerNames = (c_char_p * len(layer_bytes))(*layer_bytes)

        # create the actual instance with the provided info
        self._instance_handle = vk.VkInstance()

        result = vk.vkCreateInstance(byref(create_info), None, byref(self._instance_handle))

        if result != vk.VkResult.VK_SUCCESS and validation:
            # most likely VK_ERROR_LAYER_NOT_PRESENT - SDK's validation layer not installed
            logger.warning(
                "Instance creation with validation failed (%s), retrying without it", result
            )
            create_info.enabledLayerCount = 0
            create_info.ppEnabledLayerNames = None
            create_info.enabledExtensionCount -= 1  # drop debug_utils too, nothing to feed it
            self._instance_handle = vk.VkInstance()
            result = vk.vkCreateInstance(byref(create_info), None, byref(self._instance_handle))

        check(result, "vkCreateInstance")
        self._instance = vk.Instance(self._instance_handle)

    def _init_debug(self) -> None:
        # the messenger exists only in verbose mode (see _init_instance):
        # without the validation layer there are no messages worth routing
        if not get_config().verbose:
            self._debug_messenger = None
            return

        # Keep this CFUNCTYPE instance alive on self - if it gets garbage
        # collected, Vulkan is left holding a dangling function pointer and
        # will crash the next time a validation message fires.
        self._debug_callback_fn = vk.PFN_vkDebugUtilsMessengerCallbackEXT(self._debug_callback)

        severity_flags = vk.VkDebugUtilsMessageSeverityFlagBitsEXT
        message_flags = vk.VkDebugUtilsMessageTypeFlagBitsEXT

        create_info = vk.VkDebugUtilsMessengerCreateInfoEXT(
            messageSeverity=(
                severity_flags.VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT
                | severity_flags.VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                | severity_flags.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT
            ),
            messageType=(
                message_flags.VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                | message_flags.VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                | message_flags.VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT
            ),
            pfnUserCallback=self._debug_callback_fn,
        )

        messenger = vk.VkDebugUtilsMessengerEXT()
        result = self._instance.vkCreateDebugUtilsMessengerEXT(create_info, None, byref(messenger))
        check(result, "vkCreateDebugUtilsMessengerEXT")
        self._debug_messenger = messenger

    def _init_surface(self, window: Window) -> None:
        surface_handle = window.create_surface(self._instance_handle.value)

        if surface_handle is not None:
            self._surface = vk.VkSurfaceKHR(surface_handle)

    def _debug_callback(
        self,
        severity: int,
        _msg_type: int,
        callback_data_ptr: _Pointer[vk.VkDebugUtilsMessengerCallbackDataEXT],
        _user_data: c_void_p,
    ) -> int:
        data = callback_data_ptr.contents
        message = data.pMessage.decode(errors="ignore") if data.pMessage else "<no message>"

        severity_flags = vk.VkDebugUtilsMessageSeverityFlagBitsEXT

        # the severity argument is a bit flag, so test each bit rather than
        # comparing magnitudes; info-level validation chatter is the noisiest
        # and only shows up with --verbose (DEBUG), errors always surface
        if severity & severity_flags.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT:
            logger.error(message)
        elif severity & severity_flags.VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT:
            logger.warning(message)
        else:
            logger.debug(message)
        return 0  # VK_FALSE - don't abort the call that triggered this
