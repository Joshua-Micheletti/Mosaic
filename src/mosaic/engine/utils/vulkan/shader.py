"""Vulkan Shader Utils Module."""

from __future__ import annotations

from ctypes import Array, byref, c_uint32
from pathlib import Path

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check


def load_shader_module(device: vk.Device, path: Path | str) -> vk.VkShaderModule:
    """
    Load a shader as a shader module.

    Args:
        device (vk.Device): Vulkan device.
        path (Path | str): Path to the shader file. Prefer building it from
            `important_directories["shaders"]` (or another PACKAGE_ROOT-based
            path) so loading does not depend on the current working directory;
            plain strings are accepted for convenience.

    Returns:
        vk.VkShaderModule: The created shader module.

    """
    with Path(path).open("rb") as shader_file:
        code = shader_file.read()
    # SPIR-V code is an array of 32-bit words; view the raw bytes as such so
    # the driver receives a valid uint32 pointer in pCode
    word_count = len(code) // 4
    buffer: Array[c_uint32] = (c_uint32 * word_count).from_buffer_copy(code)
    create_info = vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=buffer)
    module = vk.VkShaderModule()
    check(
        device.vkCreateShaderModule(create_info, None, byref(module)),
        "vkCreateShaderModule",
    )
    return module
