"""Multisample sample-count selection helper."""

import logging

import vulkan_py as vk

logger = logging.getLogger(__name__)

# descending order: the first count that is supported by the device and fits
# the request wins
_CANDIDATES = (
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_32_BIT,
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_16_BIT,
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_8_BIT,
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_4_BIT,
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_2_BIT,
    vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
)


def choose_sample_count(
    properties: vk.VkPhysicalDeviceProperties, requested: int
) -> vk.VkSampleCountFlagBits:
    """
    Pick the MSAA sample count to render with for a requested count.

    Returns the largest sample count the device supports that does not
    exceed ``requested`` (values below 1 are treated as 1), warning when
    the device cannot honor the request.

    Args:
        properties (VkPhysicalDeviceProperties): Cached physical device
            properties; the color-framebuffer sample-count mask is read
            from ``properties.limits``.
        requested (int): Sample count requested on the command line.

    Returns:
        VkSampleCountFlagBits: The sample count to render with.

    """
    supported = int(properties.limits.framebufferColorSampleCounts)

    if requested < 1:
        logger.warning("MSAA: sample count %d is below 1, using 1", requested)
        return vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT

    for candidate in _CANDIDATES:
        value = int(candidate)
        # the mask carries one bit per supported count (1 -> 0x1, 2 -> 0x2,
        # 4 -> 0x4, 8 -> 0x8, 16 -> 0x10, 32 -> 0x20)
        if value <= requested and supported & value:
            if value != requested:
                logger.warning(
                    "MSAA: --samples %d clamped to %d (largest count the GPU supports)",
                    requested,
                    value,
                )
            return candidate

    # unreachable on real hardware (1x is universally supported), but keep
    # the function total
    return vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT
