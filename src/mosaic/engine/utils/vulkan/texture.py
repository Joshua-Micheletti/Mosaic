from mosaic.engine.utils.vulkan.memory import find_memory_type
from ctypes import byref
from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
from mosaic.engine.utils.vulkan.debug import check
import vulkan_py as vk


def create_image(
    device: VulkanDevice,
    width: int,
    height: int,
    format_flag: int,
    tiling: int,
    usage: int,
    memory_properties: int,
) -> tuple[vk.VkImage, vk.VkDeviceMemory]:
    """
    Create a vulkan image based on the provided settings.

    Args:
        device (vk.Device): Vulkan device to use for creating the image
        width (int): Width of the image
        height (int): Height of the image
        format_flag (int): Vulkan format flag for the image
        tiling (int): Vulkan tiling flag for the image
        usage (int): Vulkan usage flag for the image
        memory_properties (int): Vulkan memory property flag for the image

    Returns:
        tuple[vk.VkImage, vk.VkDeviceMemory]: Created image and its associated memory

    """
    image_info = vk.VkImageCreateInfo(
        imageType=vk.VkImageType.VK_IMAGE_TYPE_2D,
        format=format_flag,
        extent=vk.VkExtent3D(width=width, height=height, depth=1),
        mipLevels=1,
        arrayLayers=1,
        samples=vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
        tiling=tiling,
        usage=usage,
        sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
        initialLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
    )

    image = vk.VkImage()

    check(device.device.vkCreateImage(image_info, None, byref(image)), "vkCreateImage")

    memory_requirements = vk.VkMemoryRequirements()
    device.device.vkGetImageMemoryRequirements(
        image,
        byref(memory_requirements),
    )

    allocation_info = vk.VkMemoryAllocateInfo(
        allocationSize=memory_requirements.size,
        memoryTypeIndex=find_memory_type(
            memory_requirements.memoryTypeBits,
            memory_properties,
            device.memory_properties,
        ),
    )

    image_memory = vk.VkDeviceMemory()
    check(
        device.device.vkAllocateMemory(
            allocation_info,
            None,
            byref(image_memory),
        ),
        "vkAllocateMemory",
    )

    check(
        device.device.vkBindImageMemory(image, image_memory, 0),
        "vkBindImageMemory",
    )

    return image, image_memory
