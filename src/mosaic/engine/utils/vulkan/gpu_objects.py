"""Owned Vulkan handles with guaranteed, order-safe destruction."""

from typing import TYPE_CHECKING, Any, TypeVar, override

from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    from collections.abc import Callable

    import vulkan_py as vk

# Vulkan handles are distinct handle types (VkBuffer, VkImage, VkPipeline,
# ...), so add() accepts any of them through a single type variable
H = TypeVar("H")


class GpuObjects(Closable):
    """
    Owns Vulkan handles and destroys them when closed.

    Registering each handle at the moment it is created means nothing can be
    forgotten at teardown time; close() unwinds the registrations in reverse
    registration order — the inverse of creation, the safe default for Vulkan
    objects with dependencies — and is idempotent, so closing an owner twice
    is harmless. Handles destroyed as a unit (a buffer with its memory, an
    image with its view) go through add_buffer()/add_image(), which preserve
    the order Vulkan requires inside each unit.
    """

    _device: vk.Device
    _owned: list[tuple[Any, Callable[[Any], None]]]
    _closed: bool

    def __init__(self, device: vk.Device) -> None:
        self._device = device
        self._owned = []
        self._closed = False

    def add(self, handle: H, destroy: Callable[[H], None]) -> None:
        """
        Register a handle for destruction at close time.

        Handles are destroyed in reverse registration order, so register
        dependent handles (e.g. a pipeline layout) before the handles that
        depend on them (e.g. the pipeline using that layout).

        Args:
            handle (H): The handle to own.
            destroy (Callable[[H], None]): Destroys the handle; receives the
                handle as its argument.

        """
        self._owned.append((handle, destroy))

    def add_buffer(self, buffer: vk.VkBuffer, memory: vk.VkDeviceMemory) -> None:
        """
        Own a buffer together with the memory it was allocated from.

        close() destroys the buffer first and frees the memory second —
        an allocation must stay valid while its buffer exists.

        Args:
            buffer (vk.VkBuffer): The buffer to own.
            memory (vk.VkDeviceMemory): The memory the buffer was allocated from.

        """
        # registered memory-first so close() unwinds buffer -> memory
        self.add(memory, lambda handle: self._device.vkFreeMemory(handle, None))
        self.add(buffer, lambda handle: self._device.vkDestroyBuffer(handle, None))

    def add_image(
        self,
        image: vk.VkImage,
        memory: vk.VkDeviceMemory,
        *,
        view: vk.VkImageView | None = None,
    ) -> None:
        """
        Own an image with its optional view and its memory.

        close() unwinds the unit as view -> image -> memory: a view must not
        outlive the image it points at, and the memory is released last.

        Args:
            image (vk.VkImage): The image to own.
            memory (vk.VkDeviceMemory): The memory the image was allocated from.
            view (vk.VkImageView, optional): The view pointing at the image.
                Defaults to None for images without a view.

        """
        # registered in reverse destruction order so close() unwinds correctly
        self.add(memory, lambda handle: self._device.vkFreeMemory(handle, None))
        self.add(image, lambda handle: self._device.vkDestroyImage(handle, None))
        if view is not None:
            self.add(view, lambda handle: self._device.vkDestroyImageView(handle, None))

    @override
    def close(self) -> None:
        """
        Destroy every owned handle in reverse registration order.

        Idempotent: handles already destroyed are skipped, so an owner may
        safely be closed more than once (or after a partial failure).
        """
        if self._closed:
            return
        self._closed = True

        for handle, destroy in reversed(self._owned):
            destroy(handle)
