"""
GPU timestamp profiling: per-region execution time measured on the GPU.

Vulkan timestamp queries write a device counter into a query pool at a
point in a command buffer (``vkCmdWriteTimestamp``). A pair of writes
bracketing one pass gives that pass's GPU execution time: the counter
advances at ``timestampPeriod`` nanoseconds per tick (a device property),
so ticks x period is the elapsed time.

The readback is deliberately non-blocking: ``vkGetQueryPoolResults`` with
``VK_QUERY_RESULT_WITH_AVAILABILITY_BIT`` returns a (result, availability)
pair per query and never waits — a query whose newest write is still in
flight reports availability 0 and its value is skipped. Each swapchain
image's command buffer rewrites its own query slots every frame (and an
image is never in flight with itself — the frame sync guarantees that),
so a slot always holds the result of the most recent *completed*
execution of that image's work: at worst a frame or two old, which is the
price of measuring the GPU without ever stalling it.
"""

import ctypes
from ctypes import byref
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice


class TimestampProfiler:
    """A query pool that brackets recorded regions with GPU timestamps."""

    _device: VulkanDevice
    _pool: vk.VkQueryPool
    _period_ns: float

    def __init__(self, device: VulkanDevice, query_count: int) -> None:
        self._device = device
        # nanoseconds per timestamp tick — converts a tick delta to time
        self._period_ns = float(device.physical_device_properties.limits.timestampPeriod)

        # no pool flags: VK_QUERY_CONTROL_PRECISE_BIT only applies to
        # occlusion queries — timestamp queries have no precision control
        create_info = vk.VkQueryPoolCreateInfo(
            queryType=vk.VkQueryType.VK_QUERY_TYPE_TIMESTAMP,
            queryCount=query_count,
        )
        pool = vk.VkQueryPool()
        check(
            device.device.vkCreateQueryPool(create_info, None, byref(pool)),
            "vkCreateQueryPool",
        )
        # reset the whole pool on the host once: queries start uninitialized,
        # and a vkGetQueryPoolResults read before the first command-buffer
        # execution (which resets its own slots) would read uninitialized
        # queries — this makes every slot validly "not available" from the
        # very first frame (VUID-vkGetQueryPoolResults-None-09401)
        device.device.vkResetQueryPool(pool, 0, query_count)
        self._pool = pool

    def close(self) -> None:
        """Release the query pool (the device must still be alive)."""
        self._device.device.vkDestroyQueryPool(self._pool, None)

    def reset(self, command_buffer: vk.VkCommandBuffer, first_query: int, query_count: int) -> None:
        """
        Reset a slot range so its queries become writable again.

        Vulkan requires every query to be reset before ``vkCmdWriteTimestamp``
        may use it — including between executions of a command buffer that is
        submitted more than once. Recording the reset inside the command
        buffer (at the point its slots are bracketed) satisfies that on every
        execution: each run resets its own slots first, then writes into
        them. Each swapchain image owns its slots and is never in flight with
        itself, so no two runs ever reset the same range concurrently.

        Args:
            command_buffer (vk.VkCommandBuffer): Command buffer being recorded.
            first_query (int): First query slot to reset.
            query_count (int): Number of query slots to reset.

        """
        # vkCmdResetQueryPool returns void — nothing to check
        self._device.device.vkCmdResetQueryPool(
            command_buffer, self._pool, first_query, query_count
        )

    def begin(self, command_buffer: vk.VkCommandBuffer, query: int) -> None:
        """
        Write the start timestamp of a region into ``query``.

        TOP_OF_PIPE places the write as early as the command buffer allows,
        before any of the region's commands execute.

        Args:
            command_buffer (vk.VkCommandBuffer): Command buffer being recorded.
            query (int): Query slot to write the start timestamp into.

        """
        # vkCmdWriteTimestamp returns void — nothing to check
        self._device.device.vkCmdWriteTimestamp(
            command_buffer,
            vk.VkPipelineStageFlagBits.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            self._pool,
            query,
        )

    def end(self, command_buffer: vk.VkCommandBuffer, query: int) -> None:
        """
        Write the end timestamp of a region into ``query``.

        BOTTOM_OF_PIPE waits for everything submitted before this point in
        the command buffer, so the bracket covers the whole region including
        late pipeline stages (fragment output, resolve).

        Args:
            command_buffer (vk.VkCommandBuffer): Command buffer being recorded.
            query (int): Query slot to write the end timestamp into.

        """
        self._device.device.vkCmdWriteTimestamp(
            command_buffer,
            vk.VkPipelineStageFlagBits.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            self._pool,
            query,
        )

    def read_ticks(self, first_query: int, query_count: int) -> list[int | None]:
        """
        Read query results without ever blocking the CPU.

        Args:
            first_query (int): First query slot to read.
            query_count (int): Number of query slots to read.

        Returns:
            list[int | None]: Tick values, or None where the slot's newest
                write is still in flight (availability 0) — those results do
                not exist yet and must not be interpreted.

        """
        # WITH_AVAILABILITY lays the data out as a (result, availability)
        # pair per query, both 64 bits wide with VK_QUERY_RESULT_64_BIT;
        # availability 0 means "not ready yet"
        data = (ctypes.c_uint64 * (query_count * 2))()
        result = self._device.device.vkGetQueryPoolResults(
            self._pool,
            first_query,
            query_count,
            ctypes.sizeof(data),
            data,
            16,  # stride: one 64-bit result + one 64-bit availability flag
            vk.VkQueryResultFlagBits.VK_QUERY_RESULT_64_BIT
            | vk.VkQueryResultFlagBits.VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
        )
        # VK_NOT_READY is the expected outcome whenever *any* slot's newest
        # write is still executing (the WAIT bit is not set): the spec still
        # guarantees the availability flags are written, so the ready slots'
        # values read below are valid; anything else is a real failure
        if result != vk.VkResult.VK_NOT_READY:
            check(result, "vkGetQueryPoolResults")

        return [data[2 * i] if data[2 * i + 1] else None for i in range(query_count)]

    def to_ms(self, ticks: int) -> float:
        """
        Convert a tick delta to milliseconds.

        Args:
            ticks (int): Difference between two timestamp ticks.

        Returns:
            float: Elapsed time in milliseconds.

        """
        return ticks * self._period_ns / 1e6
