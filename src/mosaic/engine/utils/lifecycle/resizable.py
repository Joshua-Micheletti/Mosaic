"""Resizable lifecycle module."""

from abc import ABC, abstractmethod


class Resizable(ABC):
    """Abstract class for classes whose size context can change."""

    @abstractmethod
    def resize(self) -> None:
        """
        Adopt the object's new size.

        The new size is *not* pushed in: the implementation reads it from
        whatever it renders against (the swapchain, the window), so there
        is no width/height to thread through callers that may not know it.
        """
