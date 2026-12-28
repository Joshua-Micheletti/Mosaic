"""Performance Telemetry module."""

import logging
from functools import wraps
from time import perf_counter
from typing import TYPE_CHECKING, ParamSpec, TypeVar

from mosaic.engine.utils.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


def measure[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """
    Decorate a function to log how long each call takes (INFO level).

    Args:
        func (Callable[P, R]): Function to measure.

    Returns:
        Callable[P, R]: Wrapped function that returns the original result.

    """
    function_name = getattr(func, "__qualname__", type(func).__qualname__)

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not get_config().performance_metrics:
            return func(*args, **kwargs)

        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed_ms = (perf_counter() - start) * 1000
            logger.info("%s: %.2f ms", function_name, elapsed_ms)

    return wrapper
