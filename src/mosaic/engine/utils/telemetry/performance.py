"""Performance Telemetry module."""

from functools import wraps
from time import perf_counter
from typing import TYPE_CHECKING, ParamSpec, TypeVar

from mosaic.engine.utils.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable

P = ParamSpec("P")
R = TypeVar("R")


def measure[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """
    Decorate a function to print how long each call takes.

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
            print(f"{function_name}: {elapsed_ms:.2f} ms")

    return wrapper
