"""Performance Telemetry module."""

import logging
from contextlib import contextmanager
from functools import wraps
from time import perf_counter
from typing import TYPE_CHECKING, ParamSpec, TypeVar

from mosaic.engine.utils.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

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


def measure_call[**P, R](
    label: str,
    func: Callable[P, R],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """
    Time a single call and log it (INFO level).

    Like ``measure``, but for call sites where the function is only known at
    runtime — e.g. looping over render stages and timing each one's
    ``update()``.

    Gated by the same ``performance_metrics`` config flag as ``measure``;
    with the flag off the call runs unwrapped and unmeasured.

    Args:
        label (str): Name logged with the elapsed time.
        func (Callable[P, R]): Function to call and measure.
        *args (P.args): Positional arguments forwarded to ``func``.
        **kwargs (P.kwargs): Keyword arguments forwarded to ``func``.

    Returns:
        R: Whatever ``func`` returns.

    """
    if not get_config().performance_metrics:
        return func(*args, **kwargs)

    start = perf_counter()
    try:
        return func(*args, **kwargs)
    finally:
        elapsed_ms = (perf_counter() - start) * 1000
        logger.info("%s: %.2f ms", label, elapsed_ms)


@contextmanager
def measure_block(label: str) -> Generator[None]:
    """
    Time a *block* of statements and log the total (INFO level).

    Like ``measure_call``, but for code that isn't a single call — e.g.
    the engine's whole loop iteration (input, simulation, render submit),
    whose combined time is the real frame cost. Gated by the same
    ``performance_metrics`` config flag; with the flag off the block runs
    unwrapped and unmeasured.

    Usage::

        with measure_block("Frame"):
            ...loop body...
    """
    if not get_config().performance_metrics:
        yield
        return

    start = perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (perf_counter() - start) * 1000
        logger.info("%s: %.2f ms", label, elapsed_ms)
