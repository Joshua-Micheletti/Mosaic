"""Logging setup for the engine."""

import logging
import sys

# every engine logger lives under this root, so one configuration covers all
# of them and third-party libraries stay untouched
ROOT_LOGGER_NAME = "mosaic"


def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure the engine's logging.

    Messages go to stderr (stdout stays free for tool output) with a compact
    "LEVEL logger.name: message" format. Call once at startup, before any
    subsystem logs.

    Args:
        level (int): Minimum level that passes through; verbose runs use
            DEBUG to surface validation info messages.

    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    root.setLevel(level)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)

    # the engine root is the top of its own tree; don't also emit to the
    # interpreter's default root handler
    root.propagate = False
