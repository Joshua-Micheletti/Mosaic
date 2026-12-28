"""Configuration Module."""

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class Config:
    """Application configuration object."""

    performance_metrics: bool = False
    # when False the swapchain presents with VK_PRESENT_MODE_IMMEDIATE_KHR
    # (no wait for the monitor refresh, possible tearing, no frame cap)
    vsync: bool = True
    # when True the log level drops to DEBUG, surfacing validation info
    # messages and other noisy-but-useful engine logs
    verbose: bool = False
    # number of MSAA samples per pixel (1 disables MSAA); the swapchain
    # clamps this to the largest count the GPU supports
    samples: int = 1

    @classmethod
    def from_args(cls, argv: Sequence[str] | None = None) -> Config:
        """
        Generate the config from the command line arguments.

        Args:
            argv (Sequence[str] | None, optional): Alternative arguments. Defaults to None.

        Returns:
            Config: Constructed config object.

        """
        parser = argparse.ArgumentParser()
        parser.add_argument("--performance-metrics", action="store_true")
        parser.add_argument(
            "--no-vsync",
            dest="vsync",
            action="store_false",
            help="present frames as soon as they are rendered instead of waiting for the display",
        )
        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="log at DEBUG level (validation info messages, engine debug logs)",
        )
        parser.add_argument(
            "--samples",
            type=int,
            default=1,
            metavar="N",
            help="antialias with N samples per pixel (1 disables MSAA; clamped to GPU support)",
        )
        args = parser.parse_args(argv)

        return cls(
            performance_metrics=args.performance_metrics,
            vsync=args.vsync,
            verbose=args.verbose,
            samples=args.samples,
        )


CONFIG: Config | None = None


def get_config() -> Config:
    """
    Get the singularly initialized config.

    Raises:
        RuntimeError: In case the config is being requested before it is initialized

    Returns:
        Config: Config object.

    """
    if CONFIG is None:
        error = "Application config has not been initialized"
        raise RuntimeError(error)
    return CONFIG
