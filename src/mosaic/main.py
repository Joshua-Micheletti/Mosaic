"""Main Module."""

import logging

from mosaic.engine.core.application import Application
from mosaic.engine.utils import config, logging_setup


def main() -> None:
    """
    Application entrypoint.

    Raises:
        RuntimeError: In case GLFW couldn't initialize
        RuntimeError: In case GLFW couldn't create a window

    """
    config.CONFIG = config.Config.from_args()
    logging_setup.configure_logging(level=logging.DEBUG if config.CONFIG.verbose else logging.INFO)
    app = Application()
    app.run()


if __name__ == "__main__":
    main()
