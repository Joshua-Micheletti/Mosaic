"""Main Module."""

from mosaic.engine.core.application import Application
from mosaic.engine.utils import config


def main() -> None:
    """
    Application entrypoint.

    Raises:
        RuntimeError: In case GLFW couldn't initialize
        RuntimeError: In case GLFW couldn't create a window

    """
    config.CONFIG = config.Config.from_args()
    app = Application()
    app.run()


if __name__ == "__main__":
    main()
