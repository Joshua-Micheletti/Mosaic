"""Image utility functions."""

from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path


def load_image(image_path: str | Path, mode: str = "RGBA") -> Image.Image:
    """
    Load an image using Pillow.

    Args:
        image_path (str | Path): Path of the image
        mode (str, optional): Conversion format. Defaults to "RGBA".

    Raises:
        ValueError: If the image has invalid dimensions.
        RuntimeError: If the image decode returns incomplete pixel data.

    Returns:
        Image.Image: The loaded image in the specified mode.

    """
    with Image.open(str(image_path)) as image:
        image.load()

        width, height = image.size

        if width <= 0 or height <= 0:
            error = "Invalid image dimensions"
            raise ValueError(error)

        converted = image.convert(mode)

        pixels = converted.tobytes()

        # every mode we load has 4 bytes per pixel (RGBA); a short buffer
        # means the decoder handed back incomplete data
        if len(pixels) != width * height * 4:
            error = "Image decode returned incomplete pixel data"
            raise RuntimeError(error)

        return converted
