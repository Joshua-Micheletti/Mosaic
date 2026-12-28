"""Uniform buffer objects shared by render stages."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm


@dataclass(slots=True)
class UniformBufferObject:
    """Basic UBO class."""

    model: glm.mat4
    view: glm.mat4
    proj: glm.mat4

    def to_bytes(self) -> bytes:
        """
        Pack the data from the dataclass into GPU readable bytes.

        Returns:
            bytes: Contiguous bytes representing the UBO data.

        """
        # glm matrices are column-major and the shader reads them as column-
        # major mat4, so flatten each matrix column by column — 3 matrices of
        # 16 floats = 48 floats, std140-compatible
        values = (
            float(matrix[column][row])
            for matrix in (self.model, self.view, self.proj)
            for column in range(4)
            for row in range(4)
        )
        return struct.pack("<48f", *values)
