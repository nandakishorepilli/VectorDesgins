from __future__ import annotations

from dataclasses import dataclass
from PIL import Image
from utils.validation import validate_upload


@dataclass
class UploadedImage:
    name: str
    data: bytes
    image: Image.Image

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.image.size


def load_upload(uploaded_file) -> UploadedImage:
    data = uploaded_file.getvalue()
    return UploadedImage(uploaded_file.name, data, validate_upload(uploaded_file.name, data))
