from __future__ import annotations
from PIL import Image

def zoomed_image(image: Image.Image, factor: float) -> Image.Image:
    return image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))), Image.Resampling.NEAREST)
