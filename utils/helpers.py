from __future__ import annotations

from io import BytesIO
from PIL import Image


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def safe_stem(filename: str) -> str:
    stem = "".join(c for c in filename.rsplit(".", 1)[0] if c.isalnum() or c in "-_ ").strip()
    return stem or "vectorai-artwork"
