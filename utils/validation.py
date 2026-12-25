"""Safe validation for raster inputs and generated SVG."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000


class ValidationError(ValueError):
    pass


def validate_upload(file_name: str, data: bytes) -> Image.Image:
    suffix = Path(file_name).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValidationError("Use a PNG, JPG, JPEG, or WebP image.")
    if not data:
        raise ValidationError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ValidationError("Image exceeds the 15 MB upload limit.")
    try:
        with Image.open(BytesIO(data)) as probe:
            probe.verify()
        with Image.open(BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValidationError("This file is not a valid readable image.") from exc
    if image.width * image.height > MAX_PIXELS:
        raise ValidationError("Image has too many pixels (maximum 24 megapixels).")
    if image.width > 16_384 or image.height > 16_384:
        raise ValidationError("Image dimensions exceed the supported 16,384 pixel canvas limit.")
    return image


def validate_svg(svg_text: str) -> ET.Element:
    if not svg_text or len(svg_text) > 30_000_000:
        raise ValidationError("SVG output is empty or too large.")
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValidationError("Generated SVG is invalid.") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValidationError("Generated document is not an SVG.")
    forbidden = {"script", "foreignObject", "iframe", "object", "embed"}
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] in forbidden:
            raise ValidationError("Unsafe SVG content was rejected.")
        for attribute, value in node.attrib.items():
            name = attribute.rsplit("}", 1)[-1].lower()
            if name.startswith("on"):
                raise ValidationError("SVG event handlers are not allowed.")
            if name in {"href", "src"} and value.strip().lower().startswith(("http:", "https:", "data:")):
                raise ValidationError("External SVG resources are not allowed.")
    return root
