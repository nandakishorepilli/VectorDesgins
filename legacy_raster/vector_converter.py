"""Legacy raster tracing, intentionally excluded from the primary workflow."""
from __future__ import annotations

from io import BytesIO
import math
import os
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from utils.helpers import image_to_png_bytes
from utils.validation import validate_svg


def _hex(color: np.ndarray) -> str:
    return "#%02x%02x%02x" % tuple(int(x) for x in color)


def _fallback_trace(image: Image.Image, colors: int, detail: int, transparent: bool) -> str:
    """Pillow palette tracing into merged horizontal vector rectangles.

    This is intentionally a genuine SVG geometry fallback, not an embedded bitmap.
    """
    rgba = np.array(image.convert("RGBA")); h, w = rgba.shape[:2]
    indexed = image.convert("RGB").quantize(colors=max(2, min(colors, 24)), method=Image.Quantize.MEDIANCUT)
    labels = np.asarray(indexed); raw_palette = (indexed.getpalette() or []) + [0] * 768
    palette = np.asarray([raw_palette[i * 3:i * 3 + 3] for i in range(256)], dtype=np.uint8)
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(w), height=str(h), viewBox=f"0 0 {w} {h}")
    root.set("data-vectorai-tracer", "opencv-contours")
    alpha = rgba[:, :, 3]
    # Cap geometry growth in the dependency-free fallback for large uploads.
    step = max(1, 3 - detail // 4, math.ceil(math.sqrt((w * h) / 300_000)))
    for y in range(0, h, step):
        row = labels[y]
        start = 0
        for x in range(step, w + step, step):
            end = min(x, w)
            if end == w or row[end] != row[start]:
                if not (transparent and np.mean(alpha[y:min(y + step, h), start:end]) < 32):
                    i = int(row[start]); yy = min(y + step, h)
                    d = f"M {start} {y} L {end} {y} L {end} {yy} L {start} {yy} Z"
                    ET.SubElement(root, "path", d=d, fill=_hex(palette[i]), stroke="none", **{"data-vectorai-id": f"shape-{i}"})
                start = end
    return ET.tostring(root, encoding="unicode")


def convert_to_svg(image: Image.Image, color_mode: str = "color", colors: int = 8, detail: int = 6, smoothing: int = 4, transparent: bool = False) -> tuple[str, str]:
    """Return SVG and engine name. Falls back only when VTracer is unavailable/fails."""
    try:
        import vtracer
        with tempfile.NamedTemporaryFile(suffix=".png") as source, tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as target:
            source.write(image_to_png_bytes(image)); source.flush()
            mode = "binary" if color_mode == "binary" else "color"
            vtracer.convert_image_to_svg_py(source.name, target.name, colormode=mode, hierarchical="stacked", mode="spline", filter_speckle=max(1, 10-detail), color_precision=6, layer_difference=16, corner_threshold=60 + smoothing * 5, length_threshold=3.5)
            with open(target.name, encoding="utf-8") as output:
                svg = output.read()
            os.unlink(target.name)
        validate_svg(svg)
        return svg, "VTracer"
    except Exception:
        svg = _fallback_trace(image, colors, detail, transparent)
        validate_svg(svg)
        return svg, "OpenCV contour tracer"
