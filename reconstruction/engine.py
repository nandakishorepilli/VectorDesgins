"""Image-to-editable-vector baseline.

This module deliberately keeps image analysis separate from Vector IR/SVG
serialization.  It uses OpenCV contours and colour regions when available and
creates a strict, editable VectorMind document; it never embeds a raster image
inside the SVG or claims to use a trained model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from vector_engine.svg_generator import document_to_svg

try:
    import cv2
except ImportError:  # pragma: no cover - documented dependency, useful for import diagnostics
    cv2 = None


Strategy = Literal["auto", "signature", "logo", "illustration"]


@dataclass(frozen=True)
class ReconstructionResult:
    svg: str
    document: dict
    strategy: str
    dominant_colors: tuple[str, ...]
    boundary_preview: Image.Image
    region_count: int


def _hex(color: np.ndarray) -> str:
    return "#%02x%02x%02x" % tuple(int(value) for value in color[:3])


def _choose_strategy(rgb: np.ndarray, requested: Strategy) -> str:
    if requested != "auto":
        return requested
    unique = len(np.unique((rgb.reshape(-1, 3) // 32), axis=0))
    saturation = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    mostly_neutral = float(np.mean(saturation < 20)) > 0.8
    if mostly_neutral and unique < 18:
        return "signature"
    return "logo" if unique < 55 else "illustration"


def _preprocess(image: Image.Image, strategy: str) -> np.ndarray:
    source = image.convert("RGBA")
    # Pillow's autocontrast does not accept RGBA; preserve alpha separately.
    rgb = ImageOps.autocontrast(source.convert("RGB"))
    rgba = np.dstack((np.asarray(rgb, dtype=np.uint8), np.asarray(source.getchannel("A"), dtype=np.uint8))).copy()
    # Signatures benefit from a little local denoising; detailed illustrations do not.
    if cv2 is not None and strategy == "signature":
        rgba[:, :, :3] = cv2.GaussianBlur(rgba[:, :, :3], (3, 3), 0)
    elif strategy == "signature":
        rgba = np.asarray(ImageEnhance.Contrast(Image.fromarray(rgba, "RGBA")).enhance(1.15))
    return rgba


def _palette_labels(rgb: np.ndarray, alpha: np.ndarray, colors: int) -> tuple[np.ndarray, np.ndarray]:
    active = alpha > 16
    pixels = rgb[active].reshape(-1, 3)
    if not len(pixels):
        raise ValueError("The image has no visible pixels to reconstruct.")
    colors = max(2, min(colors, len(pixels)))
    if cv2 is not None:
        sample = pixels
        if len(sample) > 80_000:
            sample = sample[:: max(1, len(sample) // 80_000)]
        _, _, centers = cv2.kmeans(sample.astype(np.float32), colors, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0), 3, cv2.KMEANS_PP_CENTERS)
        distances = ((rgb.astype(np.float32)[:, :, None, :] - centers[None, None, :, :]) ** 2).sum(axis=3)
        return np.argmin(distances, axis=2).astype(np.int32), centers.astype(np.uint8)
    # Pillow's quantizer is a deterministic fallback if OpenCV cannot import.
    indexed = Image.fromarray(rgb).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    palette = np.asarray((indexed.getpalette() or [0] * 768), dtype=np.uint8).reshape(256, 3)
    labels = np.asarray(indexed, dtype=np.int32)
    return labels, palette


def _commands(points: np.ndarray, scale: float) -> list[dict]:
    points = points.reshape(-1, 2)
    result = [{"cmd": "M", "x": float(points[0, 0] * scale), "y": float(points[0, 1] * scale)}]
    result.extend({"cmd": "L", "x": float(x * scale), "y": float(y * scale)} for x, y in points[1:])
    result.append({"cmd": "Z"})
    return result


def reconstruct_image(image: Image.Image, strategy: Strategy = "auto", detail: int = 6) -> ReconstructionResult:
    """Reconstruct a raster image as colour-region contours in strict Vector IR.

    ``detail`` controls contour simplification, not a pixel-for-pixel trace.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV is required for image reconstruction. Install requirements.txt.")
    if not 1 <= detail <= 10:
        raise ValueError("Detail must be between 1 and 10.")
    original = image.convert("RGBA")
    width, height = original.size
    work_scale = min(1.0, 1024 / max(width, height))
    working = original.resize((max(1, round(width * work_scale)), max(1, round(height * work_scale))), Image.Resampling.LANCZOS) if work_scale < 1 else original
    rgba = _preprocess(working, "signature" if strategy == "signature" else "logo")
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    actual_strategy = _choose_strategy(rgb, strategy)
    color_count = {"signature": 2, "logo": 8, "illustration": 12}[actual_strategy]
    labels, palette = _palette_labels(rgb, alpha, color_count)
    scale = 1 / work_scale
    min_area = max(4, (rgb.shape[0] * rgb.shape[1]) // {"signature": 6000, "logo": 3500, "illustration": 5000}[actual_strategy])
    epsilon_ratio = (11 - detail) * 0.0025
    shapes: list[dict] = []
    edge_preview = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
    counts = np.bincount(labels[alpha > 16].reshape(-1), minlength=len(palette))
    for label in counts.argsort()[::-1]:
        if counts[label] < min_area:
            continue
        mask = np.where((labels == label) & (alpha > 16), 255, 0).astype(np.uint8)
        # A light close repairs fragmented regions without merging distant objects.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue
        for contour_index, contour in enumerate(contours):
            if cv2.contourArea(contour) < min_area:
                continue
            approx = cv2.approxPolyDP(contour, max(0.75, epsilon_ratio * cv2.arcLength(contour, True)), True)
            if len(approx) < 3:
                continue
            # Holes are represented as separate outlined boundaries for now. SVG fill-rule
            # support is intentionally not added until it is represented in the strict IR.
            is_hole = hierarchy[0][contour_index][3] >= 0
            color = _hex(palette[label])
            shape_id = f"region{len(shapes) + 1}"
            shapes.append({"id": shape_id, "type": "path", "fill": "none" if is_hole else color,
                "stroke": color if is_hole else "none", "stroke_width": max(1.0, scale) if is_hole else 0.0,
                "commands": _commands(approx, scale)})
            cv2.drawContours(edge_preview, [approx], -1, 255, 1)
            if len(shapes) >= 300:
                break
        if len(shapes) >= 300:
            break
    if not shapes:
        raise ValueError("No meaningful regions were detected; try a higher-contrast image.")
    document = {"schema_version": "1.0", "title": f"VectorMind {actual_strategy} reconstruction",
        "canvas": {"width": width, "height": height, "view_box": [0, 0, width, height]},
        "layers": [{"id": "reconstruction", "name": "Reconstructed color regions", "visible": True, "shapes": shapes}]}
    ordered_colors = tuple(_hex(palette[index]) for index in counts.argsort()[::-1] if counts[index] >= min_area)
    preview = Image.fromarray(edge_preview, "L").resize((width, height), Image.Resampling.NEAREST)
    return ReconstructionResult(document_to_svg(document), document, actual_strategy, ordered_colors[:color_count], preview, len(shapes))
