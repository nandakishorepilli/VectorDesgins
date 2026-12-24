from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
try:
    import cv2
except ImportError:  # The app remains usable in minimal/offline environments.
    cv2 = None


def preprocess(image: Image.Image, blur: int = 0, contrast: float = 1.0, remove_background: bool = False) -> Image.Image:
    rgba = image.convert("RGBA")
    if contrast != 1:
        rgba = ImageEnhance.Contrast(rgba).enhance(contrast)
    array = np.array(rgba)
    if blur and cv2:
        kernel = blur * 2 + 1
        rgb = cv2.GaussianBlur(array[:, :, :3], (kernel, kernel), 0)
        array[:, :, :3] = rgb
    elif blur:
        rgba = Image.fromarray(array, "RGBA").filter(ImageFilter.GaussianBlur(blur))
        array = np.array(rgba)
    if remove_background:
        corners = np.concatenate((array[:2, :2, :3].reshape(-1, 3), array[-2:, -2:, :3].reshape(-1, 3)))
        background = np.median(corners, axis=0)
        distance = np.linalg.norm(array[:, :, :3].astype(float) - background, axis=2)
        array[distance < 28, 3] = 0
    return Image.fromarray(array, "RGBA")


def analyze_image(image: Image.Image) -> dict:
    rgb = np.array(image.convert("RGB"))
    if cv2:
        small = cv2.resize(rgb, (min(160, rgb.shape[1]), min(160, rgb.shape[0])))
        pixels = small.reshape((-1, 3)).astype(np.float32); k = min(6, len(pixels))
        _, labels, centers = cv2.kmeans(pixels, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 2, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=k)
        colors = ["#%02x%02x%02x" % tuple(int(c) for c in center) for center in centers[counts.argsort()[::-1]]]
        edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 180)
        return {"dominant_colors": colors[:5], "edge_density": float(np.mean(edges > 0))}
    reduced = Image.fromarray(rgb).resize((min(160, rgb.shape[1]), min(160, rgb.shape[0]))).quantize(colors=6)
    palette = reduced.getpalette(); counts = sorted(reduced.getcolors() or [], reverse=True)
    colors = ["#%02x%02x%02x" % tuple(palette[i * 3:i * 3 + 3]) for _, i in counts[:5]]
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.int16)
    density = np.mean(np.abs(np.diff(gray, axis=1)) > 35)
    return {"dominant_colors": colors, "edge_density": float(density)}
