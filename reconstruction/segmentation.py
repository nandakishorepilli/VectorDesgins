"""Ingestion transform, background/ink/fill separation, and protected micro-detail masks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from reconstruction.color import (
    delta_e_ciede2000,
    delta_e_ciede2000_pair,
    rgb_array_to_lab,
    sample_interior_color,
)

try:
    import cv2
except ImportError:  # pragma: no cover - runtime dependency checked by engine
    cv2 = None


LAYER_ORDER: tuple[str, ...] = ("background", "fills", "shading", "strokes", "micro-details")


@dataclass(frozen=True)
class CanvasTransform:
    """Exact mapping between working mask pixel indices and original SVG canvas bounds."""

    width: int
    height: int
    work_width: int
    work_height: int

    @property
    def scale_x(self) -> float:
        return self.width / self.work_width

    @property
    def scale_y(self) -> float:
        return self.height / self.work_height

    @property
    def pixel_scale(self) -> float:
        return max(self.scale_x, self.scale_y)

    @property
    def view_box(self) -> list[int]:
        return [0, 0, self.width, self.height]

    def map_points(self, points: np.ndarray) -> np.ndarray:
        """Map OpenCV contour pixel indices in [0, work_w-1] x [0, work_h-1] to [0, width] x [0, height].

        Snapping border indices (0 and work_dim - 1) to 0 and full dimension prevents
        the 1-px right/bottom edge strip caused by unadjusted findContours indices.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        mapped = np.empty_like(pts, dtype=np.float64)
        px = pts[:, 0]
        py = pts[:, 1]
        max_x = self.work_width - 1
        max_y = self.work_height - 1

        if max_x <= 0:
            mapped[:, 0] = 0.0
        else:
            mapped[:, 0] = np.where(
                px <= 0.0,
                0.0,
                np.where(px >= max_x, float(self.width), px * self.scale_x),
            )
        if max_y <= 0:
            mapped[:, 1] = 0.0
        else:
            mapped[:, 1] = np.where(
                py <= 0.0,
                0.0,
                np.where(py >= max_y, float(self.height), py * self.scale_y),
            )
        mapped[:, 0] = np.clip(mapped[:, 0], 0.0, float(self.width))
        mapped[:, 1] = np.clip(mapped[:, 1], 0.0, float(self.height))
        return mapped

    def full_canvas_commands(self) -> list[dict[str, float | str]]:
        return [
            {"cmd": "M", "x": 0.0, "y": 0.0},
            {"cmd": "L", "x": float(self.width), "y": 0.0},
            {"cmd": "L", "x": float(self.width), "y": float(self.height)},
            {"cmd": "L", "x": 0.0, "y": float(self.height)},
            {"cmd": "Z"},
        ]


@dataclass(frozen=True)
class PreparedImage:
    original_rgba: np.ndarray
    rgb: np.ndarray
    cluster_rgb: np.ndarray
    alpha: np.ndarray
    lab: np.ndarray
    transform: CanvasTransform


@dataclass(frozen=True)
class SeparationResult:
    background_color: tuple[int, int, int] | None
    background_mask: np.ndarray
    full_bleed_background: bool
    ink_stroke_mask: np.ndarray
    dark_fill_mask: np.ndarray
    fill_mask: np.ndarray
    protected_dark_mask: np.ndarray
    protected_bright_mask: np.ndarray


def prepare_image(image: Image.Image, strategy: str, max_work_dim: int = 1024) -> PreparedImage:
    """Normalize EXIF orientation and build working buffers without distorting true colors."""
    oriented = ImageOps.exif_transpose(image).convert("RGBA")
    width, height = oriented.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    work_scale = min(1.0, max_work_dim / max(width, height))
    work_width = max(1, round(width * work_scale))
    work_height = max(1, round(height * work_scale))
    working = (
        oriented.resize((work_width, work_height), Image.Resampling.LANCZOS)
        if (work_width != width or work_height != height)
        else oriented
    )
    rgba = np.asarray(working, dtype=np.uint8).copy()
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3].copy()

    # Keep unmodified ``rgb`` for final interior swatch sampling; gently smooth a
    # clustering-only copy for illustrations to suppress JPEG ringing without blurring edges.
    cluster_rgb = rgb.copy()
    if cv2 is not None and strategy in {"illustration", "auto"}:
        cluster_rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=16, sigmaSpace=16)

    lab = rgb_array_to_lab(rgb)
    transform = CanvasTransform(width=width, height=height, work_width=work_width, work_height=work_height)
    return PreparedImage(
        original_rgba=rgba,
        rgb=rgb,
        cluster_rgb=cluster_rgb,
        alpha=alpha,
        lab=lab,
        transform=transform,
    )


def detect_background(
    rgb: np.ndarray,
    lab: np.ndarray,
    alpha: np.ndarray,
    *,
    tolerance_de: float = 10.0,
) -> tuple[tuple[int, int, int] | None, np.ndarray, bool]:
    """Detect uniform border-connected backdrop only when coverage & variance gates pass.

    Low-key/graded scene borders (e.g. dark caves, atmospheric night skies) fail the
    uniformity/coverage gates and are routed into normal ``fills`` z-order instead.
    """
    h, w = alpha.shape
    bg_mask = np.zeros((h, w), dtype=bool)
    if h < 4 or w < 4:
        return None, bg_mask, False

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    border_alpha = alpha[border_mask]
    if float(np.mean(border_alpha <= 16)) > 0.35:
        return None, bg_mask, False

    opaque_border = border_mask & (alpha > 16)
    border_rgb = rgb[opaque_border]
    if len(border_rgb) == 0:
        return None, bg_mask, False

    # Estimate dominant border swatch and verify uniformity across the image perimeter.
    quantized = border_rgb // 16
    uniq, counts = np.unique(quantized, axis=0, return_counts=True)
    top_bucket = uniq[int(np.argmax(counts))]
    seed_match = np.all(quantized == top_bucket, axis=1)
    if float(np.mean(seed_match)) < 0.35:
        return None, bg_mask, False

    bg_median = np.median(border_rgb[seed_match], axis=0)
    bg_color = tuple(int(round(max(0.0, min(255.0, float(v))))) for v in bg_median)
    bg_lab = rgb_array_to_lab(np.array(bg_color, dtype=np.float64))
    bg_l = float(bg_lab[0])
    is_low_key = bg_l < 35.0

    # Measure true perceptual coverage & variance across the entire perimeter.
    de = delta_e_ciede2000(lab, np.broadcast_to(bg_lab, lab.shape))
    border_match_tol = 5.5 if is_low_key else 8.5
    matching_map = (de <= border_match_tol) & (alpha > 16)
    border_fraction = float(np.mean(matching_map[opaque_border]))

    edge_fractions = (
        float(np.mean(matching_map[0, :])),
        float(np.mean(matching_map[-1, :])),
        float(np.mean(matching_map[:, 0])),
        float(np.mean(matching_map[:, -1])),
    )
    min_overall = 0.80 if is_low_key else 0.65
    min_edge_cov = 0.55 if is_low_key else 0.35
    min_edges_required = 4 if is_low_key else 3
    covered_edges = sum(1 for frac in edge_fractions if frac >= min_edge_cov)
    if border_fraction < min_overall or covered_edges < min_edges_required:
        return None, bg_mask, False

    # Variance gate on matching border pixels: reject shaded gradients/vignettes.
    matched_border_rgb = rgb[border_mask & matching_map]
    matched_border_lab = lab[border_mask & matching_map]
    if len(matched_border_rgb) < 8:
        return None, bg_mask, False
    rgb_std = float(np.mean(np.std(matched_border_rgb.astype(np.float64), axis=0)))
    l_std = float(np.std(matched_border_lab[:, 0]))
    max_rgb_std = 6.5 if is_low_key else 10.5
    max_l_std = 2.5 if is_low_key else 4.5
    if rgb_std > max_rgb_std or l_std > max_l_std:
        return None, bg_mask, False

    # Tighter flood-fill tolerance for dark backdrops so navy/charcoal foregrounds don't collapse.
    eff_tol = min(tolerance_de, 4.5) if is_low_key else (min(tolerance_de, 6.5) if bg_l < 48.0 else tolerance_de)
    candidates = (de <= eff_tol) & (alpha > 16)
    if is_low_key:
        candidates = candidates & (np.abs(lab[:, :, 0] - bg_l) <= 4.5)
    candidates_u8 = candidates.astype(np.uint8)

    if cv2 is None:
        return bg_color, candidates, True

    # Flood-fill semantics via connected components touching the outer border:
    # interior white eye sclera or catchlights remain protected in foreground!
    _, comp_labels = cv2.connectedComponents(candidates_u8, connectivity=8)
    border_labels = np.unique(comp_labels[border_mask])
    border_labels = border_labels[border_labels > 0]
    if len(border_labels) == 0:
        return None, bg_mask, False

    bg_mask = np.isin(comp_labels, border_labels)
    # Guard against low-key takeover if background component swallows > 75% of the scene
    # unless border was virtually flat (rgb_std <= 2.0, border_fraction >= 0.92).
    bg_area_ratio = float(np.count_nonzero(bg_mask)) / max(1, int(np.count_nonzero(alpha > 16)))
    if is_low_key and bg_area_ratio > 0.72 and not (rgb_std <= 2.0 and border_fraction >= 0.92):
        return None, np.zeros((h, w), dtype=bool), False

    return bg_color, bg_mask, True


def _ring_contrast_stats(
    comp_mask: np.ndarray,
    lab: np.ndarray,
    active: np.ndarray,
    ring_radius: int = 2,
) -> tuple[float, float]:
    """Return ``(delta_e, luminance_diff)`` between a component interior and surrounding ring."""
    if cv2 is None:
        return 0.0, 0.0
    k = 2 * ring_radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    comp_u8 = comp_mask.astype(np.uint8)
    dilated = cv2.dilate(comp_u8, kernel) > 0
    ring = dilated & (~comp_mask) & active
    if int(np.count_nonzero(ring)) < 4:
        return 0.0, 0.0
    comp_lab = np.median(lab[comp_mask], axis=0)
    ring_lab = np.median(lab[ring], axis=0)
    de = delta_e_ciede2000_pair(comp_lab, ring_lab)
    lum_diff = abs(float(comp_lab[0]) - float(ring_lab[0]))
    return de, lum_diff


def _extract_protected_islands(
    candidate_mask: np.ndarray,
    lab: np.ndarray,
    active: np.ndarray,
    *,
    min_pixels: int,
    max_pixels: int,
    min_delta_e: float,
    min_lum_diff: float,
    compact_only: bool = False,
) -> np.ndarray:
    """Keep compact high-contrast islands (pupils, irises, catchlights, tiny marks).

    When ``compact_only`` is True, hollow outline rings and elongated strokes
    remain on the ``strokes`` layer instead of being promoted into ``micro-details``.
    """
    protected = np.zeros(candidate_mask.shape, dtype=bool)
    if cv2 is None or not np.any(candidate_mask):
        return protected
    num_labels, comp_labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask.astype(np.uint8), connectivity=8)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_pixels or area > max_pixels:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if compact_only and area > 24:
            aspect = max(bw, bh) / max(1, min(bw, bh))
            bbox_fill = area / max(1, bw * bh)
            if aspect > 2.5 or bbox_fill < 0.30:
                continue
        pad = 4
        y0, y1 = max(0, y - pad), min(lab.shape[0], y + bh + pad)
        x0, x1 = max(0, x - pad), min(lab.shape[1], x + bw + pad)
        sub_comp = comp_labels[y0:y1, x0:x1] == label_id
        sub_lab = lab[y0:y1, x0:x1]
        sub_active = active[y0:y1, x0:x1]
        de, lum_diff = _ring_contrast_stats(sub_comp, sub_lab, sub_active, ring_radius=2)
        if de >= min_delta_e or lum_diff >= min_lum_diff:
            protected[y0:y1, x0:x1] |= sub_comp
    return protected


def separate_ink_and_fills(prepared: PreparedImage, strategy: str) -> SeparationResult:
    """Separate border background, thin ink strokes, thick dark fills, and micro-details."""
    rgb, alpha, lab = prepared.rgb, prepared.alpha, prepared.lab
    h, w = alpha.shape
    active = alpha > 16
    work_area = h * w

    bg_tol = {"signature": 14.0, "logo": 9.5, "illustration": 11.5}.get(strategy, 11.0)
    bg_color, bg_mask, full_bleed = detect_background(rgb, lab, alpha, tolerance_de=bg_tol)

    l_star = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    max_detail_area = min(900, max(36, int(work_area * 0.006)))
    min_detail_px = 4 if work_area >= 40_000 else 2

    if strategy == "signature":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if cv2 is not None else np.mean(rgb, axis=2).astype(np.uint8)
        bg_l = float(rgb_array_to_lab(np.array(bg_color, dtype=np.float64))[0]) if bg_color is not None else float(np.percentile(l_star[active], 85))
        light_on_dark = bg_l < 40.0
        proc = (255 - gray) if light_on_dark else gray
        if cv2 is not None:
            denoised = cv2.GaussianBlur(proc, (3, 3), 0)
            block = max(11, (min(h, w) // 18) | 1)
            adaptive = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 9) > 0
            otsu_t, otsu_inv = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contrast_gate = ((bg_l - l_star) >= 14.0) if not light_on_dark else ((l_star - bg_l) >= 14.0)
            ink = (adaptive | (otsu_inv > 0)) & contrast_gate & active & (~bg_mask)
            # If image had no obvious background mask (e.g. uniform close-up), keep Otsu dark stroke pixels.
            if not np.any(ink) and np.any(otsu_inv > 0):
                ink = (otsu_inv > 0) & active & (denoised < max(120, float(otsu_t)))
        else:
            ink = (proc < 140) & active & (~bg_mask)
        protected_dark = _extract_protected_islands(
            ink, lab, active, min_pixels=min_detail_px, max_pixels=max(24, int(work_area * 0.004)),
            min_delta_e=18.0, min_lum_diff=18.0, compact_only=True,
        )
        # Keep strokes separated cleanly; detached dots live in micro-details.
        return SeparationResult(
            background_color=bg_color,
            background_mask=bg_mask,
            full_bleed_background=full_bleed,
            ink_stroke_mask=ink & (~protected_dark),
            dark_fill_mask=np.zeros((h, w), dtype=bool),
            fill_mask=np.zeros((h, w), dtype=bool),
            protected_dark_mask=protected_dark,
            protected_bright_mask=np.zeros((h, w), dtype=bool),
        )

    # Logo and illustration strategies: preserve dark line art separately from dark fills.
    fg = active & (~bg_mask)
    if not np.any(fg):
        return SeparationResult(
            background_color=bg_color,
            background_mask=bg_mask,
            full_bleed_background=full_bleed,
            ink_stroke_mask=np.zeros((h, w), dtype=bool),
            dark_fill_mask=np.zeros((h, w), dtype=bool),
            fill_mask=np.zeros((h, w), dtype=bool),
            protected_dark_mask=np.zeros((h, w), dtype=bool),
            protected_bright_mask=np.zeros((h, w), dtype=bool),
        )

    l_u8 = np.clip(l_star * 2.55, 0, 255).astype(np.uint8)
    k_size = max(5, min(13 if strategy == "illustration" else 9, (min(h, w) // 14) | 1))
    if cv2 is not None:
        bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        blackhat = cv2.morphologyEx(l_u8, cv2.MORPH_CLOSE, bh_kernel)
        # OpenCV blackhat = close(img) - img; compute directly for explicit float precision.
        bh_response = np.clip(blackhat.astype(np.int16) - l_u8.astype(np.int16), 0, 255)
    else:
        bh_response = np.zeros((h, w), dtype=np.int16)

    bh_thresh = 24 if strategy == "illustration" else 30
    # Keep dark_fill_mask restricted to genuinely neutral near-black masses (e.g. black hair/coats)
    # so dark navy caves, indigo robes, and dark brown hair stay in fill_mask for CIELAB clustering.
    dark_l_thresh = 12.0 if strategy == "illustration" else 14.0
    thin_dark_l_max = 36.0 if strategy == "illustration" else 38.0
    is_thin_dark = (
        ((bh_response >= bh_thresh) & (l_star <= thin_dark_l_max) & (chroma < 24.0))
        | ((bh_response >= 14) & (l_star <= 20.0) & (chroma < 14.0))
    )
    # Exclude dark chromatic navy/blue gaps sitting right between glowing high-chroma VFX streaks.
    if cv2 is not None:
        glow_seeds = ((l_star >= 56.0) & (chroma >= 26.0) & fg).astype(np.uint8)
        if np.any(glow_seeds):
            glow_zone = cv2.dilate(glow_seeds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            vfx_gap = glow_zone & (chroma >= 10.0) & (lab[:, :, 2] < -4.0)
            is_thin_dark = is_thin_dark & (~vfx_gap)

    is_solid_dark = (l_star <= dark_l_thresh) & (chroma < 8.5)
    dark_mask = (is_thin_dark | is_solid_dark) & fg

    # Split thin dark strokes (outlines, mouth lines, scar ticks, pupils) from thick neutral
    # black masses using Euclidean distance transform, without erasing interior linework.
    max_stroke_radius = max(2.2, min(4.5 if strategy == "illustration" else 4.0, min(h, w) / 140.0))
    dark_fill_mask = np.zeros((h, w), dtype=bool)
    ink_candidate_mask = dark_mask.copy()
    if cv2 is not None and np.any(dark_mask):
        padded = np.pad(is_solid_dark.astype(np.uint8), 1, mode="constant", constant_values=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        thick_seed = dist > max_stroke_radius
        if np.any(thick_seed):
            expand_r = max(2, int(np.ceil(max_stroke_radius)) + 1)
            expand_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * expand_r + 1, 2 * expand_r + 1))
            dark_fill_mask = (cv2.dilate(thick_seed.astype(np.uint8), expand_k) > 0) & is_solid_dark & fg
            ink_candidate_mask = dark_mask & (~dark_fill_mask)

    # Protect only genuinely compact, high-contrast islands (pupils, irises, catchlights, tiny marks).
    protected_dark = _extract_protected_islands(
        ink_candidate_mask,
        lab,
        active,
        min_pixels=min_detail_px,
        max_pixels=max_detail_area,
        min_delta_e=25.0,
        min_lum_diff=23.0,
        compact_only=True,
    )
    ink_stroke_mask = ink_candidate_mask & (~protected_dark)

    # Protect compact bright specular highlights (eye catchlights, hair highlights).
    bright_candidates = (l_star >= 84.0) & (chroma <= 18.0) & fg & (~dark_mask)
    protected_bright = _extract_protected_islands(
        bright_candidates,
        lab,
        active,
        min_pixels=min_detail_px,
        max_pixels=min(600, max(24, int(work_area * 0.004))),
        min_delta_e=26.0,
        min_lum_diff=24.0,
        compact_only=True,
    )

    fill_mask = fg & (~ink_stroke_mask) & (~dark_fill_mask) & (~protected_dark) & (~protected_bright)
    return SeparationResult(
        background_color=bg_color,
        background_mask=bg_mask,
        full_bleed_background=full_bleed,
        ink_stroke_mask=ink_stroke_mask,
        dark_fill_mask=dark_fill_mask,
        fill_mask=fill_mask,
        protected_dark_mask=protected_dark,
        protected_bright_mask=protected_bright,
    )


def trace_thin_stroke_polyline(comp_mask: np.ndarray) -> np.ndarray | None:
    """Extract an ordered polyline from a 1-px-thin stroke mask via iterative thinning.

    Returns ``None`` if the component is branched/looped or too thick for an open path.
    """
    if cv2 is None:
        return None
    ys, xs = np.nonzero(comp_mask)
    if len(xs) < 3:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = np.pad((comp_mask[y0:y1, x0:x1]).astype(np.uint8), 1, mode="constant", constant_values=0)

    # Quick Zhang-Suen-inspired peeling limited to 4 iterations (only called for thin strokes).
    skeleton = sub.copy()
    for _ in range(4):
        p = skeleton
        n_sum = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        )
        # Keep endpoints and ridge pixels so lines never vanish.
        changed = False
        for mode in (0, 1):
            center = p[1:-1, 1:-1] == 1
            p2, p3, p4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            p8, p9 = p[1:-1, :-2], p[:-2, :-2]
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond_neighbors = (n_sum >= 2) & (n_sum <= 6)
            if mode == 0:
                cond_prod = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond_prod = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            remove = center & cond_neighbors & (transitions == 1) & cond_prod
            if np.any(remove):
                skeleton[1:-1, 1:-1][remove] = 0
                changed = True
                p = skeleton
                n_sum = (
                    p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                    + p[1:-1, :-2] + p[1:-1, 2:]
                    + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
                )
        if not changed:
            break

    coords = np.argwhere(skeleton > 0)
    if len(coords) < 3 or len(coords) > 2000:
        return None
    pixel_set = {(int(r), int(c)) for r, c in coords}
    endpoints = []
    for r, c in pixel_set:
        deg = sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and (r + dr, c + dc) in pixel_set)
        if deg == 1:
            endpoints.append((r, c))
        elif deg >= 3:
            # Branched strokes render more faithfully as closed outline fills.
            return None
    if len(endpoints) != 2:
        return None

    ordered: list[tuple[int, int]] = [endpoints[0]]
    visited = {endpoints[0]}
    current = endpoints[0]
    while True:
        r, c = current
        next_pt = None
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            cand = (r + dr, c + dc)
            if cand in pixel_set and cand not in visited:
                next_pt = cand
                break
        if next_pt is None:
            break
        ordered.append(next_pt)
        visited.add(next_pt)
        current = next_pt

    if len(ordered) < 3 or len(visited) < int(len(pixel_set) * 0.85):
        return None
    # Convert back to full-mask (x, y) coordinates.
    return np.array([(c - 1 + x0, r - 1 + y0) for r, c in ordered], dtype=np.float64)


def component_color(rgb: np.ndarray, comp_mask: np.ndarray) -> tuple[int, int, int]:
    return sample_interior_color(rgb, comp_mask, min_erode_px=1.0, max_erode_px=4.0)
