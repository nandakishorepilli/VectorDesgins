"""Perceptual color utilities, interior sampling, and CIEDE2000 swatch merging."""
from __future__ import annotations

from math import atan2, cos, degrees, exp, pi, radians, sin, sqrt
from typing import Iterable

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - runtime dependency checked by engine
    cv2 = None


def rgb_to_hex(rgb: Iterable[int | float]) -> str:
    channels = [max(0, min(255, int(round(float(v))))) for v in list(rgb)[:3]]
    return "#%02x%02x%02x" % (channels[0], channels[1], channels[2])


def rgb_array_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB array (..., 3) in [0, 255] to CIE L*a*b* (D65)."""
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = linear @ matrix.T
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    scaled = xyz / xyz_ref
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(np.maximum(scaled, 0.0)), scaled / (3.0 * delta**2) + 4.0 / 29.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack((l_star, a_star, b_star), axis=-1)


def delta_e_ciede2000_pair(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Compute scalar CIEDE2000 color difference between two L*a*b* triples."""
    l1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    l2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    c1 = sqrt(a1 * a1 + b1 * b1)
    c2 = sqrt(a2 * a2 + b2 * b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2
    c1_p = sqrt(a1_p * a1_p + b1 * b1)
    c2_p = sqrt(a2_p * a2_p + b2 * b2)

    h1_p = 0.0 if (a1_p == 0.0 and b1 == 0.0) else degrees(atan2(b1, a1_p)) % 360.0
    h2_p = 0.0 if (a2_p == 0.0 and b2 == 0.0) else degrees(atan2(b2, a2_p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2_p - c1_p
    if c1_p * c2_p == 0.0:
        dh_p = 0.0
    else:
        diff = h2_p - h1_p
        if abs(diff) <= 180.0:
            dh_p = diff
        elif diff > 180.0:
            dh_p = diff - 360.0
        else:
            dh_p = diff + 360.0
    dh_cap = 2.0 * sqrt(c1_p * c2_p) * sin(radians(dh_p) * 0.5)

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)
    if c1_p * c2_p == 0.0:
        h_bar_p = h1_p + h2_p
    elif abs(h1_p - h2_p) <= 180.0:
        h_bar_p = 0.5 * (h1_p + h2_p)
    elif h1_p + h2_p < 360.0:
        h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
    else:
        h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    t = (
        1.0
        - 0.17 * cos(radians(h_bar_p - 30.0))
        + 0.24 * cos(radians(2.0 * h_bar_p))
        + 0.32 * cos(radians(3.0 * h_bar_p + 6.0))
        - 0.20 * cos(radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    s_l = 1.0 + (0.015 * ((l_bar_p - 50.0) ** 2)) / sqrt(20.0 + ((l_bar_p - 50.0) ** 2))
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -sin(2.0 * radians(d_theta)) * r_c

    return sqrt(
        (dl_p / s_l) ** 2
        + (dc_p / s_c) ** 2
        + (dh_cap / s_h) ** 2
        + r_t * (dc_p / s_c) * (dh_cap / s_h)
    )


def delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 color difference for arrays of matching shape (..., 3)."""
    a_lab = np.asarray(lab1, dtype=np.float64)
    b_lab = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = a_lab[..., 0], a_lab[..., 1], a_lab[..., 2]
    l2, a2, b2 = b_lab[..., 0], b_lab[..., 1], b_lab[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar7 = (0.5 * (c1 + c2)) ** 7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2
    c1_p = np.hypot(a1_p, b1)
    c2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    prod = c1_p * c2_p

    diff = h2_p - h1_p
    dh_p = np.where(prod == 0.0, 0.0, np.where(np.abs(diff) <= 180.0, diff, np.where(diff > 180.0, diff - 360.0, diff + 360.0)))
    dh_cap = 2.0 * np.sqrt(prod) * np.sin(np.radians(dh_p) * 0.5)

    dl_p = l2 - l1
    dc_p = c2_p - c1_p
    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        prod == 0.0,
        h_sum,
        np.where(np.abs(diff) <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))),
    )
    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    l_term = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_term) / np.sqrt(20.0 + l_term)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(2.0 * np.radians(d_theta)) * r_c

    value = (dl_p / s_l) ** 2 + (dc_p / s_c) ** 2 + (dh_cap / s_h) ** 2 + r_t * (dc_p / s_c) * (dh_cap / s_h)
    return np.sqrt(np.maximum(value, 0.0))


def sample_interior_color(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    min_erode_px: float = 1.5,
    max_erode_px: float = 5.0,
) -> tuple[int, int, int]:
    """Sample a region's true RGB color from its eroded interior (away from AA halos).

    Uses the Euclidean distance transform and per-channel median so anti-aliased
    boundary pixels and compression ringing do not bias the reconstructed swatch.
    """
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return (0, 0, 0)
    if cv2 is not None and binary.shape[0] >= 3 and binary.shape[1] >= 3:
        # Pad with zero so image-border pixels compute accurate interior distance.
        padded = np.pad(binary, 1, mode="constant", constant_values=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        max_dist = float(dist.max())
        if max_dist > 1.0:
            threshold = min(max_erode_px, max(min_erode_px, max_dist * 0.45))
            interior = dist >= threshold
            if int(np.count_nonzero(interior)) < 4:
                interior = dist >= max(1.0, max_dist * 0.5)
            if np.any(interior):
                pixels = rgb[interior]
            else:
                pixels = rgb[binary > 0]
        else:
            pixels = rgb[binary > 0]
    else:
        pixels = rgb[binary > 0]
    median = np.median(pixels.reshape(-1, 3), axis=0)
    return tuple(int(round(max(0.0, min(255.0, float(c))))) for c in median)


def sample_interior_mask(rgb: np.ndarray, mask: np.ndarray, erode_px: float = 1.5) -> np.ndarray:
    """Return boolean mask of interior pixels strictly inside ``mask`` away from edges."""
    binary = (mask > 0).astype(np.uint8)
    if cv2 is None or not np.any(binary):
        return binary > 0
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    interior = dist >= erode_px
    if int(np.count_nonzero(interior)) < max(32, int(np.count_nonzero(binary) * 0.05)):
        interior = dist >= max(1.0, erode_px * 0.65)
    if not np.any(interior):
        return binary > 0
    return interior


def merge_similar_swatches(
    swatches: list[tuple[int, int, int]],
    weights: list[float],
    threshold_de: float = 5.5,
    max_hue_diff_deg: float = 28.0,
) -> tuple[list[tuple[int, int, int]], dict[int, int]]:
    """Merge near-duplicate RGB swatches whose CIEDE2000 ΔE <= ``threshold_de``.

    Swatches are visited in descending weight order so dominant hues anchor the
    merged palette. Chromatic swatches with distinct hues or sharp luminance/chroma
    jumps (e.g. warm skin vs cool cyan rim light) are preserved separately.
    """
    if not swatches:
        return [], {}
    if threshold_de <= 0:
        return list(swatches), {index: index for index in range(len(swatches))}

    order = sorted(range(len(swatches)), key=lambda i: weights[i], reverse=True)
    labs = [rgb_array_to_lab(np.array(color, dtype=np.float64)) for color in swatches]
    merged: list[tuple[int, int, int]] = []
    merged_labs: list[np.ndarray] = []
    merged_weights: list[float] = []
    remap: dict[int, int] = {}

    for original_idx in order:
        color = swatches[original_idx]
        lab = labs[original_idx]
        chroma = float(np.hypot(lab[1], lab[2]))
        weight = max(1e-6, float(weights[original_idx]))
        best_idx = -1
        best_de = threshold_de + 1e-9
        for m_idx, m_lab in enumerate(merged_labs):
            de = delta_e_ciede2000_pair(lab, m_lab)
            if de > threshold_de or de >= best_de:
                continue
            m_chroma = float(np.hypot(m_lab[1], m_lab[2]))
            if abs(float(lab[0]) - float(m_lab[0])) > 14.0 or abs(chroma - m_chroma) > 18.0:
                continue
            if chroma >= 9.0 and m_chroma >= 9.0:
                h1 = degrees(atan2(float(lab[2]), float(lab[1]))) % 360.0
                h2 = degrees(atan2(float(m_lab[2]), float(m_lab[1]))) % 360.0
                diff = abs(h1 - h2)
                hue_diff = diff if diff <= 180.0 else 360.0 - diff
                if hue_diff > max_hue_diff_deg:
                    continue
            best_de = de
            best_idx = m_idx
        if best_idx >= 0:
            # Keep dominant anchor color when weight dominates; blend only closely matched peers.
            remap[original_idx] = best_idx
            total = merged_weights[best_idx] + weight
            if weight > merged_weights[best_idx] * 0.5:
                blended = (
                    (merged[best_idx][0] * merged_weights[best_idx] + color[0] * weight) / total,
                    (merged[best_idx][1] * merged_weights[best_idx] + color[1] * weight) / total,
                    (merged[best_idx][2] * merged_weights[best_idx] + color[2] * weight) / total,
                )
                merged[best_idx] = tuple(int(round(max(0.0, min(255.0, v)))) for v in blended)
                merged_labs[best_idx] = rgb_array_to_lab(np.array(merged[best_idx], dtype=np.float64))
            merged_weights[best_idx] = total
        else:
            remap[original_idx] = len(merged)
            merged.append(color)
            merged_labs.append(lab)
            merged_weights.append(weight)
    return merged, remap


def _stratified_color_sample(pixels_rgb: np.ndarray, max_samples: int = 50_000) -> np.ndarray:
    """Mix spatial samples with square-root balanced color-bucket representatives.

    Prevents large low-key backgrounds or bright VFX from drowning out smaller
    warm skin, hair, and robe midtones during CIELAB k-means clustering.
    """
    if len(pixels_rgb) <= max_samples:
        return pixels_rgb
    spatial_quota = max(1, int(max_samples * 0.35))
    stride = max(1, len(pixels_rgb) // spatial_quota)
    spatial = pixels_rgb[::stride][:spatial_quota]

    buckets = (pixels_rgb // 16).astype(np.int32)
    packed = (buckets[:, 0] << 8) | (buckets[:, 1] << 4) | buckets[:, 2]
    order = np.argsort(packed, kind="mergesort")
    sorted_packed = packed[order]
    sorted_rgb = pixels_rgb[order]
    _, split_idx, counts = np.unique(sorted_packed, return_index=True, return_counts=True)

    diverse_quota = max_samples - len(spatial)
    # Use sqrt(count) allocation so midtones get strong representation without letting 1-px speckles dominate.
    sqrt_weights = np.sqrt(np.maximum(1.0, counts.astype(np.float64)))
    weight_sum = float(sqrt_weights.sum()) or 1.0
    diverse_parts: list[np.ndarray] = []
    for start, cnt, w in zip(split_idx, counts, sqrt_weights):
        take = max(4, min(int(cnt), int(round(diverse_quota * (float(w) / weight_sum)))))
        step = max(1, int(cnt) // take)
        diverse_parts.append(sorted_rgb[start : start + cnt : step][:take])
    diverse = np.vstack(diverse_parts) if diverse_parts else spatial
    if len(diverse) > diverse_quota:
        diverse = diverse[:: max(1, len(diverse) // max(1, diverse_quota))][:diverse_quota]
    return np.vstack((spatial, diverse))


def cluster_fill_palette(
    rgb: np.ndarray,
    fill_mask: np.ndarray,
    max_colors: int,
    merge_de: float = 5.0,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Cluster fill pixels in perceptual CIELAB space using eroded interiors for centroids.

    Returns ``(label_map, palette_rgb)`` where pixels outside ``fill_mask`` are ``-1``.
    """
    h, w = fill_mask.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    active = fill_mask > 0
    if not np.any(active):
        return labels, []

    # Sample k-means training pixels preferentially from eroded interiors away from AA edges.
    interior = sample_interior_mask(rgb, fill_mask, erode_px=1.5) & active
    train_pixels_rgb = rgb[interior] if int(np.count_nonzero(interior)) >= max(32, max_colors * 4) else rgb[active]
    train_pixels_rgb = _stratified_color_sample(train_pixels_rgb, max_samples=50_000)
    train_lab = rgb_array_to_lab(train_pixels_rgb).astype(np.float32)

    # Cap cluster count to distinct coarse buckets so flat logos don't over-split.
    coarse_unique = len(np.unique((train_pixels_rgb // 16), axis=0))
    k = max(1, min(max_colors, len(train_lab), max(1, coarse_unique)))

    if k == 1 or cv2 is None:
        center_rgb = sample_interior_color(rgb, fill_mask)
        labels[active] = 0
        return labels, [center_rgb]

    # Deterministic OpenCV k-means seeding for reproducible reconstructions.
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, _, centers_lab = cv2.kmeans(train_lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Assign all active fill pixels in LAB space (chunked to keep memory modest).
    active_coords = np.argwhere(active)
    active_lab = rgb_array_to_lab(rgb[active]).astype(np.float32)
    assigned = np.empty(len(active_lab), dtype=np.int32)
    chunk_size = 65_536
    for start in range(0, len(active_lab), chunk_size):
        chunk = active_lab[start : start + chunk_size]
        diff = chunk[:, None, :] - centers_lab[None, :, :]
        assigned[start : start + chunk_size] = np.argmin(np.sum(diff * diff, axis=2), axis=1)

    labels[active_coords[:, 0], active_coords[:, 1]] = assigned

    # Re-sample each cluster's swatch from its eroded interior mask in unmodified RGB.
    raw_swatches: list[tuple[int, int, int]] = []
    raw_weights: list[float] = []
    present_indices: list[int] = []
    for idx in range(k):
        cluster_mask = labels == idx
        count = int(np.count_nonzero(cluster_mask))
        if count == 0:
            continue
        present_indices.append(idx)
        raw_swatches.append(sample_interior_color(rgb, cluster_mask, min_erode_px=1.0, max_erode_px=4.0))
        raw_weights.append(float(count))

    merged_palette, remap = merge_similar_swatches(raw_swatches, raw_weights, threshold_de=merge_de)
    lut = np.full(k, -1, dtype=np.int32)
    for pos, orig_idx in enumerate(present_indices):
        lut[orig_idx] = remap[pos]
    labels[active] = lut[labels[active]]
    return labels, merged_palette


def merge_adjacent_regions(
    labels: np.ndarray,
    rgb: np.ndarray,
    palette: list[tuple[int, int, int]],
    *,
    min_region_area: int,
    merge_de: float = 5.0,
    max_hue_diff_deg: float = 34.0,
    protect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Smooth 1-px speckle noise and merge adjacent low-ΔE regions before vectorization.

    Reduces jagged multi-curve shards across graded backgrounds and VFX while
    preserving warm/cool hue boundaries.  ``protect_mask`` is deliberately
    applied *before* component merging: it reserves glyph/halo pixels and a
    one-pixel neighbourhood so high-contrast lettering cannot be joined to a
    similarly coloured backdrop and subsequently reappear as white slivers.
    """
    if cv2 is None or not palette:
        return labels, palette

    out_labels = labels.copy()
    active = out_labels >= 0
    if not np.any(active):
        return out_labels, palette

    if protect_mask is None:
        protected = np.zeros_like(active, dtype=bool)
    else:
        if protect_mask.shape != out_labels.shape:
            raise ValueError("protect_mask must match labels dimensions.")
        protected = protect_mask.astype(bool) & active
        # A one-pixel fence also protects the anti-aliased outer halo around
        # type and ink.  It is intentionally small so ordinary flat regions
        # retain the existing merge behaviour.
        protected = cv2.dilate(protected.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        protected &= active

    # Step 1: Lightly suppress isolated 1-px spurs via 4-neighbor majority only inside active labels.
    h, w = out_labels.shape
    if h >= 3 and w >= 3:
        center = out_labels[1:-1, 1:-1]
        up = out_labels[:-2, 1:-1]
        down = out_labels[2:, 1:-1]
        left = out_labels[1:-1, :-2]
        right = out_labels[1:-1, 2:]
        isolated = (
            (center >= 0)
            & (~protected[1:-1, 1:-1])
            & (up >= 0)
            & (up == down)
            & (up == left)
            & (up == right)
            & (center != up)
        )
        if np.any(isolated):
            out_labels[1:-1, 1:-1][isolated] = up[isolated]

    # Step 2: Merge adjacent connected components whose interior sampled colors are within merge_de
    # and whose hues do not cross warm/cool boundaries.
    comp_map = np.full((h, w), -1, dtype=np.int32)
    comp_areas: list[int] = []
    comp_colors: list[tuple[int, int, int]] = []
    comp_labs: list[np.ndarray] = []
    comp_orig_labels: list[int] = []

    for label_idx in range(len(palette)):
        mask = (out_labels == label_idx).astype(np.uint8)
        if not np.any(mask):
            continue
        num_c, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for cid in range(1, num_c):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            x, y, bw, bh = (
                int(stats[cid, cv2.CC_STAT_LEFT]),
                int(stats[cid, cv2.CC_STAT_TOP]),
                int(stats[cid, cv2.CC_STAT_WIDTH]),
                int(stats[cid, cv2.CC_STAT_HEIGHT]),
            )
            sub_mask = cc[y : y + bh, x : x + bw] == cid
            comp_id = len(comp_areas)
            comp_map[y : y + bh, x : x + bw][sub_mask] = comp_id
            comp_areas.append(area)
            comp_orig_labels.append(label_idx)
            if area < 9 or bw < 3 or bh < 3:
                color = palette[label_idx]
            else:
                color = sample_interior_color(rgb[y : y + bh, x : x + bw], sub_mask, min_erode_px=1.0, max_erode_px=4.0)
            comp_colors.append(color)
            comp_labs.append(rgb_array_to_lab(np.array(color, dtype=np.float64)))

    n_comp = len(comp_areas)
    if n_comp <= 1:
        return out_labels, palette
    protected_cids = set(np.unique(comp_map[protected]).tolist()) if np.any(protected) else set()
    comp_protected = [cid in protected_cids for cid in range(n_comp)]

    # Collect 4-connected adjacency edges between distinct components.
    adj_pairs_h = np.column_stack((comp_map[:, :-1][comp_map[:, :-1] != comp_map[:, 1:]], comp_map[:, 1:][comp_map[:, :-1] != comp_map[:, 1:]]))
    adj_pairs_v = np.column_stack((comp_map[:-1, :][comp_map[:-1, :] != comp_map[1:, :]], comp_map[1:, :][comp_map[:-1, :] != comp_map[1:, :]]))
    pairs = np.vstack((adj_pairs_h, adj_pairs_v))
    valid_pairs = pairs[(pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)]
    if len(valid_pairs) == 0:
        return out_labels, palette

    a_min = np.minimum(valid_pairs[:, 0], valid_pairs[:, 1])
    b_max = np.maximum(valid_pairs[:, 0], valid_pairs[:, 1])
    unique_edges, edge_counts = np.unique(np.column_stack((a_min, b_max)), axis=0, return_counts=True)

    parent = list(range(n_comp))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    # Sort edges by shared boundary length descending so substantial contiguous regions merge cleanly.
    edge_order = np.argsort(-edge_counts)
    for e_idx in edge_order:
        u = find(int(unique_edges[e_idx, 0]))
        v = find(int(unique_edges[e_idx, 1]))
        if u == v:
            continue
        # Do not merge either side of a protected glyph or its halo.  Track
        # this at union-find roots so a protected child remains protected after
        # earlier merges; one swatch may occur in unrelated typography pieces.
        if comp_protected[u] or comp_protected[v]:
            continue
        # Keep larger component as root so dominant swatch anchors merged region.
        if comp_areas[u] < comp_areas[v]:
            u, v = v, u
        lab_u, lab_v = comp_labs[u], comp_labs[v]
        de = delta_e_ciede2000_pair(lab_u, lab_v)
        cu = float(np.hypot(lab_u[1], lab_u[2]))
        cv_val = float(np.hypot(lab_v[1], lab_v[2]))
        hue_diff = 0.0
        if cu >= 9.0 and cv_val >= 9.0:
            hu = degrees(atan2(float(lab_u[2]), float(lab_u[1]))) % 360.0
            hv = degrees(atan2(float(lab_v[2]), float(lab_v[1]))) % 360.0
            diff = abs(hu - hv)
            hue_diff = diff if diff <= 180.0 else 360.0 - diff

        # Absorb genuinely tiny low-contrast specks into touching same-temperature neighbors,
        # without erasing bright/chromatic rim-light accents or warm/cool details.
        is_tiny_noise = (
            comp_areas[v] < max(4, min_region_area // 2)
            and de <= merge_de * 1.6
            and (cu < 9.0 or cv_val < 9.0 or hue_diff <= max_hue_diff_deg + 6.0)
        )
        if not is_tiny_noise:
            if de > merge_de:
                continue
            if abs(float(lab_u[0]) - float(lab_v[0])) > 12.0 or abs(cu - cv_val) > 18.0:
                continue
            if cu >= 9.0 and cv_val >= 9.0 and hue_diff > max_hue_diff_deg:
                continue
        parent[v] = u
        comp_areas[u] += comp_areas[v]
        comp_protected[u] = comp_protected[u] or comp_protected[v]

    # Remap merged roots while keeping protected roots distinct from unprotected regions
    # and keeping disconnected same-swatch islands compact.
    prot_roots: dict[int, int] = {}
    new_palette: list[tuple[int, int, int]] = []
    unprot_roots: list[int] = []
    unprot_colors: list[tuple[int, int, int]] = []
    unprot_weights: list[float] = []
    unprot_root_to_idx: dict[int, int] = {}
    seen_roots: set[int] = set()

    for cid in range(n_comp):
        root = find(cid)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        if comp_protected[root]:
            orig_lbl = comp_orig_labels[root]
            if orig_lbl not in prot_roots:
                prot_roots[orig_lbl] = len(new_palette)
                new_palette.append(comp_colors[root])
        else:
            unprot_root_to_idx[root] = len(unprot_roots)
            unprot_roots.append(root)
            unprot_colors.append(comp_colors[root])
            unprot_weights.append(float(comp_areas[root]))

    compact_de = min(2.0, max(1.0, merge_de * 0.4))
    unprot_palette, unprot_remap = merge_similar_swatches(
        unprot_colors,
        unprot_weights,
        threshold_de=compact_de,
        max_hue_diff_deg=min(15.0, max_hue_diff_deg * 0.6),
    )
    offset = len(new_palette)
    new_palette.extend(unprot_palette)

    comp_lut = np.full(n_comp, -1, dtype=np.int32)
    for cid in range(n_comp):
        root = find(cid)
        if comp_protected[root]:
            comp_lut[cid] = prot_roots[comp_orig_labels[root]]
        else:
            comp_lut[cid] = offset + unprot_remap[unprot_root_to_idx[root]]

    valid_mask = comp_map >= 0
    new_labels = np.full((h, w), -1, dtype=np.int32)
    new_labels[valid_mask] = comp_lut[comp_map[valid_mask]]
    return new_labels, new_palette


def hue_difference_deg(rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]) -> float:
    """Return CIELAB hue-angle difference in degrees [0, 180]."""
    lab_a = rgb_array_to_lab(np.array(rgb_a, dtype=np.float64))
    lab_b = rgb_array_to_lab(np.array(rgb_b, dtype=np.float64))
    ha = degrees(atan2(float(lab_a[2]), float(lab_a[1]))) % 360.0
    hb = degrees(atan2(float(lab_b[2]), float(lab_b[1]))) % 360.0
    diff = abs(ha - hb)
    return diff if diff <= 180.0 else 360.0 - diff


def mean_delta_e_stats(rgb_a: np.ndarray, rgb_b: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Return ``(mean_delta_e, p95_delta_e)`` between two HxWx3 uint8 RGB images."""
    lab_a = rgb_array_to_lab(rgb_a)
    lab_b = rgb_array_to_lab(rgb_b)
    if mask is not None:
        m = mask.astype(bool)
        if not np.any(m):
            return 0.0, 0.0
        de = delta_e_ciede2000(lab_a[m], lab_b[m])
    else:
        de = delta_e_ciede2000(lab_a, lab_b).reshape(-1)
    return float(np.mean(de)), float(np.percentile(de, 95))
