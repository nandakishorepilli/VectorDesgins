"""Image-to-editable-vector reconstruction engine (local OpenCV/NumPy pipeline).

Keeps image analysis strictly separated from Vector IR / SVG serialization:
1. EXIF-safe ingestion & exact pixel-boundary canvas transform (zero edge bleed).
2. Border-connected background detection (preserves enclosed eye sclera/highlights).
3. Ink-vs-fill separation via morphological blackhat + distance transform.
4. High-contrast micro-detail protection (pupils, irises, catchlights, scar ticks).
5. Interior-eroded CIELAB palette clustering + CIEDE2000 swatch merging.
6. Self-intersection cleanup & corner-aware cubic Bezier fitting (strict M/L/C/Z).
7. Deterministic layer ordering: background -> fills -> shading -> strokes -> micro-details.

No trained ML model or external AI API is used or claimed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from reconstruction.color import (
    cluster_fill_palette,
    delta_e_ciede2000_pair,
    merge_adjacent_regions,
    rgb_array_to_lab,
    rgb_to_hex,
    sample_interior_color,
)
from reconstruction.curve_fitting import fit_contour_to_commands
from reconstruction.geometry_cleanup import clean_contour
from reconstruction.segmentation import (
    LAYER_ORDER,
    CanvasTransform,
    prepare_image,
    separate_ink_and_fills,
    trace_thin_stroke_polyline,
)
from vector_engine.svg_generator import document_to_svg

try:
    import cv2
except ImportError:  # pragma: no cover - documented dependency
    cv2 = None


Strategy = Literal["auto", "signature", "logo", "illustration"]
MAX_RECONSTRUCTION_SHAPES = 1200
STRATEGY_SHAPE_BUDGETS: dict[str, int] = {
    "signature": 450,
    "logo": 400,
    "illustration": 650,
}
STRATEGY_COMMAND_BUDGETS: dict[str, int] = {
    "signature": 6000,
    "logo": 6000,
    "illustration": 9500,
}

_LAYER_NAMES: dict[str, str] = {
    "background": "Background",
    "fills": "Base fills",
    "shading": "Shading",
    "strokes": "Ink strokes",
    "micro-details": "Micro-details",
}
_LAYER_PREFIX: dict[str, str] = {
    "background": "bg",
    "fills": "fill",
    "shading": "shade",
    "strokes": "stroke",
    "micro-details": "detail",
}


@dataclass(frozen=True)
class ReconstructionResult:
    svg: str
    document: dict
    strategy: str
    dominant_colors: tuple[str, ...]
    boundary_preview: Image.Image
    region_count: int
    svg_path_count: int = 0
    node_count: int = 0
    curve_segment_count: int = 0
    corner_count: int = 0
    layer_counts: dict[str, int] = field(default_factory=dict)
    canvas_size: tuple[int, int] = (0, 0)
    view_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    source_mode: str = "reconstruction"


@dataclass
class _RegionCandidate:
    layer_id: str
    mask_area: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in working pixels
    color_rgb: tuple[int, int, int]
    color_hex: str
    commands: list[dict]
    corner_count: int
    is_stroke_line: bool = False
    stroke_width: float = 0.0
    protected: bool = False
    contrast_de: float = 0.0
    salience: float = 0.0
    painted_area: float = 0.0
    closed: bool = True


def _choose_strategy(rgb: np.ndarray, requested: Strategy) -> str:
    if requested != "auto":
        return requested
    unique = len(np.unique((rgb.reshape(-1, 3) // 32), axis=0))
    saturation = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    mostly_neutral = float(np.mean(saturation < 20)) > 0.8

    # Compute border uniformity, edge density, and foreground stroke thickness
    # to separate thin line-art signatures from solid logos and complex scenes.
    if cv2 is not None and rgb.shape[0] >= 8 and rgb.shape[1] >= 8:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
        bg_val = int(round(float(np.median(border))))
        border_std = float(np.std(border.astype(np.float64)))
        fg = (np.abs(gray.astype(np.int16) - bg_val) > 30).astype(np.uint8)
        edge_density = float(np.mean(cv2.Canny(gray, 80, 160) > 0))
        if np.any(fg):
            dt = cv2.distanceTransform(fg, cv2.DIST_L2, 3)
            fg_dt = dt[fg > 0]
            med_dt = float(np.median(fg_dt))
            p90_dt = float(np.percentile(fg_dt, 90))
        else:
            med_dt = 0.0
            p90_dt = 0.0
    else:
        border_std = 999.0
        edge_density = 1.0
        med_dt = 0.0
        p90_dt = 0.0

    # 1. Neutral, very low-color graphics: only genuinely thin line art belongs
    # in `signature`; solid/emblem marks route to `logo` so fills aren't hollowed out.
    if mostly_neutral and unique < 18:
        if med_dt <= 2.4 and p90_dt <= 5.5:
            return "signature"
        return "logo"

    # 2. Flat/clean graphic logos have a uniform border and low edge density.
    # Portraits and scenes with busy/non-uniform borders go to `illustration`.
    if border_std <= 5.0 and edge_density <= 0.055 and unique < 95:
        return "logo"
    return "illustration"


def _draw_preview_commands(edge_preview: np.ndarray, commands: list[dict], transform: CanvasTransform) -> None:
    """Draw fitted path anchors/segments onto the working-resolution boundary preview."""
    if cv2 is None or not commands:
        return
    sx = transform.work_width / max(1.0, float(transform.width))
    sy = transform.work_height / max(1.0, float(transform.height))
    pts: list[tuple[int, int]] = []
    closed = False
    cur = (0.0, 0.0)
    for cmd in commands:
        code = cmd["cmd"]
        if code in {"M", "L"}:
            cur = (float(cmd["x"]), float(cmd["y"]))
            pts.append((int(round(cur[0] * sx)), int(round(cur[1] * sy))))
        elif code == "C":
            p0 = np.array(cur, dtype=np.float64)
            p1 = np.array([float(cmd["x1"]), float(cmd["y1"])], dtype=np.float64)
            p2 = np.array([float(cmd["x2"]), float(cmd["y2"])], dtype=np.float64)
            p3 = np.array([float(cmd["x"]), float(cmd["y"])], dtype=np.float64)
            for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                inv = 1.0 - t
                pt = inv**3 * p0 + 3 * inv**2 * t * p1 + 3 * inv * t**2 * p2 + t**3 * p3
                pts.append((int(round(float(pt[0]) * sx)), int(round(float(pt[1]) * sy))))
            cur = (float(p3[0]), float(p3[1]))
        elif code == "Z":
            closed = True
    if len(pts) >= 2:
        arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        arr[:, 0, 0] = np.clip(arr[:, 0, 0], 0, transform.work_width - 1)
        arr[:, 0, 1] = np.clip(arr[:, 0, 1], 0, transform.work_height - 1)
        cv2.polylines(edge_preview, [arr], isClosed=closed, color=255, thickness=1)


def _compute_salience(
    layer_id: str,
    mask_area: int,
    bbox: tuple[int, int, int, int],
    contrast_de: float,
) -> float:
    _, _, bw, bh = bbox
    compactness = mask_area / max(1, bw * bh)
    contrast = max(1.0, float(contrast_de))
    if layer_id == "micro-details":
        return float((min(mask_area, 400) ** 0.5) * contrast * (0.5 + 0.5 * compactness))
    if layer_id == "strokes":
        return float((mask_area ** 0.7) * contrast)
    return float(mask_area) * (1.0 + 0.04 * contrast)


def _contour_to_candidate(
    contour: np.ndarray,
    *,
    layer_id: str,
    mask_area: int,
    bbox: tuple[int, int, int, int],
    color_rgb: tuple[int, int, int],
    transform: CanvasTransform,
    detail: int,
    angle_threshold_deg: float,
    closed: bool = True,
    is_stroke_line: bool = False,
    stroke_width: float = 0.0,
    protected: bool = False,
    contrast_de: float = 0.0,
    painted_area: float | None = None,
) -> _RegionCandidate | None:
    mapped = transform.map_points(contour)
    cleaned = clean_contour(mapped, closed=closed, min_dist=0.25)
    min_pts = 3 if closed else 2
    if len(cleaned) < min_pts:
        return None
    commands, corners = fit_contour_to_commands(
        cleaned,
        detail=detail,
        closed=closed,
        angle_threshold_deg=angle_threshold_deg,
        clamp_bounds=(float(transform.width), float(transform.height)),
        pixel_scale=transform.pixel_scale,
    )
    if closed and len(commands) < 4:
        return None
    eff_painted = float(painted_area) if painted_area is not None else float(mask_area)
    return _RegionCandidate(
        layer_id=layer_id,
        mask_area=mask_area,
        bbox=bbox,
        color_rgb=color_rgb,
        color_hex=rgb_to_hex(color_rgb),
        commands=commands,
        corner_count=corners,
        is_stroke_line=is_stroke_line,
        stroke_width=stroke_width,
        protected=protected,
        contrast_de=contrast_de,
        salience=_compute_salience(layer_id, mask_area, bbox, contrast_de),
        painted_area=eff_painted,
        closed=closed,
    )


def _extract_component_candidates(
    mask: np.ndarray,
    rgb: np.ndarray,
    *,
    layer_id: str,
    transform: CanvasTransform,
    detail: int,
    min_pixels: int,
    angle_threshold_deg: float,
    allow_open_strokes: bool = False,
    protected: bool = False,
    fixed_color_rgb: tuple[int, int, int] | None = None,
    lab: np.ndarray | None = None,
    active: np.ndarray | None = None,
) -> list[_RegionCandidate]:
    """Extract clean filled contours (or open centerline strokes for 1-px lines)."""
    if cv2 is None or not np.any(mask):
        return []
    candidates: list[_RegionCandidate] = []
    num_labels, comp_labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for label_id in range(1, num_labels):
        px_area = int(stats[label_id, cv2.CC_STAT_AREA])
        if px_area < min_pixels:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        sub_mask = comp_labels[y : y + bh, x : x + bw] == label_id
        color = fixed_color_rgb if fixed_color_rgb is not None else sample_interior_color(
            rgb[y : y + bh, x : x + bw], sub_mask, min_erode_px=1.0, max_erode_px=4.0
        )
        contrast_de = 0.0
        if lab is not None and active is not None and layer_id in {"strokes", "micro-details"}:
            contrast_de, _ = _submask_ring_contrast(sub_mask, lab, active, (x, y, bw, bh))

        # For thin unbranched 1-px lines (e.g. mouth lines, scar ticks), emit an editable
        # open stroked path instead of a zero-area flattened contour ribbon.
        if allow_open_strokes and px_area >= 4:
            padded = np.pad(sub_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
            dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
            max_dt = float(dist.max())
            if max_dt <= 1.25:
                # Offset full mask view via slice only when tracing succeeds.
                full_comp = np.zeros_like(mask, dtype=bool)
                full_comp[y : y + bh, x : x + bw] = sub_mask
                poly = trace_thin_stroke_polyline(full_comp)
                if poly is not None:
                    sw = max(1.0, round(max(1.0, max_dt * 1.8) * transform.pixel_scale, 2))
                    cand = _contour_to_candidate(
                        poly,
                        layer_id=layer_id,
                        mask_area=px_area,
                        bbox=(x, y, bw, bh),
                        color_rgb=color,
                        transform=transform,
                        detail=detail,
                        angle_threshold_deg=angle_threshold_deg,
                        closed=False,
                        is_stroke_line=True,
                        stroke_width=sw,
                        protected=protected,
                        contrast_de=contrast_de,
                    )
                    if cand is not None:
                        candidates.append(cand)
                        continue

        # Standard contour extraction using RETR_CCOMP so hollow ink rings (eyelids,
        # signature loops, glasses frames) NEVER paint a solid black fill over interior
        # white sclera or skin fills.
        padded = np.pad(sub_mask.astype(np.uint8) * 255, 1, mode="constant", constant_values=0)
        contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue

        # Detect whether this component contains any interior hole (hierarchy[0][i][3] >= 0).
        has_hole = bool(allow_open_strokes and any(int(hierarchy[0][i][3]) >= 0 for i in range(len(contours))))
        if has_hole:
            dist_pad = np.pad(sub_mask.astype(np.uint8), 1, mode="constant", constant_values=0)
            dist = cv2.distanceTransform(dist_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
            nonzero_dt = dist[sub_mask]
            ring_radius = float(np.percentile(nonzero_dt, 85)) if len(nonzero_dt) else 1.0
            # Each hole boundary is stroked separately, so keep per-edge width at half
            # the ribbon thickness to avoid double-width black rings over interiors.
            ring_sw = max(1.0, round(min(2.6, max(1.0, ring_radius * 1.05)) * transform.pixel_scale, 2))
            for contour in contours:
                c_area = float(cv2.contourArea(contour))
                if len(contour) < 3 or c_area < 4.0:
                    continue
                shifted = contour.reshape(-1, 2).astype(np.float64) - 1.0 + np.array([x, y], dtype=np.float64)
                cand = _contour_to_candidate(
                    shifted,
                    layer_id=layer_id,
                    mask_area=px_area,
                    bbox=(x, y, bw, bh),
                    color_rgb=color,
                    transform=transform,
                    detail=detail,
                    angle_threshold_deg=angle_threshold_deg,
                    closed=True,
                    is_stroke_line=True,
                    stroke_width=ring_sw,
                    protected=protected,
                    contrast_de=contrast_de,
                    painted_area=c_area,
                )
                if cand is not None:
                    candidates.append(cand)
            continue

        for contour_idx, contour in enumerate(contours):
            if int(hierarchy[0][contour_idx][3]) >= 0:
                continue
            if len(contour) < 3:
                continue
            c_area = float(cv2.contourArea(contour))
            shifted = contour.reshape(-1, 2).astype(np.float64) - 1.0 + np.array([x, y], dtype=np.float64)
            # Guard against zero-area sliver contours on non-protected fills.
            if not protected and c_area < max(1.0, min_pixels * 0.4):
                if allow_open_strokes and px_area >= min_pixels:
                    sw = max(1.0, round(1.2 * transform.pixel_scale, 2))
                    cand = _contour_to_candidate(
                        shifted,
                        layer_id=layer_id,
                        mask_area=px_area,
                        bbox=(x, y, bw, bh),
                        color_rgb=color,
                        transform=transform,
                        detail=detail,
                        angle_threshold_deg=angle_threshold_deg,
                        closed=True,
                        is_stroke_line=True,
                        stroke_width=sw,
                        protected=protected,
                        contrast_de=contrast_de,
                        painted_area=c_area,
                    )
                    if cand is not None:
                        candidates.append(cand)
                continue
            cand = _contour_to_candidate(
                shifted,
                layer_id=layer_id,
                mask_area=px_area,
                bbox=(x, y, bw, bh),
                color_rgb=color,
                transform=transform,
                detail=detail,
                angle_threshold_deg=angle_threshold_deg,
                closed=True,
                is_stroke_line=False,
                stroke_width=0.0,
                protected=protected,
                contrast_de=contrast_de,
                painted_area=c_area,
            )
            if cand is not None:
                candidates.append(cand)
    return candidates


def _is_shading_region(
    mask_or_sub: np.ndarray,
    comp_rgb: tuple[int, int, int],
    lab: np.ndarray,
    active: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> bool:
    """Classify a fill region as shading when significantly darker than a same-hue neighbor."""
    if cv2 is None:
        return False
    x, y, bw, bh = bbox
    pad = 5
    y0, y1 = max(0, y - pad), min(lab.shape[0], y + bh + pad)
    x0, x1 = max(0, x - pad), min(lab.shape[1], x + bw + pad)
    if mask_or_sub.shape == lab.shape[:2]:
        sub_comp = mask_or_sub[y0:y1, x0:x1]
    else:
        sub_comp = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        sub_comp[y - y0 : y - y0 + bh, x - x0 : x - x0 + bw] = mask_or_sub
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ring = (cv2.dilate(sub_comp.astype(np.uint8), kernel) > 0) & (~sub_comp) & active[y0:y1, x0:x1]
    if int(np.count_nonzero(ring)) < 12:
        return False
    comp_lab = rgb_array_to_lab(np.array(comp_rgb, dtype=np.float64))
    # Exclude dark ink neighbors when evaluating surrounding base fill color.
    ring_labs = lab[y0:y1, x0:x1][ring]
    non_ink_ring = ring_labs[ring_labs[:, 0] > float(comp_lab[0]) + 10.0]
    if len(non_ink_ring) < max(8, int(len(ring_labs) * 0.25)):
        return False
    neighbor_lab = np.median(non_ink_ring, axis=0)
    l_diff = float(neighbor_lab[0]) - float(comp_lab[0])
    # Cel shading is a restrained local value shift.  Large dark-brown blocks
    # are usually hair/coat fills or compression artefacts, not face/haori
    # shadows; keeping them out of the shading layer prevents them from being
    # painted over neighbouring contours after curve fitting.
    if l_diff < 8.0 or l_diff > 30.0 or float(comp_lab[0]) < 32.0:
        return False
    comp_chroma = float(np.hypot(comp_lab[1], comp_lab[2]))
    neigh_chroma = float(np.hypot(neighbor_lab[1], neighbor_lab[2]))
    if comp_chroma < 6.0 and neigh_chroma < 6.0:
        return True
    if comp_chroma < 6.0 or neigh_chroma < 6.0:
        return False
    # Convert neighbor LAB back via approximate hue angle directly in LAB space.
    h1 = np.degrees(np.arctan2(comp_lab[2], comp_lab[1])) % 360.0
    h2 = np.degrees(np.arctan2(neighbor_lab[2], neighbor_lab[1])) % 360.0
    diff = abs(float(h1 - h2))
    hue_diff = diff if diff <= 180.0 else 360.0 - diff
    return hue_diff <= 24.0 and abs(comp_chroma - neigh_chroma) <= 22.0


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _deduplicate_candidates(candidates: list[_RegionCandidate]) -> list[_RegionCandidate]:
    """Drop near-identical duplicate shapes within the same layer without touching micro-details."""
    kept: list[_RegionCandidate] = []
    for cand in candidates:
        if cand.protected or cand.layer_id in {"background", "micro-details"}:
            kept.append(cand)
            continue
        cand_lab = rgb_array_to_lab(np.array(cand.color_rgb, dtype=np.float64))
        duplicate = False
        for existing in kept:
            if existing.layer_id != cand.layer_id:
                continue
            if _bbox_iou(existing.bbox, cand.bbox) < 0.92:
                continue
            area_ratio = min(existing.mask_area, cand.mask_area) / max(1, max(existing.mask_area, cand.mask_area))
            if area_ratio < 0.90:
                continue
            if delta_e_ciede2000_pair(cand_lab, rgb_array_to_lab(np.array(existing.color_rgb, dtype=np.float64))) <= 6.0:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _commands_to_polyline(commands: list[dict]) -> tuple[np.ndarray, bool]:
    """Flatten M/L/Q/C/Z commands into an anchor polyline for safe budget simplification."""
    pts: list[tuple[float, float]] = []
    closed = False
    for cmd in commands:
        code = cmd["cmd"]
        if code in {"M", "L", "Q", "C"}:
            pts.append((float(cmd["x"]), float(cmd["y"])))
        elif code == "Z":
            closed = True
    if not pts:
        return np.zeros((0, 2), dtype=np.float64), closed
    return np.asarray(pts, dtype=np.float64), closed


def _simplify_commands_rdp(commands: list[dict], epsilon: float) -> list[dict]:
    """Apply Douglas-Peucker simplification via OpenCV on anchor points of heavy paths."""
    if cv2 is None or len(commands) <= 6:
        return commands
    pts, closed = _commands_to_polyline(commands)
    min_pts = 3 if closed else 2
    if len(pts) <= min_pts:
        return commands
    approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), float(epsilon), closed)
    simplified = approx.reshape(-1, 2).astype(np.float64)
    if len(simplified) < min_pts:
        return commands
    out: list[dict] = [{"cmd": "M", "x": float(simplified[0, 0]), "y": float(simplified[0, 1])}]
    out.extend({"cmd": "L", "x": float(x), "y": float(y)} for x, y in simplified[1:])
    if closed:
        out.append({"cmd": "Z"})
    return out if len(out) < len(commands) else commands


def _enforce_command_budget(grouped: dict[str, list[_RegionCandidate]], max_commands: int) -> None:
    """Adaptively simplify the highest-command paths until total commands <= ``max_commands``."""
    if max_commands <= 0 or cv2 is None:
        return

    def total_cmds() -> int:
        return sum(len(c.commands) for items in grouped.values() for c in items)

    if total_cmds() <= max_commands:
        return

    # Pass through progressively stronger RDP tolerances targeting only heavy paths first.
    for min_len, epsilon in (
        (60, 1.5),
        (40, 2.2),
        (28, 3.0),
        (18, 4.0),
        (12, 5.5),
        (8, 7.5),
        (6, 10.0),
    ):
        if total_cmds() <= max_commands:
            break
        candidates = [
            cand
            for layer_id in ("fills", "shading", "strokes", "micro-details")
            for cand in grouped[layer_id]
            if len(cand.commands) >= min_len
        ]
        candidates.sort(key=lambda c: len(c.commands), reverse=True)
        for cand in candidates:
            if total_cmds() <= max_commands:
                break
            cand.commands = _simplify_commands_rdp(cand.commands, epsilon=epsilon)

    # Final hard safety trim: drop lowest-salience shading/fills only if still over budget.
    for layer_id in ("shading", "micro-details", "fills", "strokes"):
        while total_cmds() > max_commands and len(grouped[layer_id]) > 4:
            grouped[layer_id].sort(key=lambda c: (c.salience, -len(c.commands)))
            grouped[layer_id].pop(0)


def _enforce_shape_budget(grouped: dict[str, list[_RegionCandidate]], limit: int) -> dict[str, list[_RegionCandidate]]:
    """Allocate capped, proportional layer budgets ranked by visual salience.

    Ensures ``micro-details`` (<= 15% of ``limit``) can never starve ``fills``,
    ``strokes``, or ``shading``, while unused slots from any layer redistribute
    proportionally to layers with remaining demand.
    """
    total = sum(len(items) for items in grouped.values())
    if total <= limit:
        return grouped

    ranked: dict[str, list[_RegionCandidate]] = {
        layer_id: sorted(
            grouped[layer_id],
            key=lambda c: (-c.salience, -c.mask_area, c.bbox[1], c.bbox[0], c.color_hex),
        )
        for layer_id in LAYER_ORDER
    }
    trimmed: dict[str, list[_RegionCandidate]] = {layer_id: [] for layer_id in LAYER_ORDER}
    if limit <= 0:
        return trimmed

    # 1. Allocate background (capped at <= 2% of budget) and micro-details (hard-capped at <= 15%).
    bg_cap = min(len(ranked["background"]), max(1, int(round(limit * 0.02))))
    micro_cap = min(len(ranked["micro-details"]), max(1, int(round(limit * 0.15))))
    if bg_cap + micro_cap > limit:
        bg_cap = min(bg_cap, limit)
        micro_cap = min(micro_cap, max(0, limit - bg_cap))

    trimmed["background"] = ranked["background"][:bg_cap]
    trimmed["micro-details"] = ranked["micro-details"][:micro_cap]

    remaining = limit - len(trimmed["background"]) - len(trimmed["micro-details"])
    if remaining <= 0:
        return trimmed

    # 2. Proportional base allocation for fills, strokes, and shading with water-fill redistribution.
    weights = {"fills": 0.50, "strokes": 0.35, "shading": 0.15}
    counts: dict[str, int] = {"fills": 0, "strokes": 0, "shading": 0}
    avail = {k: len(ranked[k]) for k in weights}

    # Iteratively water-fill proportional shares among layers that still have unmet supply.
    pool = remaining
    while pool > 0:
        needy = [k for k in ("fills", "strokes", "shading") if counts[k] < avail[k]]
        if not needy:
            break
        w_sum = sum(weights[k] for k in needy)
        progressed = 0
        for k in needy:
            want = avail[k] - counts[k]
            share = int((pool * weights[k]) // w_sum)
            give = min(want, share)
            if give > 0:
                counts[k] += give
                progressed += give
        pool -= progressed
        if progressed == 0:
            # Assign remaining 1-2 rounding units cleanly in priority order.
            for k in ("fills", "strokes", "shading"):
                if pool == 0:
                    break
                if counts[k] < avail[k]:
                    counts[k] += 1
                    pool -= 1

    for k in ("fills", "strokes", "shading"):
        trimmed[k] = ranked[k][: counts[k]]

    # 3. If primary layers couldn't absorb remaining capacity, top up background/micro within reason.
    leftover = limit - sum(len(trimmed[lid]) for lid in LAYER_ORDER)
    if leftover > 0 and len(ranked["background"]) > len(trimmed["background"]):
        extra_bg = ranked["background"][len(trimmed["background"]) : len(trimmed["background"]) + leftover]
        trimmed["background"].extend(extra_bg)
    return trimmed


def _submask_ring_contrast(
    sub_mask: np.ndarray,
    lab: np.ndarray,
    active: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[float, float]:
    if cv2 is None:
        return 0.0, 0.0
    x, y, bw, bh = bbox
    pad = 4
    y0, y1 = max(0, y - pad), min(lab.shape[0], y + bh + pad)
    x0, x1 = max(0, x - pad), min(lab.shape[1], x + bw + pad)
    full_sub = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    full_sub[y - y0 : y - y0 + bh, x - x0 : x - x0 + bw] = sub_mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = (cv2.dilate(full_sub.astype(np.uint8), kernel) > 0) & (~full_sub) & active[y0:y1, x0:x1]
    if int(np.count_nonzero(ring)) < 4:
        return 0.0, 0.0
    comp_lab = np.median(lab[y0:y1, x0:x1][full_sub], axis=0)
    ring_lab = np.median(lab[y0:y1, x0:x1][ring], axis=0)
    return delta_e_ciede2000_pair(comp_lab, ring_lab), abs(float(comp_lab[0]) - float(ring_lab[0]))


def _region_ring_contrast(
    comp_mask: np.ndarray,
    lab: np.ndarray,
    active: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[float, float]:
    x, y, bw, bh = bbox
    pad = 4
    y0, y1 = max(0, y - pad), min(lab.shape[0], y + bh + pad)
    x0, x1 = max(0, x - pad), min(lab.shape[1], x + bw + pad)
    sub = comp_mask[y0:y1, x0:x1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = (cv2.dilate(sub.astype(np.uint8), kernel) > 0) & (~sub) & active[y0:y1, x0:x1]
    if int(np.count_nonzero(ring)) < 4:
        return 0.0, 0.0
    comp_lab = np.median(lab[y0:y1, x0:x1][sub], axis=0)
    ring_lab = np.median(lab[y0:y1, x0:x1][ring], axis=0)
    return delta_e_ciede2000_pair(comp_lab, ring_lab), abs(float(comp_lab[0]) - float(ring_lab[0]))


def reconstruct_image(image: Image.Image, strategy: Strategy = "auto", detail: int = 6) -> ReconstructionResult:
    """Reconstruct a raster image into layered, corner-aware editable Vector IR & SVG."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required for image reconstruction. Install requirements.txt.")
    if not 1 <= detail <= 10:
        raise ValueError("Detail must be between 1 and 10.")

    prepared = prepare_image(image, strategy=strategy, max_work_dim=1024)
    transform = prepared.transform
    actual_strategy = _choose_strategy(prepared.rgb, strategy)
    if actual_strategy != strategy and strategy == "auto":
        if actual_strategy == "signature":
            prepared = prepare_image(image, strategy="signature", max_work_dim=1024)
            transform = prepared.transform

    separation = separate_ink_and_fills(prepared, actual_strategy)
    rgb, lab, alpha = prepared.rgb, prepared.lab, prepared.alpha
    active = alpha > 16
    work_area = transform.work_width * transform.work_height

    angle_thresh = {"signature": 50.0, "logo": 44.0, "illustration": 52.0}[actual_strategy]
    min_fill_area = max(
        10,
        work_area // {"signature": 5000, "logo": 3500, "illustration": 4500}[actual_strategy],
    )
    min_stroke_px = max(3, work_area // {"signature": 14000, "logo": 12000, "illustration": 16000}[actual_strategy])
    min_stroke_px = min(min_stroke_px, 10)
    max_detail_area = min(900, max(36, int(work_area * 0.006)))
    min_detail_px = 4 if work_area >= 40_000 else 2

    grouped: dict[str, list[_RegionCandidate]] = {layer_id: [] for layer_id in LAYER_ORDER}
    color_weights: dict[tuple[int, int, int], float] = {}

    # 1. Background layer.  A border-connected backdrop must always establish
    # a full-canvas base before foreground/text masks are painted.  Emitting
    # only its visible border fragments previously exposed the white SVG canvas
    # along top/side edges when a smooth backdrop met a foreground contour.
    if separation.background_color is not None and np.any(separation.background_mask):
        bg_color = separation.background_color
        bg_area = int(np.count_nonzero(separation.background_mask))
        color_weights[bg_color] = color_weights.get(bg_color, 0.0) + float(bg_area)
        # ``detect_background`` has already applied strict perimeter and
        # variance gates.  Use its stable border swatch as a base even when a
        # foreground interrupts the connected component.
        if separation.full_bleed_background:
            bg_bbox = (0, 0, transform.work_width, transform.work_height)
            bg_area_full = transform.work_width * transform.work_height
            grouped["background"].append(
                _RegionCandidate(
                    layer_id="background",
                    mask_area=bg_area_full,
                    bbox=bg_bbox,
                    color_rgb=bg_color,
                    color_hex=rgb_to_hex(bg_color),
                    commands=transform.full_canvas_commands(),
                    corner_count=4,
                    salience=_compute_salience("background", bg_area_full, bg_bbox, 10.0),
                    painted_area=float(bg_area_full),
                    closed=True,
                )
            )

    # 2. Thick neutral black fills (e.g., black hair/coat ink masses) -> fills layer.
    if np.any(separation.dark_fill_mask):
        dark_candidates = _extract_component_candidates(
            separation.dark_fill_mask,
            rgb,
            layer_id="fills",
            transform=transform,
            detail=detail,
            min_pixels=max(6, min_fill_area // 2),
            angle_threshold_deg=angle_thresh,
            lab=lab,
            active=active,
        )
        for cand in dark_candidates:
            color_weights[cand.color_rgb] = color_weights.get(cand.color_rgb, 0.0) + float(cand.mask_area)
            grouped["fills"].append(cand)

    # 3. Color fill clustering (eroded interior CIELAB k-means + pre-vector adjacent region merge).
    if actual_strategy != "signature" and np.any(separation.fill_mask):
        max_colors = {"logo": 10, "illustration": 22}[actual_strategy]
        merge_de = {"logo": 6.0, "illustration": 5.0}[actual_strategy]
        labels, palette = cluster_fill_palette(prepared.cluster_rgb, separation.fill_mask, max_colors=max_colors, merge_de=merge_de)
        # Reserve high-contrast ink/bright islands before region merging.  In
        # particular this keeps outlined typography and its anti-aliased halo
        # from being absorbed by an adjacent backdrop colour.
        merge_protection = separation.protected_dark_mask | separation.protected_bright_mask
        if cv2 is not None:
            # Protect the fill-side halo of every ink boundary too.  This is
            # what keeps large outlined text (which is not necessarily a
            # compact micro-detail) intact before same-colour regions merge.
            ink_halo = cv2.dilate(
                separation.ink_stroke_mask.astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8),
            ) > 0
            merge_protection |= ink_halo & separation.fill_mask
        labels, palette = merge_adjacent_regions(
            labels,
            rgb,
            palette,
            min_region_area=min_fill_area,
            merge_de=merge_de,
            max_hue_diff_deg=28.0,
            protect_mask=merge_protection,
        )
        for label_idx, palette_color in enumerate(palette):
            label_mask = labels == label_idx
            if not np.any(label_mask):
                continue
            num_labels, comp_labels, stats, _ = cv2.connectedComponentsWithStats(label_mask.astype(np.uint8), connectivity=8)
            for comp_id in range(1, num_labels):
                px_area = int(stats[comp_id, cv2.CC_STAT_AREA])
                if px_area < min_detail_px:
                    continue
                x = int(stats[comp_id, cv2.CC_STAT_LEFT])
                y = int(stats[comp_id, cv2.CC_STAT_TOP])
                bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
                comp_bbox = (x, y, bw, bh)
                comp_sub = comp_labels[y : y + bh, x : x + bw] == comp_id

                # Protect only compact, high-contrast color islands (irises, bright accents)
                # that have a real >=3px interior (reject 1-2px anti-aliased edge fringes).
                is_protected = False
                contrast_de = 0.0
                if px_area < min_fill_area:
                    if px_area > max_detail_area or px_area < max(9, min_detail_px):
                        continue
                    aspect = max(bw, bh) / max(1, min(bw, bh))
                    bbox_fill = px_area / max(1, bw * bh)
                    if aspect > 2.4 or bbox_fill < 0.35:
                        continue
                    sub_pad = np.pad(comp_sub.astype(np.uint8), 1, mode="constant", constant_values=0)
                    sub_dt = cv2.distanceTransform(sub_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
                    if float(sub_dt.max()) < 1.4:
                        continue
                    de, lum_diff = _submask_ring_contrast(comp_sub, lab, active, comp_bbox)
                    if de >= 26.0 or lum_diff >= 24.0:
                        is_protected = True
                        contrast_de = de
                    else:
                        continue

                # Sample final swatch from UNFILTERED original RGB eroded interior mask.
                sampled_rgb = sample_interior_color(rgb[y : y + bh, x : x + bw], comp_sub, min_erode_px=1.0, max_erode_px=4.5)
                # Snap only imperceptibly close values (<= 1.8 ΔE) to preserve midtones & warm/cool lighting.
                if delta_e_ciede2000_pair(
                    rgb_array_to_lab(np.array(sampled_rgb, dtype=np.float64)),
                    rgb_array_to_lab(np.array(palette_color, dtype=np.float64)),
                ) <= 1.8:
                    sampled_rgb = palette_color

                if is_protected:
                    target_layer = "micro-details"
                elif actual_strategy == "illustration" and _is_shading_region(comp_sub, sampled_rgb, lab, active, comp_bbox):
                    target_layer = "shading"
                else:
                    target_layer = "fills"

                padded = np.pad(comp_sub.astype(np.uint8) * 255, 1, mode="constant", constant_values=0)
                contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for contour in contours:
                    if len(contour) < 3:
                        continue
                    c_area = float(cv2.contourArea(contour))
                    shifted = contour.reshape(-1, 2).astype(np.float64) - 1.0 + np.array([x, y], dtype=np.float64)
                    if not is_protected and c_area < max(1.0, min_fill_area * 0.35):
                        continue
                    cand = _contour_to_candidate(
                        shifted,
                        layer_id=target_layer,
                        mask_area=px_area,
                        bbox=comp_bbox,
                        color_rgb=sampled_rgb,
                        transform=transform,
                        detail=detail,
                        angle_threshold_deg=angle_thresh,
                        closed=True,
                        protected=is_protected,
                        contrast_de=contrast_de,
                        painted_area=c_area,
                    )
                    if cand is not None:
                        grouped[target_layer].append(cand)
                        color_weights[sampled_rgb] = color_weights.get(sampled_rgb, 0.0) + float(px_area)

    # 4. Separated ink / line-art strokes -> strokes layer.
    if np.any(separation.ink_stroke_mask):
        stroke_cands = _extract_component_candidates(
            separation.ink_stroke_mask,
            rgb,
            layer_id="strokes",
            transform=transform,
            detail=detail,
            min_pixels=min_stroke_px,
            angle_threshold_deg=angle_thresh,
            allow_open_strokes=True,
            lab=lab,
            active=active,
        )
        for cand in stroke_cands:
            color_weights[cand.color_rgb] = color_weights.get(cand.color_rgb, 0.0) + float(cand.mask_area)
            grouped["strokes"].append(cand)

    # 5. Protected high-contrast micro-details (pupils, scar ticks, catchlights) -> topmost layer.
    for mask_part in (separation.protected_dark_mask, separation.protected_bright_mask):
        if np.any(mask_part):
            detail_cands = _extract_component_candidates(
                mask_part,
                rgb,
                layer_id="micro-details",
                transform=transform,
                detail=detail,
                min_pixels=min_detail_px,
                angle_threshold_deg=angle_thresh,
                allow_open_strokes=(mask_part is separation.protected_dark_mask),
                protected=True,
                lab=lab,
                active=active,
            )
            for cand in detail_cands:
                color_weights[cand.color_rgb] = color_weights.get(cand.color_rgb, 0.0) + float(cand.mask_area)
                grouped["micro-details"].append(cand)

    for layer_id in LAYER_ORDER:
        grouped[layer_id].sort(key=lambda c: (-c.painted_area, -c.mask_area, c.bbox[1], c.bbox[0], c.color_hex))
        grouped[layer_id] = _deduplicate_candidates(grouped[layer_id])

    shape_budget = min(MAX_RECONSTRUCTION_SHAPES, STRATEGY_SHAPE_BUDGETS.get(actual_strategy, MAX_RECONSTRUCTION_SHAPES))
    grouped = _enforce_shape_budget(grouped, shape_budget)
    cmd_budget = STRATEGY_COMMAND_BUDGETS.get(actual_strategy, 9500)
    _enforce_command_budget(grouped, cmd_budget)
    # Restore painter's ordering by outer contour area (enclosing rings drawn FIRST,
    # interior fills/details drawn ON TOP so hollow rings never wipe enclosed ovals).
    for layer_id in LAYER_ORDER:
        grouped[layer_id].sort(key=lambda c: (-c.painted_area, -c.mask_area, c.bbox[1], c.bbox[0], c.color_hex))

    # Serialize strict VectorMind IR layers in canonical z-order.
    layers: list[dict] = []
    layer_counts: dict[str, int] = {}
    edge_preview = np.zeros((transform.work_height, transform.work_width), dtype=np.uint8)
    node_count = 0
    curve_segment_count = 0
    corner_count = 0
    total_shapes = 0

    for layer_id in LAYER_ORDER:
        candidates = grouped[layer_id]
        if not candidates:
            continue
        shapes: list[dict] = []
        prefix = _LAYER_PREFIX[layer_id]
        for idx, cand in enumerate(candidates, start=1):
            shape_id = f"{prefix}{idx}"
            if cand.is_stroke_line:
                shape = {
                    "id": shape_id,
                    "type": "path",
                    "fill": "none",
                    "stroke": cand.color_hex,
                    "stroke_width": max(0.5, float(cand.stroke_width)),
                    "commands": cand.commands,
                }
            else:
                shape = {
                    "id": shape_id,
                    "type": "path",
                    "fill": cand.color_hex,
                    "stroke": "none",
                    "stroke_width": 0.0,
                    "commands": cand.commands,
                }
            shapes.append(shape)
            _draw_preview_commands(edge_preview, cand.commands, transform)
            node_count += len(cand.commands)
            curve_segment_count += sum(1 for cmd in cand.commands if cmd["cmd"] in {"Q", "C"})
            corner_count += cand.corner_count
        layers.append({
            "id": layer_id,
            "name": _LAYER_NAMES[layer_id],
            "visible": True,
            "shapes": shapes,
        })
        layer_counts[layer_id] = len(shapes)
        total_shapes += len(shapes)

    if total_shapes == 0:
        raise ValueError("No meaningful regions were detected; try a higher-contrast image.")

    document = {
        "schema_version": "1.0",
        "title": f"VectorMind {actual_strategy} reconstruction",
        "canvas": {
            "width": transform.width,
            "height": transform.height,
            "view_box": transform.view_box,
        },
        "layers": layers,
    }
    svg_metadata = {
        "strategy": actual_strategy,
        "region-count": str(total_shapes),
        "path-count": str(total_shapes),
        "node-count": str(node_count),
    }
    svg = document_to_svg(document, metadata=svg_metadata)
    ordered_colors = tuple(
        rgb_to_hex(color)
        for color, _ in sorted(color_weights.items(), key=lambda item: item[1], reverse=True)
    )[:24]
    preview = Image.fromarray(edge_preview, "L").resize(
        (transform.width, transform.height),
        Image.Resampling.NEAREST,
    )
    return ReconstructionResult(
        svg=svg,
        document=document,
        strategy=actual_strategy,
        dominant_colors=ordered_colors,
        boundary_preview=preview,
        region_count=total_shapes,
        svg_path_count=total_shapes,
        node_count=node_count,
        curve_segment_count=curve_segment_count,
        corner_count=corner_count,
        layer_counts=layer_counts,
        canvas_size=(transform.width, transform.height),
        view_box=tuple(float(v) for v in transform.view_box),
        source_mode="reconstruction",
    )
