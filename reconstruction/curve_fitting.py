"""Corner/cusp detection and corner-aware cubic Bezier contour fitting.

Implements a bounded Schneider-style least-squares cubic Bezier fitter that:
- Detects sharp corners/cusps before fitting so angles stay crisp.
- Keeps straight edges as compact ``L`` commands instead of wobbly curves.
- Fits smooth curved spans as cubic ``C`` splines with pixel-bounded error.
- Prevents control-point overshoot and clamps outputs strictly inside canvas bounds.
- Emits only strict VectorMind IR commands (``M``, ``L``, ``C``, ``Z``).
"""
from __future__ import annotations

from math import acos, degrees
from typing import Any

import numpy as np


def _normalize(vec: np.ndarray) -> np.ndarray:
    length = float(np.hypot(vec[0], vec[1]))
    if length <= 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    return vec / length


def _eval_cubic(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    inv = 1.0 - t
    return (
        (inv**3)[:, None] * p0
        + (3.0 * (inv**2) * t)[:, None] * p1
        + (3.0 * inv * (t**2))[:, None] * p2
        + (t**3)[:, None] * p3
    )


def _chord_length_params(points: np.ndarray) -> np.ndarray:
    if len(points) <= 1:
        return np.array([0.0], dtype=np.float64)
    diffs = np.diff(points, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    total = float(cum[-1])
    if total <= 1e-12:
        return np.linspace(0.0, 1.0, len(points))
    return cum / total


def _max_line_deviation(points: np.ndarray) -> float:
    if len(points) <= 2:
        return 0.0
    start, end = points[0], points[-1]
    line_vec = end - start
    line_len = float(np.hypot(line_vec[0], line_vec[1]))
    if line_len <= 1e-9:
        dists = np.hypot(points[:, 0] - start[0], points[:, 1] - start[1])
        return float(dists.max())
    rel = points[1:-1] - start
    cross = np.abs(rel[:, 0] * line_vec[1] - rel[:, 1] * line_vec[0])
    # Also penalize overshoot beyond segment endpoints.
    proj = (rel[:, 0] * line_vec[0] + rel[:, 1] * line_vec[1]) / (line_len * line_len)
    perp = cross / line_len
    if np.any(proj < 0.0) or np.any(proj > 1.0):
        endpoint_d = np.minimum(
            np.hypot(points[1:-1, 0] - start[0], points[1:-1, 1] - start[1]),
            np.hypot(points[1:-1, 0] - end[0], points[1:-1, 1] - end[1]),
        )
        return float(max(perp.max(), endpoint_d.max()))
    return float(perp.max())


def _estimate_tangent(points: np.ndarray, index: int, direction: int, window: int) -> np.ndarray:
    n = len(points)
    target = index + direction * window
    if target < 0 or target >= n:
        target = 0 if direction < 0 else n - 1
    if target == index:
        return np.array([1.0, 0.0], dtype=np.float64)
    return _normalize(points[target] - points[index])


def _step_vector(points: np.ndarray, index: int, direction: int, window: int, closed: bool, max_edge_jump: float = 8.0) -> np.ndarray:
    """Compute a locally smoothed chord vector from ``index`` without jumping past long straight edges."""
    n = len(points)
    cur = index
    for step in range(window):
        nxt = (cur + direction) % n if closed else cur + direction
        if nxt < 0 or nxt >= n or nxt == index:
            break
        seg_len = float(np.hypot(points[nxt, 0] - points[cur, 0], points[nxt, 1] - points[cur, 1]))
        # Stop before walking past a long straight edge (e.g. a cleaned canvas border)
        # onto the far side of a different corner.
        if step > 0 and seg_len >= max_edge_jump:
            break
        cur = nxt
        if seg_len >= max_edge_jump:
            break
    return (points[cur] - points[index]) * (-1.0 if direction < 0 else 1.0)


def _is_on_bounds(pt: np.ndarray, bounds: tuple[float, float] | None, tol: float = 1e-3) -> bool:
    if bounds is None:
        return False
    w, h = bounds
    return pt[0] <= tol or pt[0] >= w - tol or pt[1] <= tol or pt[1] >= h - tol


def _is_bounds_corner(pt: np.ndarray, bounds: tuple[float, float] | None, tol: float = 1e-3) -> bool:
    if bounds is None:
        return False
    w, h = bounds
    on_x = pt[0] <= tol or pt[0] >= w - tol
    on_y = pt[1] <= tol or pt[1] >= h - tol
    return on_x and on_y


def detect_corners(
    points: np.ndarray,
    *,
    closed: bool = True,
    angle_threshold_deg: float = 52.0,
    window: int = 3,
    clamp_bounds: tuple[float, float] | None = None,
) -> list[int]:
    """Detect corner/cusp vertex indices using immediate and arc-length-bounded tangents."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return [0] if n else []

    eff_window = max(1, min(window, n // 4 if n >= 8 else 1))
    smooth_angles = np.zeros(n, dtype=np.float64)
    immediate_angles = np.zeros(n, dtype=np.float64)
    hard_pinned = np.zeros(n, dtype=bool)

    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            smooth_angles[i] = 180.0
            immediate_angles[i] = 180.0
            hard_pinned[i] = True
            continue

        prev_1 = (i - 1) % n
        next_1 = (i + 1) % n
        d1_in = pts[i] - pts[prev_1]
        d1_out = pts[next_1] - pts[i]
        l1_in = float(np.hypot(d1_in[0], d1_in[1]))
        l1_out = float(np.hypot(d1_out[0], d1_out[1]))
        if l1_in > 1e-9 and l1_out > 1e-9:
            cos_imm = float(np.clip(np.dot(d1_in, d1_out) / (l1_in * l1_out), -1.0, 1.0))
            immediate_angles[i] = degrees(acos(cos_imm))

        # Pin exact canvas corners, border transitions, and corners touching long straight edges.
        if _is_bounds_corner(pts[i], clamp_bounds):
            hard_pinned[i] = True
        elif _is_on_bounds(pts[i], clamp_bounds) and immediate_angles[i] >= angle_threshold_deg * 0.72:
            hard_pinned[i] = True
        elif max(l1_in, l1_out) >= 6.0 and immediate_angles[i] >= angle_threshold_deg * 0.78:
            hard_pinned[i] = True
        elif immediate_angles[i] >= 68.0:
            hard_pinned[i] = True

        v_in = _step_vector(pts, i, -1, eff_window, closed)
        v_out = _step_vector(pts, i, +1, eff_window, closed)
        l_in = float(np.hypot(v_in[0], v_in[1]))
        l_out = float(np.hypot(v_out[0], v_out[1]))
        if l_in <= 1e-9 or l_out <= 1e-9:
            continue
        cos_theta = float(np.clip(np.dot(v_in, v_out) / (l_in * l_out), -1.0, 1.0))
        smooth_angles[i] = degrees(acos(cos_theta))

    if n < 10:
        return [
            i for i in range(n)
            if hard_pinned[i] or max(smooth_angles[i], immediate_angles[i]) >= angle_threshold_deg
        ]

    corners: list[int] = []
    nms_radius = max(1, eff_window)
    for i in range(n):
        if hard_pinned[i]:
            corners.append(i)
            continue
        if smooth_angles[i] < angle_threshold_deg:
            continue
        is_peak = True
        for offset in range(-nms_radius, nms_radius + 1):
            if offset == 0:
                continue
            j = (i + offset) % n if closed else i + offset
            if 0 <= j < n:
                if hard_pinned[j] and offset != 0:
                    # Only suppress if adjacent to a hard corner within short pixel distance.
                    if float(np.hypot(pts[j, 0] - pts[i, 0], pts[j, 1] - pts[i, 1])) < 8.0:
                        is_peak = False
                        break
                if smooth_angles[j] > smooth_angles[i] or (smooth_angles[j] == smooth_angles[i] and j < i):
                    is_peak = False
                    break
        if is_peak:
            corners.append(i)
    return corners


def smooth_contour(
    points: np.ndarray,
    *,
    closed: bool = True,
    iterations: int = 1,
    corner_indices: set[int] | None = None,
    strength: float = 0.35,
    clamp_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Apply corner- and boundary-pinned smoothing to suppress 1-px stair-stepping."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    n = len(pts)
    if n < 4 or iterations <= 0:
        return pts
    pinned = set(corner_indices or ())
    if not closed:
        pinned.add(0)
        pinned.add(n - 1)
    for i in range(n):
        if i in pinned:
            continue
        if _is_on_bounds(pts[i], clamp_bounds):
            pinned.add(i)
            continue
        prev_pt = pts[(i - 1) % n] if closed else pts[i - 1]
        next_pt = pts[(i + 1) % n] if closed else pts[i + 1]
        if (
            float(np.hypot(pts[i, 0] - prev_pt[0], pts[i, 1] - prev_pt[1])) >= 8.0
            or float(np.hypot(next_pt[0] - pts[i, 0], next_pt[1] - pts[i, 1])) >= 8.0
        ):
            pinned.add(i)
    for _ in range(iterations):
        # Forward + backward Taubin pair preserves enclosed area/volume.
        for weight in (strength, -strength * 0.92):
            updated = pts.copy()
            for i in range(n):
                if i in pinned:
                    continue
                prev_pt = pts[(i - 1) % n] if closed else pts[i - 1]
                next_pt = pts[(i + 1) % n] if closed else pts[i + 1]
                midpoint = 0.5 * (prev_pt + next_pt)
                updated[i] = pts[i] + weight * (midpoint - pts[i])
            pts = updated
    return pts


def _fit_single_cubic(
    points: np.ndarray,
    t: np.ndarray,
    left_tan: np.ndarray,
    right_tan: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p0, p3 = points[0], points[-1]
    chord = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
    inv = 1.0 - t
    b0 = inv**3
    b1 = 3.0 * (inv**2) * t
    b2 = 3.0 * inv * (t**2)
    b3 = t**3

    a1 = left_tan[None, :] * b1[:, None]
    a2 = right_tan[None, :] * b2[:, None]

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    rhs = points - (b0[:, None] * p0 + b3[:, None] * p3)
    x0 = float(np.sum(a1 * rhs))
    x1 = float(np.sum(a2 * rhs))

    det = c00 * c11 - c01 * c01
    default_alpha = max(0.0, chord / 3.0)
    if abs(det) > 1e-12:
        alpha_l = (x0 * c11 - c01 * x1) / det
        alpha_r = (c00 * x1 - x0 * c01) / det
    else:
        alpha_l = default_alpha
        alpha_r = default_alpha

    # Guard against negative, degenerate, or wild overshooting handles.
    max_alpha = max(chord * 1.6, 1.0)
    min_alpha = chord * 1e-4
    if not np.isfinite(alpha_l) or not np.isfinite(alpha_r) or alpha_l < min_alpha or alpha_r < min_alpha or alpha_l > max_alpha or alpha_r > max_alpha:
        alpha_l = default_alpha
        alpha_r = default_alpha

    return p0 + left_tan * alpha_l, p3 + right_tan * alpha_r


def _fit_cubic_recursive(
    points: np.ndarray,
    left_tan: np.ndarray,
    right_tan: np.ndarray,
    max_error: float,
    depth: int = 0,
    max_depth: int = 5,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    p0, p3 = points[0], points[-1]
    if len(points) <= 2:
        chord = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
        d = chord / 3.0
        return [(p0, p0 + left_tan * d, p3 + right_tan * d, p3)]

    t = _chord_length_params(points)
    c1, c2 = _fit_single_cubic(points, t, left_tan, right_tan)
    fitted = _eval_cubic(p0, c1, c2, p3, t)
    errors = np.hypot(fitted[:, 0] - points[:, 0], fitted[:, 1] - points[:, 1])
    max_idx = int(np.argmax(errors))
    err = float(errors[max_idx])

    if err <= max_error or depth >= max_depth:
        # Ensure control handles do not blow wildly outside the segment's padded bbox.
        pad = max(2.0, max_error * 2.0)
        lo = points.min(axis=0) - pad
        hi = points.max(axis=0) + pad
        if np.any(c1 < lo) or np.any(c1 > hi) or np.any(c2 < lo) or np.any(c2 > hi):
            if depth < max_depth and 0 < max_idx < len(points) - 1:
                pass
            else:
                chord = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
                d = chord / 3.0
                return [(p0, p0 + left_tan * d, p3 + right_tan * d, p3)]
        else:
            return [(p0, c1, c2, p3)]

    split_idx = max(1, min(len(points) - 2, max_idx))
    center_tan = _normalize(points[split_idx + 1] - points[split_idx - 1])
    left_segs = _fit_cubic_recursive(points[: split_idx + 1], left_tan, -center_tan, max_error, depth + 1, max_depth)
    right_segs = _fit_cubic_recursive(points[split_idx:], center_tan, right_tan, max_error, depth + 1, max_depth)
    return left_segs + right_segs


def _clamp_point(pt: np.ndarray, bounds: tuple[float, float] | None) -> tuple[float, float]:
    x, y = float(pt[0]), float(pt[1])
    if bounds is not None:
        w, h = bounds
        x = max(0.0, min(float(w), x))
        y = max(0.0, min(float(h), y))
    return x, y


def _subchain_to_commands(
    chain: np.ndarray,
    *,
    max_error: float,
    straight_tol: float,
    clamp_bounds: tuple[float, float] | None,
) -> list[dict[str, float | str]]:
    if len(chain) <= 1:
        return []
    if len(chain) == 2 or _max_line_deviation(chain) <= straight_tol:
        x, y = _clamp_point(chain[-1], clamp_bounds)
        return [{"cmd": "L", "x": x, "y": y}]

    tan_window = min(3, max(1, len(chain) // 4))
    left_tan = _estimate_tangent(chain, 0, +1, tan_window)
    right_tan = _estimate_tangent(chain, len(chain) - 1, -1, tan_window)
    beziers = _fit_cubic_recursive(chain, left_tan, right_tan, max_error=max_error, max_depth=4)
    commands: list[dict[str, float | str]] = []
    for _, c1, c2, end in beziers:
        x1, y1 = _clamp_point(c1, clamp_bounds)
        x2, y2 = _clamp_point(c2, clamp_bounds)
        x, y = _clamp_point(end, clamp_bounds)
        commands.append({"cmd": "C", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x": x, "y": y})
    return commands


def fit_contour_to_commands(
    points: np.ndarray,
    *,
    detail: int = 6,
    closed: bool = True,
    angle_threshold_deg: float = 52.0,
    clamp_bounds: tuple[float, float] | None = None,
    max_commands: int = 400,
    pixel_scale: float = 1.0,
) -> tuple[list[dict[str, float | str]], int]:
    """Fit a contour (already in canvas coordinates) to strict ``M/L/C/Z`` commands.

    Returns ``(commands, corner_count)``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError("A contour requires at least two points.")

    # Pixel-capped tolerances prevent chord-cutting on long hand/hair silhouettes.
    base_err = max(0.45, (11 - detail) * 0.28) * max(1.0, pixel_scale)
    max_error = min(base_err, 3.2 * max(1.0, pixel_scale))
    straight_tol = max(0.25, min(1.0, base_err * 0.48))

    # Scale-adaptive corner smoothing window.
    window = 3 if len(pts) >= 24 else 2 if len(pts) >= 10 else 1
    corners = detect_corners(
        pts,
        closed=closed,
        angle_threshold_deg=angle_threshold_deg,
        window=window,
        clamp_bounds=clamp_bounds,
    )
    if closed and not corners:
        corners = [0]

    # Gentle corner-pinned smoothing removes pixel stair-stepping on curves only.
    if len(pts) >= 12:
        pts = smooth_contour(
            pts,
            closed=closed,
            iterations=1,
            corner_indices=set(corners),
            strength=0.32,
            clamp_bounds=clamp_bounds,
        )

    # Rotate closed contour so index 0 is a sharp corner (avoids curve seam distortion).
    if closed:
        start_idx = corners[0]
        pts = np.roll(pts, -start_idx, axis=0)
        shifted_corners = sorted((c - start_idx) % len(pts) for c in corners)
        corner_count = len(shifted_corners)
        split_indices = shifted_corners + [len(pts)]
    else:
        shifted_corners = sorted(set(corners) | {0, len(pts) - 1})
        corner_count = max(0, len(shifted_corners) - 2)
        split_indices = shifted_corners

    for attempt in range(4):
        err = max_error * (1.8**attempt)
        s_tol = straight_tol * (1.6**attempt)
        sx, sy = _clamp_point(pts[0], clamp_bounds)
        commands: list[dict[str, float | str]] = [{"cmd": "M", "x": sx, "y": sy}]
        for idx in range(len(split_indices) - 1):
            a = split_indices[idx]
            b = split_indices[idx + 1]
            if closed and b == len(pts):
                chain = np.vstack((pts[a:], pts[0:1]))
            else:
                chain = pts[a : b + 1]
            commands.extend(
                _subchain_to_commands(chain, max_error=err, straight_tol=s_tol, clamp_bounds=clamp_bounds)
            )
        if closed:
            # Drop a redundant closing line right back to M before Z.
            if len(commands) >= 3 and commands[-1]["cmd"] == "L":
                if abs(float(commands[-1]["x"]) - sx) < 1e-4 and abs(float(commands[-1]["y"]) - sy) < 1e-4:
                    commands.pop()
            commands.append({"cmd": "Z"})
        if len(commands) <= max_commands:
            return commands, corner_count

    # Hard safety fallback: evenly stride vertices so IR command budget is respected.
    stride = max(1, (len(pts) + max_commands - 3) // max(1, max_commands - 2))
    sampled = pts[::stride]
    sx, sy = _clamp_point(sampled[0], clamp_bounds)
    fallback: list[dict[str, float | str]] = [{"cmd": "M", "x": sx, "y": sy}]
    for pt in sampled[1:]:
        px, py = _clamp_point(pt, clamp_bounds)
        fallback.append({"cmd": "L", "x": px, "y": py})
    if closed:
        fallback.append({"cmd": "Z"})
    return fallback, corner_count
