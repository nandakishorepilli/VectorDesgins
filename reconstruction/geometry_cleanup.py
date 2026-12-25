"""Contour cleanup, self-intersection resolution, and overlap deduplication."""
from __future__ import annotations

import numpy as np


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _boxes_overlap(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    if max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]):
        return False
    if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
        return False
    return True


def segments_properly_intersect(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    """Return True if open segments (a, b) and (c, d) cross strictly in their interiors."""
    if not _boxes_overlap(a, b, c, d):
        return False
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def has_self_intersection(points: np.ndarray) -> bool:
    """Return True if any two non-adjacent edges of a closed polygon ring cross."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c = pts[j]
            d = pts[(j + 1) % n]
            if segments_properly_intersect(a, b, c, d):
                return True
    return False


def untangle_polygon(points: np.ndarray, max_passes: int = 8) -> np.ndarray:
    """Remove proper edge crossings via bounded 2-opt sub-chain reversals."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    n = len(pts)
    if n < 4:
        return pts
    for _ in range(max_passes):
        changed = False
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = pts[j]
                d = pts[(j + 1) % n]
                if segments_properly_intersect(a, b, c, d):
                    pts[i + 1 : j + 1] = pts[i + 1 : j + 1][::-1]
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return pts


def dedupe_polygon_points(
    points: np.ndarray,
    *,
    closed: bool = True,
    min_dist: float = 0.25,
    collinear_tol: float = 1e-3,
) -> np.ndarray:
    """Remove duplicate, micro-spike, and redundant collinear vertices."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts

    # 1. Remove consecutive near-identical points.
    filtered: list[np.ndarray] = [pts[0]]
    for pt in pts[1:]:
        if float(np.hypot(pt[0] - filtered[-1][0], pt[1] - filtered[-1][1])) >= min_dist:
            filtered.append(pt)
    if closed and len(filtered) > 1:
        if float(np.hypot(filtered[-1][0] - filtered[0][0], filtered[-1][1] - filtered[0][1])) < min_dist:
            filtered.pop()
    if len(filtered) < (3 if closed else 2):
        return pts

    # 2. Remove strictly redundant monotonic collinear middle points.
    out: list[np.ndarray] = []
    m = len(filtered)
    for idx in range(m):
        if not closed and (idx == 0 or idx == m - 1):
            out.append(filtered[idx])
            continue
        prev_pt = out[-1] if out else filtered[(idx - 1) % m]
        curr_pt = filtered[idx]
        next_pt = filtered[(idx + 1) % m]
        v1 = curr_pt - prev_pt
        v2 = next_pt - curr_pt
        len1 = float(np.hypot(v1[0], v1[1]))
        len2 = float(np.hypot(v2[0], v2[1]))
        if len1 < min_dist or len2 < min_dist:
            continue
        cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        dot = float(v1[0] * v2[0] + v1[1] * v2[1])
        base = max(len1, len2)
        if dot >= 0.0 and cross <= collinear_tol * base:
            continue
        out.append(curr_pt)

    min_req = 3 if closed else 2
    if len(out) < min_req:
        return np.asarray(filtered, dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def clean_contour(points: np.ndarray, *, closed: bool = True, min_dist: float = 0.25) -> np.ndarray:
    """Deduplicate vertices and untangle any proper self-intersections on closed rings."""
    cleaned = dedupe_polygon_points(points, closed=closed, min_dist=min_dist)
    if closed and len(cleaned) >= 4 and len(cleaned) <= 220 and has_self_intersection(cleaned):
        cleaned = untangle_polygon(cleaned)
    return cleaned
