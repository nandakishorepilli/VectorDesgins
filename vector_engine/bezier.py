"""Quadratic and cubic Bezier mathematics."""
from __future__ import annotations

from math import isfinite

from vector_engine.geometry import Point, is_between_collinear


def _validate_t(t: float) -> float:
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t) or not 0 <= t <= 1:
        raise ValueError("Bezier parameter t must be within [0, 1].")
    return float(t)


def _require_point(value: object, name: str) -> Point:
    if not isinstance(value, Point):
        raise ValueError(f"{name} must be a Point.")
    return value


def _lerp(first: Point, second: Point, t: float) -> Point:
    return Point(first.x + (second.x - first.x) * t, first.y + (second.y - first.y) * t)


def quadratic_point(start: Point, control: Point, end: Point, t: float) -> Point:
    start = _require_point(start, "start")
    control = _require_point(control, "control")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    inverse = 1 - t_val
    return Point(
        inverse * inverse * start.x + 2 * inverse * t_val * control.x + t_val * t_val * end.x,
        inverse * inverse * start.y + 2 * inverse * t_val * control.y + t_val * t_val * end.y,
    )


def cubic_point(start: Point, control1: Point, control2: Point, end: Point, t: float) -> Point:
    start = _require_point(start, "start")
    control1 = _require_point(control1, "control1")
    control2 = _require_point(control2, "control2")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    inverse = 1 - t_val
    return Point(
        inverse**3 * start.x + 3 * inverse**2 * t_val * control1.x + 3 * inverse * t_val**2 * control2.x + t_val**3 * end.x,
        inverse**3 * start.y + 3 * inverse**2 * t_val * control1.y + 3 * inverse * t_val**2 * control2.y + t_val**3 * end.y,
    )


def quadratic_control_from_midpoint(start: Point, midpoint: Point, end: Point, t: float = 0.5) -> Point:
    """Calculate the control point that makes a quadratic pass through midpoint at t."""
    start = _require_point(start, "start")
    midpoint = _require_point(midpoint, "midpoint")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    denominator = 2 * (1 - t_val) * t_val
    if denominator == 0:
        raise ValueError("Control point cannot be inferred at a curve endpoint.")
    return Point(
        (midpoint.x - (1 - t_val) ** 2 * start.x - t_val**2 * end.x) / denominator,
        (midpoint.y - (1 - t_val) ** 2 * start.y - t_val**2 * end.y) / denominator,
    )


def cubic_controls_from_quadratic(start: Point, control: Point, end: Point) -> tuple[Point, Point]:
    """Elevate a quadratic Bezier to its mathematically identical cubic control points."""
    start = _require_point(start, "start")
    control = _require_point(control, "control")
    end = _require_point(end, "end")
    factor = 2.0 / 3.0
    control1 = Point(start.x + factor * (control.x - start.x), start.y + factor * (control.y - start.y))
    control2 = Point(end.x + factor * (control.x - end.x), end.y + factor * (control.y - end.y))
    return control1, control2


def split_quadratic(start: Point, control: Point, end: Point, t: float = 0.5) -> tuple[tuple[Point, Point, Point], tuple[Point, Point, Point]]:
    """Split a quadratic Bezier at parameter t using De Casteljau's algorithm."""
    start = _require_point(start, "start")
    control = _require_point(control, "control")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    p01 = _lerp(start, control, t_val)
    p12 = _lerp(control, end, t_val)
    mid = _lerp(p01, p12, t_val)
    return (start, p01, mid), (mid, p12, end)


def split_cubic(
    start: Point,
    control1: Point,
    control2: Point,
    end: Point,
    t: float = 0.5,
) -> tuple[tuple[Point, Point, Point, Point], tuple[Point, Point, Point, Point]]:
    """Split a cubic Bezier at parameter t using De Casteljau's algorithm."""
    start = _require_point(start, "start")
    control1 = _require_point(control1, "control1")
    control2 = _require_point(control2, "control2")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    p01 = _lerp(start, control1, t_val)
    p12 = _lerp(control1, control2, t_val)
    p23 = _lerp(control2, end, t_val)
    p012 = _lerp(p01, p12, t_val)
    p123 = _lerp(p12, p23, t_val)
    mid = _lerp(p012, p123, t_val)
    return (start, p01, p012, mid), (mid, p123, p23, end)


def quadratic_derivative(start: Point, control: Point, end: Point, t: float) -> Point:
    """Return the first derivative (tangent vector) of a quadratic Bezier at t."""
    start = _require_point(start, "start")
    control = _require_point(control, "control")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    inverse = 1 - t_val
    return Point(
        2 * inverse * (control.x - start.x) + 2 * t_val * (end.x - control.x),
        2 * inverse * (control.y - start.y) + 2 * t_val * (end.y - control.y),
    )


def cubic_derivative(start: Point, control1: Point, control2: Point, end: Point, t: float) -> Point:
    """Return the first derivative (tangent vector) of a cubic Bezier at t."""
    start = _require_point(start, "start")
    control1 = _require_point(control1, "control1")
    control2 = _require_point(control2, "control2")
    end = _require_point(end, "end")
    t_val = _validate_t(t)
    inverse = 1 - t_val
    return Point(
        3 * inverse**2 * (control1.x - start.x) + 6 * inverse * t_val * (control2.x - control1.x) + 3 * t_val**2 * (end.x - control2.x),
        3 * inverse**2 * (control1.y - start.y) + 6 * inverse * t_val * (control2.y - control1.y) + 3 * t_val**2 * (end.y - control2.y),
    )


def is_quadratic_flat_line(start: Point, control: Point, end: Point, tolerance: float = 1e-9) -> bool:
    """Return True when the quadratic control point lies directly on segment [start, end]."""
    return is_between_collinear(start, control, end, tolerance=tolerance)


def validate_quadratic(start: Point, control: Point, end: Point) -> None:
    start = _require_point(start, "start")
    control = _require_point(control, "control")
    end = _require_point(end, "end")
    if start == control == end:
        raise ValueError("A quadratic Bezier cannot collapse to one point.")


def validate_cubic(start: Point, control1: Point, control2: Point, end: Point) -> None:
    start = _require_point(start, "start")
    control1 = _require_point(control1, "control1")
    control2 = _require_point(control2, "control2")
    end = _require_point(end, "end")
    if start == control1 == control2 == end:
        raise ValueError("A cubic Bezier cannot collapse to one point.")
