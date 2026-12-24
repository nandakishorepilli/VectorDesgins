"""Dependency-free mathematical primitives used by the vector engine."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, pi


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _require_point(value: object, name: str) -> "Point":
    if not isinstance(value, Point):
        raise ValueError(f"{name} must be a Point.")
    return value


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _finite_number(self.x, "Point.x"))
        object.__setattr__(self, "y", _finite_number(self.y, "Point.y"))

    def distance_to(self, other: "Point") -> float:
        other = _require_point(other, "other")
        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Line:
    start: Point
    end: Point

    def __post_init__(self) -> None:
        _require_point(self.start, "Line.start")
        _require_point(self.end, "Line.end")

    @property
    def length(self) -> float:
        return self.start.distance_to(self.end)

    @property
    def midpoint(self) -> Point:
        return self.point_at(0.5)

    def point_at(self, t: float) -> Point:
        t_val = _finite_number(t, "Line parameter t")
        if not 0.0 <= t_val <= 1.0:
            raise ValueError("Line parameter t must be within [0, 1].")
        return Point(
            self.start.x + (self.end.x - self.start.x) * t_val,
            self.start.y + (self.end.y - self.start.y) * t_val,
        )


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float

    def __post_init__(self) -> None:
        _require_point(self.center, "Circle.center")
        radius = _finite_number(self.radius, "Circle radius")
        if radius <= 0:
            raise ValueError("Circle radius must be positive and finite.")
        object.__setattr__(self, "radius", radius)

    @property
    def area(self) -> float:
        return pi * self.radius * self.radius

    @property
    def circumference(self) -> float:
        return 2 * pi * self.radius


@dataclass(frozen=True)
class Ellipse:
    center: Point
    rx: float
    ry: float

    def __post_init__(self) -> None:
        _require_point(self.center, "Ellipse.center")
        rx = _finite_number(self.rx, "Ellipse.rx")
        ry = _finite_number(self.ry, "Ellipse.ry")
        if rx <= 0 or ry <= 0:
            raise ValueError("Ellipse radii must be positive and finite.")
        object.__setattr__(self, "rx", rx)
        object.__setattr__(self, "ry", ry)

    @property
    def area(self) -> float:
        return pi * self.rx * self.ry


@dataclass(frozen=True)
class Rectangle:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        x = _finite_number(self.x, "Rectangle.x")
        y = _finite_number(self.y, "Rectangle.y")
        width = _finite_number(self.width, "Rectangle.width")
        height = _finite_number(self.height, "Rectangle.height")
        if width <= 0 or height <= 0:
            raise ValueError("Rectangle dimensions must be positive and finite.")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def perimeter(self) -> float:
        return 2 * (self.width + self.height)

    @property
    def corners(self) -> tuple[Point, Point, Point, Point]:
        return (
            Point(self.x, self.y),
            Point(self.x + self.width, self.y),
            Point(self.x + self.width, self.y + self.height),
            Point(self.x, self.y + self.height),
        )


@dataclass(frozen=True)
class Polygon:
    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.points, (list, tuple)) or len(self.points) < 3:
            raise ValueError("A polygon requires at least three points.")
        validated = tuple(_require_point(point, f"Polygon.points[{index}]") for index, point in enumerate(self.points))
        object.__setattr__(self, "points", validated)

    @property
    def signed_area(self) -> float:
        return polygon_area(self.points)

    @property
    def area(self) -> float:
        return abs(self.signed_area)

    @property
    def perimeter(self) -> float:
        return sum(
            self.points[index].distance_to(self.points[(index + 1) % len(self.points)])
            for index in range(len(self.points))
        )


def polygon_area(points: list[Point] | tuple[Point, ...]) -> float:
    """Return signed polygon area using the shoelace formula."""
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("A polygon requires at least three points.")
    validated = tuple(_require_point(point, f"points[{index}]") for index, point in enumerate(points))
    return sum(
        point.x * validated[(index + 1) % len(validated)].y
        - validated[(index + 1) % len(validated)].x * point.y
        for index, point in enumerate(validated)
    ) / 2


def are_collinear(first: Point, second: Point, third: Point, tolerance: float = 1e-9) -> bool:
    """Return True when three points are collinear within perpendicular tolerance."""
    first = _require_point(first, "first")
    second = _require_point(second, "second")
    third = _require_point(third, "third")
    tol = _finite_number(tolerance, "tolerance")
    if tol < 0:
        raise ValueError("tolerance must be non-negative.")
    cross = abs((second.x - first.x) * (third.y - first.y) - (second.y - first.y) * (third.x - first.x))
    max_edge = max(first.distance_to(second), second.distance_to(third), first.distance_to(third))
    if max_edge == 0.0:
        return True
    return cross <= tol * max_edge


def is_between_collinear(first: Point, second: Point, third: Point, tolerance: float = 1e-9) -> bool:
    """Return True when second lies collinearly on the segment from first to third."""
    if not are_collinear(first, second, third, tolerance=tolerance):
        return False
    dot = (second.x - first.x) * (third.x - second.x) + (second.y - first.y) * (third.y - second.y)
    return dot >= -tolerance
