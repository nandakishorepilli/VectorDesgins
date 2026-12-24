"""Typed intermediate representation between generation and SVG rendering."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Polygon:
    points: tuple[tuple[float, float], ...]
    fill: str = "#111111"
    stroke: str = "none"
    stroke_width: float = 0.0
    name: str = "shape"


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float
    fill: str = "#111111"
    name: str = "circle"


Primitive = Polygon | Circle


@dataclass(frozen=True)
class VectorDocument:
    """Editable mathematical geometry, independent of SVG serialization."""

    width: int = 512
    height: int = 512
    primitives: tuple[Primitive, ...] = field(default_factory=tuple)
    title: str = "VectorMind draft"
    source: Literal["rule-based-baseline", "trained-model"] = "rule-based-baseline"
