"""Generate standards-compliant SVG path data from validated command objects."""
from __future__ import annotations

from math import isfinite
from typing import Any

from vector_engine.geometry import Line, Point, Rectangle
from vector_engine.validator import VectorValidationError, validate_document, validate_path_commands


def _validate_precision(precision: int) -> None:
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 10:
        raise ValueError("precision must be an integer between 0 and 10.")


def format_number(value: float, precision: int = 4) -> str:
    _validate_precision(precision)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise VectorValidationError("Path coordinate must be a finite number.")
    rounded = round(float(value), precision)
    text = f"{rounded:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def line_commands(line: Line) -> list[dict[str, Any]]:
    """Build validated M/L path commands from a Line primitive."""
    if not isinstance(line, Line):
        raise ValueError("line must be a Line.")
    return [
        {"cmd": "M", "x": line.start.x, "y": line.start.y},
        {"cmd": "L", "x": line.end.x, "y": line.end.y},
    ]


def rect_commands(rect: Rectangle) -> list[dict[str, Any]]:
    """Build validated M/L/Z path commands from a Rectangle primitive."""
    if not isinstance(rect, Rectangle):
        raise ValueError("rect must be a Rectangle.")
    return polygon_commands(rect.corners, closed=True)


def polygon_commands(points: list[Point] | tuple[Point, ...], closed: bool = True) -> list[dict[str, Any]]:
    """Build validated M/L(/Z) path commands from polygon vertices."""
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("A polygon requires at least three points.")
    if any(not isinstance(point, Point) for point in points):
        raise ValueError("Polygon vertices must be Point instances.")
    commands: list[dict[str, Any]] = [{"cmd": "M", "x": points[0].x, "y": points[0].y}]
    for point in points[1:]:
        commands.append({"cmd": "L", "x": point.x, "y": point.y})
    if closed:
        commands.append({"cmd": "Z"})
    return commands


def quadratic_commands(start: Point, control: Point, end: Point) -> list[dict[str, Any]]:
    """Build validated M/Q path commands for a quadratic Bezier curve."""
    if not all(isinstance(point, Point) for point in (start, control, end)):
        raise ValueError("Quadratic Bezier inputs must be Point instances.")
    return [
        {"cmd": "M", "x": start.x, "y": start.y},
        {"cmd": "Q", "x1": control.x, "y1": control.y, "x": end.x, "y": end.y},
    ]


def cubic_commands(start: Point, control1: Point, control2: Point, end: Point) -> list[dict[str, Any]]:
    """Build validated M/C path commands for a cubic Bezier curve."""
    if not all(isinstance(point, Point) for point in (start, control1, control2, end)):
        raise ValueError("Cubic Bezier inputs must be Point instances.")
    return [
        {"cmd": "M", "x": start.x, "y": start.y},
        {"cmd": "C", "x1": control1.x, "y1": control1.y, "x2": control2.x, "y2": control2.y, "x": end.x, "y": end.y},
    ]


def path_data(commands: list[dict[str, Any]], precision: int = 4) -> str:
    """Create compact SVG d data after validating the command sequence."""
    _validate_precision(precision)
    validate_path_commands(commands)
    parts: list[str] = []
    for command in commands:
        cmd = command["cmd"]
        if cmd in {"M", "L"}:
            parts.append(f"{cmd} {format_number(command['x'], precision)} {format_number(command['y'], precision)}")
        elif cmd == "Q":
            parts.append(f"Q {format_number(command['x1'], precision)} {format_number(command['y1'], precision)} {format_number(command['x'], precision)} {format_number(command['y'], precision)}")
        elif cmd == "C":
            parts.append(f"C {format_number(command['x1'], precision)} {format_number(command['y1'], precision)} {format_number(command['x2'], precision)} {format_number(command['y2'], precision)} {format_number(command['x'], precision)} {format_number(command['y'], precision)}")
        elif cmd == "Z":
            parts.append("Z")
        else:
            raise VectorValidationError(f"Unsupported path command {cmd!r}.")
    return " ".join(parts)


def path_from_document(document: dict[str, Any], shape_id: str, precision: int = 4) -> str:
    _validate_precision(precision)
    if not isinstance(shape_id, str) or not shape_id:
        raise VectorValidationError("shape_id must be a non-empty string.")
    validated = validate_document(document)
    for layer in validated["layers"]:
        for shape in layer["shapes"]:
            if shape["id"] == shape_id:
                if shape["type"] != "path":
                    raise VectorValidationError("Requested shape is not a path.")
                return path_data(shape["commands"], precision)
    raise VectorValidationError("Path shape was not found.")
