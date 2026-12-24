"""Lossless-by-default JSON vector optimizations."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from vector_engine.geometry import Point, is_between_collinear
from vector_engine.validator import validate_document


def _round_value(value: Any, precision: int, *, must_be_positive: bool = False) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        rounded = round(value, precision)
        if rounded == 0:
            rounded = 0
        if must_be_positive and rounded <= 0:
            return value
        return rounded
    return value


def _round_document(document: dict[str, Any], precision: int) -> dict[str, Any]:
    canvas = document["canvas"]
    canvas["width"] = _round_value(canvas["width"], precision, must_be_positive=True)
    canvas["height"] = _round_value(canvas["height"], precision, must_be_positive=True)
    if "view_box" in canvas:
        vb = canvas["view_box"]
        canvas["view_box"] = [
            _round_value(vb[0], precision),
            _round_value(vb[1], precision),
            _round_value(vb[2], precision, must_be_positive=True),
            _round_value(vb[3], precision, must_be_positive=True),
        ]
    for layer in document["layers"]:
        for shape in layer["shapes"]:
            shape["stroke_width"] = _round_value(shape["stroke_width"], precision)
            shape_type = shape["type"]
            if shape_type == "circle":
                shape["cx"] = _round_value(shape["cx"], precision)
                shape["cy"] = _round_value(shape["cy"], precision)
                shape["r"] = _round_value(shape["r"], precision, must_be_positive=True)
            elif shape_type == "ellipse":
                shape["cx"] = _round_value(shape["cx"], precision)
                shape["cy"] = _round_value(shape["cy"], precision)
                shape["rx"] = _round_value(shape["rx"], precision, must_be_positive=True)
                shape["ry"] = _round_value(shape["ry"], precision, must_be_positive=True)
            elif shape_type == "rect":
                shape["x"] = _round_value(shape["x"], precision)
                shape["y"] = _round_value(shape["y"], precision)
                shape["width"] = _round_value(shape["width"], precision, must_be_positive=True)
                shape["height"] = _round_value(shape["height"], precision, must_be_positive=True)
                for key in ("rx", "ry"):
                    if key in shape:
                        shape[key] = _round_value(shape[key], precision)
            elif shape_type == "polygon":
                shape["points"] = [
                    {"x": _round_value(point["x"], precision), "y": _round_value(point["y"], precision)}
                    for point in shape["points"]
                ]
            elif shape_type == "path":
                shape["commands"] = [
                    {key: _round_value(val, precision) for key, val in command.items()}
                    for command in shape["commands"]
                ]
    return document


def _simplify_polygon_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove strictly consecutive duplicate vertices while preserving at least 3 points."""
    deduped: list[dict[str, Any]] = []
    for point in points:
        if deduped and deduped[-1]["x"] == point["x"] and deduped[-1]["y"] == point["y"]:
            continue
        deduped.append(point)
    while len(deduped) > 3 and deduped[-1]["x"] == deduped[0]["x"] and deduped[-1]["y"] == deduped[0]["y"]:
        deduped.pop()
    return deduped if len(deduped) >= 3 else points


def _simplify_commands(commands: list[dict[str, Any]], *, remove_collinear: bool = True) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    start: Point | None = None
    current: Point | None = None
    total = len(commands)
    for index, command in enumerate(commands):
        cmd = command["cmd"]
        if cmd == "M":
            start = Point(command["x"], command["y"])
            current = start
            result.append(command)
        elif cmd == "L":
            target = Point(command["x"], command["y"])
            if current == target:
                # Preserve a lone degenerate segment (e.g. round-cap dot) if nothing else follows.
                if len(result) == 1 and index == total - 1:
                    result.append(command)
                continue
            if (
                remove_collinear
                and len(result) >= 2
                and result[-1]["cmd"] == "L"
                and result[-2]["cmd"] in {"M", "L"}
                and current is not None
            ):
                previous_data = result[-2]
                previous = Point(previous_data["x"], previous_data["y"])
                if is_between_collinear(previous, current, target):
                    result[-1] = command
                    current = target
                    continue
            result.append(command)
            current = target
        elif cmd == "Z":
            if (
                start is not None
                and len(result) >= 3
                and result[-1]["cmd"] == "L"
                and Point(result[-1]["x"], result[-1]["y"]) == start
            ):
                result.pop()
            result.append(command)
            current = start
        else:
            result.append(command)
            if cmd in {"Q", "C"}:
                current = Point(command["x"], command["y"])
    return result


def optimize_document(document: dict[str, Any], precision: int = 4) -> dict[str, Any]:
    """Remove mathematically redundant straight-line/polygon nodes and round coordinates.

    Curves, shape order, layers, relationships, paints, and positive dimensions
    remain valid and visually preserved.
    """
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 10:
        raise ValueError("precision must be an integer between 0 and 10.")
    optimized = deepcopy(validate_document(document))
    for layer in optimized["layers"]:
        for shape in layer["shapes"]:
            if shape["type"] == "path":
                shape["commands"] = _simplify_commands(shape["commands"], remove_collinear=True)
            elif shape["type"] == "polygon":
                shape["points"] = _simplify_polygon_points(shape["points"])
    optimized = _round_document(optimized, precision)
    for layer in optimized["layers"]:
        for shape in layer["shapes"]:
            if shape["type"] == "path":
                shape["commands"] = _simplify_commands(shape["commands"], remove_collinear=False)
            elif shape["type"] == "polygon":
                shape["points"] = _simplify_polygon_points(shape["points"])
    return validate_document(optimized)
