"""Generate layered editable SVG from the strict VectorMind JSON IR."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Any

from vector_engine.path_generator import format_number, path_data
from vector_engine.validator import VectorValidationError, sanitize_svg, validate_document

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
_SAFE_META_KEY = re.compile(r"^[a-z][a-z0-9-]{0,31}$")


def _tag(name: str) -> str:
    return f"{{{SVG_NS}}}{name}"


def _paint(shape: dict[str, Any], precision: int) -> dict[str, str]:
    attrs = {"id": shape["id"], "fill": shape["fill"], "stroke": shape["stroke"], "stroke-width": format_number(shape["stroke_width"], precision)}
    if shape["fill"] != "none" and shape["stroke"] == "none":
        # A sub-pixel same-colour stroke makes neighbouring fitted fills overlap
        # at rasterization time.  It removes anti-alias hairline seams without
        # adding geometry or changing the editable IR/path budget.
        attrs.update({
            "stroke": shape["fill"],
            "stroke-width": format_number(0.6, precision),
            "stroke-linejoin": "round",
            "paint-order": "stroke fill",
            "data-vectormind-seam-bleed": "0.3",
        })
    elif shape["stroke"] != "none":
        attrs.update({"stroke-linecap": "round", "stroke-linejoin": "round"})
    return attrs


def document_to_svg(
    document: str | dict[str, Any],
    precision: int = 4,
    metadata: dict[str, str] | None = None,
) -> str:
    """Convert validated JSON geometry into sanitized, editable SVG."""
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 10:
        raise ValueError("precision must be an integer between 0 and 10.")
    validated = validate_document(document)
    canvas = validated["canvas"]
    view_box = canvas.get("view_box", [0, 0, canvas["width"], canvas["height"]])
    root_attrs = {
        "width": format_number(canvas["width"], precision),
        "height": format_number(canvas["height"], precision),
        "viewBox": " ".join(format_number(value, precision) for value in view_box),
        "preserveAspectRatio": "xMidYMid meet",
        "role": "img",
        "data-vectormind-schema": validated["schema_version"],
    }
    if metadata is not None:
        for key, value in metadata.items():
            if not isinstance(key, str) or not _SAFE_META_KEY.fullmatch(key):
                raise VectorValidationError(f"Unsupported SVG metadata key {key!r}.")
            if not isinstance(value, str) or len(value) > 128:
                raise VectorValidationError(f"SVG metadata value for {key!r} must be a short string.")
            root_attrs[f"data-vectormind-{key}"] = value
    if validated.get("relationships"):
        root_attrs["data-vectormind-relationships"] = json.dumps(
            validated["relationships"],
            separators=(",", ":"),
        )
    root = ET.Element(_tag("svg"), **root_attrs)
    if validated.get("title"):
        ET.SubElement(root, _tag("title")).text = validated["title"]
    for layer in validated["layers"]:
        attributes = {"id": layer["id"], "data-layer-name": layer["name"]}
        if layer.get("visible") is False:
            attributes["display"] = "none"
        group = ET.SubElement(root, _tag("g"), **attributes)
        for shape in layer["shapes"]:
            attrs = _paint(shape, precision)
            if "parent_id" in shape:
                attrs["data-parent-id"] = shape["parent_id"]
            if "related_to" in shape:
                attrs["data-related-to"] = " ".join(shape["related_to"])
            if shape["type"] == "circle":
                attrs.update({key: format_number(shape[key], precision) for key in ("cx", "cy", "r")})
                ET.SubElement(group, _tag("circle"), **attrs)
            elif shape["type"] == "ellipse":
                attrs.update({key: format_number(shape[key], precision) for key in ("cx", "cy", "rx", "ry")})
                ET.SubElement(group, _tag("ellipse"), **attrs)
            elif shape["type"] == "rect":
                attrs.update({key: format_number(shape[key], precision) for key in ("x", "y", "width", "height")})
                for key in ("rx", "ry"):
                    if key in shape:
                        attrs[key] = format_number(shape[key], precision)
                ET.SubElement(group, _tag("rect"), **attrs)
            elif shape["type"] == "polygon":
                attrs["points"] = " ".join(f"{format_number(point['x'], precision)},{format_number(point['y'], precision)}" for point in shape["points"])
                ET.SubElement(group, _tag("polygon"), **attrs)
            else:
                attrs["d"] = path_data(shape["commands"], precision)
                ET.SubElement(group, _tag("path"), **attrs)
    return sanitize_svg(ET.tostring(root, encoding="unicode"))
