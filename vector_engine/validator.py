"""Strict JSON IR and SVG validation for VectorMind-AI."""
from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite
import re
from typing import Any
import xml.etree.ElementTree as ET

from utils.validation import ValidationError, validate_svg

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

SCHEMA_VERSION = "1.0"
MAX_CANVAS_DIMENSION = 16_384
MAX_LAYERS = 256
MAX_SHAPES = 2_000
MAX_POLYGON_POINTS = 4_096
MAX_PATH_COMMANDS = 4_096
MAX_RELATIONSHIPS = 4_096
MAX_JSON_BYTES = 10_000_000
MAX_SVG_BYTES = 10_000_000
COLOR = re.compile(r"^(none|#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6})$")
IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
SAFE_SVG_ELEMENTS = frozenset({
    "svg",
    "title",
    "desc",
    "g",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polygon",
    "polyline",
    "defs",
    "lineargradient",
    "radialgradient",
    "stop",
    "clippath",
    "mask",
})
_REFERENCE_ATTRS = frozenset({"href", "src", "action", "formaction", "poster", "background", "ping"})
_XML_INVALID_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_DTD_OR_ENTITY = re.compile(r"<!\s*(doctype|entity)\b", re.IGNORECASE)
_PI_NON_XML = re.compile(r"<\?(?!xml(?:\s|\?>))", re.IGNORECASE)
_URL_FUNC = re.compile(r"url\s*\(([^)]*)\)", re.IGNORECASE)
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_DANGEROUS_SCHEME = re.compile(r"^(javascript|vbscript|data|file)\s*:", re.IGNORECASE)
_DANGEROUS_STYLE_TOKEN = re.compile(r"(@import|expression\s*\(|javascript\s*:|vbscript\s*:|behavior\s*:|-moz-binding|data\s*:)", re.IGNORECASE)


class VectorValidationError(ValueError):
    """Raised when a JSON vector document is malformed or unsafe."""


def _fail(message: str) -> None:
    raise VectorValidationError(message)


def _number(value: Any, name: str, limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        _fail(f"{name} must be a finite number.")
    if abs(value) > limit:
        _fail(f"{name} exceeds the supported coordinate range.")
    return float(value)


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        _fail(f"{name} must be a short SVG-safe identifier.")
    return value


def _exact_keys(value: dict[str, Any], allowed: set[str], required: set[str], name: str) -> None:
    missing, extra = required - value.keys(), value.keys() - allowed
    if missing:
        _fail(f"{name} is missing {', '.join(sorted(missing))}.")
    if extra:
        _fail(f"{name} contains unsupported fields: {', '.join(sorted(extra))}.")


def _point(value: Any, name: str, limit: float) -> dict[str, float]:
    if not isinstance(value, dict):
        _fail(f"{name} must be an object.")
    _exact_keys(value, {"x", "y"}, {"x", "y"}, name)
    return {"x": _number(value["x"], f"{name}.x", limit), "y": _number(value["y"], f"{name}.y", limit)}


def _paint(shape: dict[str, Any], limit: float) -> None:
    if not isinstance(shape["fill"], str) or not COLOR.fullmatch(shape["fill"]):
        _fail("fill must be 'none' or a #RGB/#RRGGBB color.")
    if not isinstance(shape["stroke"], str) or not COLOR.fullmatch(shape["stroke"]):
        _fail("stroke must be 'none' or a #RGB/#RRGGBB color.")
    if _number(shape["stroke_width"], "stroke_width", limit) < 0:
        _fail("stroke_width cannot be negative.")


def _reject_non_finite_constant(token: str) -> None:
    _fail(f"Non-standard JSON constant {token!r} is not allowed.")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"Duplicate JSON key {key!r} is not allowed.")
        result[key] = value
    return result


def _text(value: Any, name: str, max_length: int) -> str:
    if not isinstance(value, str) or len(value) > max_length:
        _fail(f"{name} must be a short string.")
    if _XML_INVALID_CHARS.search(value):
        _fail(f"{name} contains invalid control characters.")
    return value


def _normalize_css_text(value: str) -> str:
    without_comments = _CSS_COMMENT.sub("", value)
    return re.sub(r"[\x00-\x20]+", "", without_comments).lower()


def _validate_url_references(value: str, name: str) -> None:
    for match in _URL_FUNC.finditer(value):
        target = match.group(1).strip().strip("\"'").strip()
        if not target.startswith("#") or not IDENTIFIER.fullmatch(target[1:]):
            _fail(f"External or unsafe url() reference in attribute {name!r} is not allowed.")


def _validate_safe_svg(root: ET.Element) -> None:
    seen_ids: set[str] = set()
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1].lower()
        if tag not in SAFE_SVG_ELEMENTS:
            _fail(f"Unsafe or unsupported SVG element <{tag}> was rejected.")
        for attribute, raw_value in node.attrib.items():
            name = attribute.rsplit("}", 1)[-1].lower()
            value = raw_value.strip()
            compact = re.sub(r"[\x00-\x20]+", "", value).lower()
            if name.startswith("on"):
                _fail("SVG event handlers are not allowed.")
            if name == "id" and value:
                if value in seen_ids:
                    _fail("Duplicate SVG element id was rejected.")
                seen_ids.add(value)
            if name in _REFERENCE_ATTRS:
                if not value.startswith("#") or not IDENTIFIER.fullmatch(value[1:]):
                    _fail("External or unsafe SVG resource reference was rejected.")
            if name == "style":
                normalized_style = _normalize_css_text(value)
                if _DANGEROUS_STYLE_TOKEN.search(normalized_style):
                    _fail("Unsafe SVG style attribute was rejected.")
                _validate_url_references(_CSS_COMMENT.sub("", value), name)
            else:
                if _DANGEROUS_SCHEME.search(compact):
                    _fail(f"Unsafe URI scheme in attribute {name!r} was rejected.")
                if "url(" in compact:
                    _validate_url_references(value, name)


def validate_path_commands(commands: Any, limit: float = MAX_CANVAS_DIMENSION * 10) -> None:
    if not isinstance(commands, list) or not commands or len(commands) > MAX_PATH_COMMANDS:
        _fail("path commands must be a non-empty bounded list.")
    allowed_map = {
        "M": {"cmd", "x", "y"},
        "L": {"cmd", "x", "y"},
        "Q": {"cmd", "x1", "y1", "x", "y"},
        "C": {"cmd", "x1", "y1", "x2", "y2", "x", "y"},
        "Z": {"cmd"},
    }
    current = None
    closed = False
    for index, command in enumerate(commands):
        if not isinstance(command, dict) or not isinstance(command.get("cmd"), str):
            _fail(f"path command {index} is invalid.")
        cmd = command["cmd"]
        if cmd not in allowed_map:
            _fail(f"Unsupported path command {cmd!r}.")
        _exact_keys(command, allowed_map[cmd], allowed_map[cmd], f"path command {index}")
        if cmd == "M" and current is not None:
            _fail("A path may contain exactly one initial move command.")
        if cmd != "M" and current is None:
            _fail("A path must start with M.")
        if closed:
            _fail("Commands cannot follow Z.")
        for key in allowed_map[cmd] - {"cmd"}:
            _number(command[key], f"path command {index}.{key}", limit)
        current = cmd
        closed = cmd == "Z"
    if commands[0]["cmd"] != "M":
        _fail("A path must start with M.")


def _path_commands(commands: Any, limit: float) -> None:
    validate_path_commands(commands, limit)


def _shape(shape: Any, limit: float) -> None:
    if not isinstance(shape, dict):
        _fail("Each shape must be an object.")
    common = {"id", "type", "fill", "stroke", "stroke_width", "parent_id", "related_to"}
    if not all(key in shape for key in ("id", "type", "fill", "stroke", "stroke_width")):
        _fail("Every shape requires id, type, fill, stroke, and stroke_width.")
    _identifier(shape["id"], "shape.id")
    if "parent_id" in shape:
        _identifier(shape["parent_id"], "shape.parent_id")
    if "related_to" in shape:
        if not isinstance(shape["related_to"], list):
            _fail("shape.related_to must be an identifier list.")
        for index, item in enumerate(shape["related_to"]):
            _identifier(item, f"shape.related_to[{index}]")
    _paint(shape, limit)
    shape_type = shape["type"]
    allowed = {
        "circle": common | {"cx", "cy", "r"},
        "ellipse": common | {"cx", "cy", "rx", "ry"},
        "rect": common | {"x", "y", "width", "height", "rx", "ry"},
        "polygon": common | {"points"},
        "path": common | {"commands"},
    }
    if not isinstance(shape_type, str) or shape_type not in allowed:
        _fail("Unsupported shape type.")
    _exact_keys(shape, allowed[shape_type], {"id", "type", "fill", "stroke", "stroke_width"}, "shape")
    required = {
        "circle": {"cx", "cy", "r"},
        "ellipse": {"cx", "cy", "rx", "ry"},
        "rect": {"x", "y", "width", "height"},
        "polygon": {"points"},
        "path": {"commands"},
    }[shape_type]
    if not required <= shape.keys() or not shape.keys() <= allowed[shape_type]:
        _fail(f"Invalid fields for {shape_type} shape.")
    if shape_type in {"circle", "ellipse"}:
        for key in required:
            if _number(shape[key], f"shape.{key}", limit) <= 0 and key in {"r", "rx", "ry"}:
                _fail(f"shape.{key} must be positive.")
    elif shape_type == "rect":
        for key in required | ({"rx", "ry"} & shape.keys()):
            value = _number(shape[key], f"shape.{key}", limit)
            if key in {"width", "height", "rx", "ry"} and value < 0:
                _fail(f"shape.{key} cannot be negative.")
        if shape["width"] == 0 or shape["height"] == 0:
            _fail("Rectangle dimensions must be positive.")
    elif shape_type == "polygon":
        if not isinstance(shape["points"], list) or len(shape["points"]) < 3 or len(shape["points"]) > MAX_POLYGON_POINTS:
            _fail("A polygon needs between 3 and 4096 points.")
        for index, point in enumerate(shape["points"]):
            _point(point, f"polygon point {index}", limit)
    else:
        validate_path_commands(shape["commands"], limit)


def _check_parent_cycles(parents: dict[str, str]) -> None:
    for start in parents:
        visited: set[str] = set()
        current: str | None = start
        while current is not None:
            if current in visited:
                _fail("Shape parent_id relationships must not contain cycles.")
            visited.add(current)
            current = parents.get(current)


def validate_document(document: str | dict[str, Any]) -> dict[str, Any]:
    """Validate strict JSON IR and return a detached normalized JSON object."""
    if isinstance(document, str):
        if not document or len(document) > MAX_JSON_BYTES:
            _fail("Document JSON is empty or exceeds the size limit.")
        try:
            document = json.loads(
                document,
                parse_constant=_reject_non_finite_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except VectorValidationError:
            raise
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise VectorValidationError("Document is not valid JSON.") from exc
    if not isinstance(document, dict):
        _fail("Vector document must be a JSON object.")
    _exact_keys(document, {"schema_version", "canvas", "layers", "relationships", "title"}, {"schema_version", "canvas", "layers"}, "document")
    if not isinstance(document["schema_version"], str) or document["schema_version"] != SCHEMA_VERSION:
        _fail(f"schema_version must be {SCHEMA_VERSION}.")
    canvas = document["canvas"]
    if not isinstance(canvas, dict):
        _fail("canvas must be an object.")
    _exact_keys(canvas, {"width", "height", "view_box"}, {"width", "height"}, "canvas")
    width = _number(canvas["width"], "canvas.width", MAX_CANVAS_DIMENSION)
    height = _number(canvas["height"], "canvas.height", MAX_CANVAS_DIMENSION)
    if width <= 0 or height <= 0:
        _fail("Canvas dimensions must be positive.")
    if "view_box" in canvas:
        if not isinstance(canvas["view_box"], list) or len(canvas["view_box"]) != 4:
            _fail("canvas.view_box must have four numbers.")
        vb_values = [_number(value, f"canvas.view_box[{index}]", MAX_CANVAS_DIMENSION) for index, value in enumerate(canvas["view_box"])]
        if vb_values[2] <= 0 or vb_values[3] <= 0:
            _fail("canvas.view_box width and height must be positive.")
    if not isinstance(document["layers"], list) or not document["layers"] or len(document["layers"]) > MAX_LAYERS:
        _fail("Document requires a bounded non-empty list of layers.")
    coordinate_limit = max(width, height) * 10
    shape_ids: set[str] = set()
    layer_ids: set[str] = set()
    all_ids: set[str] = set()
    parents: dict[str, str] = {}
    total_shapes = 0
    for layer in document["layers"]:
        if not isinstance(layer, dict):
            _fail("Each layer must be an object.")
        _exact_keys(layer, {"id", "name", "visible", "shapes"}, {"id", "name", "shapes"}, "layer")
        layer_id = _identifier(layer["id"], "layer.id")
        if layer_id in all_ids:
            _fail("Layer ids must be unique across all document identifiers.")
        layer_ids.add(layer_id)
        all_ids.add(layer_id)
        _text(layer["name"], "Layer name", 128)
        if "visible" in layer and not isinstance(layer["visible"], bool):
            _fail("layer.visible must be boolean.")
        if not isinstance(layer["shapes"], list):
            _fail("layer.shapes must be a list.")
        for shape in layer["shapes"]:
            total_shapes += 1
            if total_shapes > MAX_SHAPES:
                _fail("Document has too many shapes.")
            _shape(shape, coordinate_limit)
            if shape["id"] in all_ids:
                _fail("Shape ids must be unique across all document identifiers.")
            shape_ids.add(shape["id"])
            all_ids.add(shape["id"])
            if "parent_id" in shape:
                parents[shape["id"]] = shape["parent_id"]
    for layer in document["layers"]:
        for shape in layer["shapes"]:
            references = ([shape["parent_id"]] if "parent_id" in shape else []) + shape.get("related_to", [])
            if any(reference not in shape_ids or reference == shape["id"] for reference in references):
                _fail("Shape relationships must reference another declared shape.")
    _check_parent_cycles(parents)
    if "relationships" in document:
        if not isinstance(document["relationships"], list) or len(document["relationships"]) > MAX_RELATIONSHIPS:
            _fail("relationships must be a bounded list.")
        for relation in document["relationships"]:
            if not isinstance(relation, dict):
                _fail("relationship must be an object.")
            _exact_keys(relation, {"from", "to", "kind"}, {"from", "to", "kind"}, "relationship")
            rel_from = _identifier(relation["from"], "relationship.from")
            rel_to = _identifier(relation["to"], "relationship.to")
            if rel_from not in shape_ids or rel_to not in shape_ids or rel_from == rel_to:
                _fail("relationship endpoints must be distinct shape ids.")
            rel_kind = relation["kind"]
            if not isinstance(rel_kind, str) or rel_kind not in {"align", "contain", "reference"}:
                _fail("relationship kind is unsupported.")
    if "title" in document:
        _text(document["title"], "title", 256)
    return deepcopy(document)


def sanitize_svg(svg: str) -> str:
    """Validate and serialize SVG after rejecting scripts, events, DTDs, and remote resources."""
    if not isinstance(svg, str) or not svg or len(svg) > MAX_SVG_BYTES:
        _fail("SVG output must be a non-empty bounded string.")
    if _DTD_OR_ENTITY.search(svg) or _PI_NON_XML.search(svg):
        _fail("DTD declarations, entities, and non-XML processing instructions are not allowed.")
    try:
        root = validate_svg(svg)
    except ValidationError as exc:
        raise VectorValidationError(str(exc)) from exc
    _validate_safe_svg(root)
    return ET.tostring(root, encoding="unicode")
