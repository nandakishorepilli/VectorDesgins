from copy import deepcopy
import json
import math
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from vector_engine import renderer as renderer_module
from vector_engine.bezier import (
    cubic_controls_from_quadratic,
    cubic_derivative,
    cubic_point,
    is_quadratic_flat_line,
    quadratic_control_from_midpoint,
    quadratic_derivative,
    quadratic_point,
    split_cubic,
    split_quadratic,
    validate_cubic,
    validate_quadratic,
)
from vector_engine.geometry import (
    Circle,
    Ellipse,
    Line,
    Point,
    Polygon,
    Rectangle,
    are_collinear,
    is_between_collinear,
    polygon_area,
)
from vector_engine.optimizer import optimize_document
from vector_engine.path_generator import (
    cubic_commands,
    format_number,
    line_commands,
    path_data,
    path_from_document,
    polygon_commands,
    quadratic_commands,
    rect_commands,
)
from vector_engine.renderer import (
    PNG_SIGNATURE,
    PreviewUnavailableError,
    is_cairosvg_available,
    render_document_preview,
    render_preview,
)
from vector_engine.svg_generator import SVG_NS, document_to_svg
from vector_engine.validator import VectorValidationError, sanitize_svg, validate_document


def document() -> dict:
    return {
        "schema_version": "1.0",
        "title": "Engine test",
        "canvas": {"width": 200, "height": 100},
        "layers": [
            {
                "id": "base",
                "name": "Base",
                "shapes": [
                    {
                        "id": "disk",
                        "type": "circle",
                        "cx": 30,
                        "cy": 30,
                        "r": 20,
                        "fill": "#123456",
                        "stroke": "none",
                        "stroke_width": 0,
                    },
                    {
                        "id": "curve",
                        "type": "path",
                        "fill": "none",
                        "stroke": "#000",
                        "stroke_width": 2,
                        "parent_id": "disk",
                        "commands": [
                            {"cmd": "M", "x": 0, "y": 0},
                            {"cmd": "Q", "x1": 50, "y1": 80, "x": 100, "y": 0},
                            {"cmd": "C", "x1": 120, "y1": 0, "x2": 140, "y2": 80, "x": 180, "y": 20},
                        ],
                    },
                ],
            },
            {
                "id": "details",
                "name": "Details",
                "visible": False,
                "shapes": [
                    {
                        "id": "box",
                        "type": "rect",
                        "x": 150,
                        "y": 40,
                        "width": 20,
                        "height": 30,
                        "fill": "#fff",
                        "stroke": "#000000",
                        "stroke_width": 1,
                    }
                ],
            },
        ],
        "relationships": [{"from": "curve", "to": "disk", "kind": "reference"}],
    }


def full_shapes_document() -> dict:
    return {
        "schema_version": "1.0",
        "title": "All shapes",
        "canvas": {"width": 400, "height": 300, "view_box": [10, 20, 380, 260]},
        "layers": [
            {
                "id": "layer-main",
                "name": "Layer data: overview",
                "visible": True,
                "shapes": [
                    {"id": "c1", "type": "circle", "cx": 50, "cy": 50, "r": 25, "fill": "#abc", "stroke": "#111111", "stroke_width": 2},
                    {"id": "e1", "type": "ellipse", "cx": 150, "cy": 60, "rx": 40, "ry": 20, "fill": "none", "stroke": "#222222", "stroke_width": 1.5, "related_to": ["c1"]},
                    {"id": "r1", "type": "rect", "x": 20, "y": 100, "width": 80, "height": 50, "rx": 6, "ry": 4, "fill": "#f0f0f0", "stroke": "#333", "stroke_width": 1, "parent_id": "c1"},
                    {"id": "p1", "type": "polygon", "points": [{"x": 120, "y": 120}, {"x": 180, "y": 120}, {"x": 150, "y": 180}], "fill": "#00ff00", "stroke": "none", "stroke_width": 0},
                    {"id": "path1", "type": "path", "fill": "none", "stroke": "#000000", "stroke_width": 2, "commands": [{"cmd": "M", "x": 10, "y": 200}, {"cmd": "L", "x": 90, "y": 200}, {"cmd": "Q", "x1": 120, "y1": 240, "x": 150, "y": 200}, {"cmd": "C", "x1": 170, "y1": 160, "x2": 190, "y2": 240, "x": 220, "y": 200}, {"cmd": "Z"}]},
                ],
            }
        ],
        "relationships": [{"from": "e1", "to": "c1", "kind": "align"}],
    }


def _assert_points_close(first: Point, second: Point, tol: float = 1e-9) -> None:
    assert math.isclose(first.x, second.x, abs_tol=tol)
    assert math.isclose(first.y, second.y, abs_tol=tol)


# ---------------------------------------------------------------------------
# Mathematical geometry
# ---------------------------------------------------------------------------

def test_geometry_operations_are_mathematical():
    start, end = Point(0, 0), Point(3, 4)
    line = Line(start, end)
    assert line.length == 5
    assert line.midpoint == Point(1.5, 2.0)
    _assert_points_close(line.point_at(0.2), Point(0.6, 0.8))

    circle = Circle(Point(0, 0), 2)
    assert circle.radius == 2
    assert math.isclose(circle.area, 4 * math.pi)
    assert math.isclose(circle.circumference, 4 * math.pi)

    ellipse = Ellipse(Point(1, 2), 3, 5)
    assert math.isclose(ellipse.area, 15 * math.pi)

    rect = Rectangle(1, 2, 4, 3)
    assert rect.area == 12
    assert rect.perimeter == 14
    assert rect.corners == (Point(1, 2), Point(5, 2), Point(5, 5), Point(1, 5))

    tri = (Point(0, 0), Point(4, 0), Point(0, 3))
    assert polygon_area(tri) == 6
    polygon = Polygon(tri)
    assert polygon.signed_area == 6
    assert polygon.area == 6
    assert polygon.perimeter == 12


@pytest.mark.parametrize("factory", [
    lambda: Point(float("nan"), 0),
    lambda: Point(0, float("inf")),
    lambda: Point(True, 0),
    lambda: Line(Point(0, 0), (1, 1)),  # type: ignore[arg-type]
    lambda: Line(Point(0, 0), Point(1, 1)).point_at(1.5),
    lambda: Circle(Point(0, 0), 0),
    lambda: Circle(Point(0, 0), -2),
    lambda: Circle(Point(0, 0), float("inf")),
    lambda: Circle(Point(0, 0), True),
    lambda: Ellipse(Point(0, 0), 0, 5),
    lambda: Ellipse(Point(0, 0), 5, float("nan")),
    lambda: Rectangle(0, 0, 0, 10),
    lambda: Rectangle(0, 0, 10, -1),
    lambda: Rectangle(float("inf"), 0, 10, 10),
    lambda: Polygon((Point(0, 0), Point(1, 1))),
    lambda: Polygon((Point(0, 0), Point(1, 1), "bad")),  # type: ignore[arg-type]
    lambda: are_collinear(Point(0, 0), Point(1, 0), Point(2, 0), tolerance=-1),
])
def test_geometry_rejects_invalid_inputs(factory):
    with pytest.raises(ValueError):
        factory()


def test_collinearity_is_scale_aware_and_detects_foldback():
    # Tiny right triangle must NOT be considered collinear despite tiny raw cross product.
    assert not are_collinear(Point(0, 0), Point(1e-5, 0), Point(0, 1e-5))
    assert are_collinear(Point(0, 0), Point(5, 0), Point(10, 0))
    assert is_between_collinear(Point(0, 0), Point(5, 0), Point(10, 0))
    # Foldback is collinear but NOT monotonically between.
    assert are_collinear(Point(0, 0), Point(10, 0), Point(5, 0))
    assert not is_between_collinear(Point(0, 0), Point(10, 0), Point(5, 0))


# ---------------------------------------------------------------------------
# Bezier mathematics
# ---------------------------------------------------------------------------

def test_bezier_evaluation_and_control_calculation():
    assert quadratic_point(Point(0, 0), Point(5, 10), Point(10, 0), 0.5) == Point(5, 5)
    control = quadratic_control_from_midpoint(Point(0, 0), Point(5, 5), Point(10, 0))
    assert quadratic_point(Point(0, 0), control, Point(10, 0), 0.5) == Point(5, 5)
    off_center = quadratic_control_from_midpoint(Point(0, 0), Point(3, 6), Point(12, 0), t=0.25)
    _assert_points_close(quadratic_point(Point(0, 0), off_center, Point(12, 0), 0.25), Point(3, 6))
    assert cubic_point(Point(0, 0), Point(0, 10), Point(10, 10), Point(10, 0), 1) == Point(10, 0)


def test_bezier_degree_elevation_subdivision_and_derivatives():
    p0, p1, p2 = Point(0, 0), Point(40, 100), Point(100, 20)
    c1, c2 = cubic_controls_from_quadratic(p0, p1, p2)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        _assert_points_close(quadratic_point(p0, p1, p2, t), cubic_point(p0, c1, c2, p2, t))

    q_left, q_right = split_quadratic(p0, p1, p2, 0.4)
    _assert_points_close(q_left[2], quadratic_point(p0, p1, p2, 0.4))
    _assert_points_close(q_right[0], q_left[2])
    _assert_points_close(quadratic_point(*q_left, 0.5), quadratic_point(p0, p1, p2, 0.2))
    _assert_points_close(quadratic_point(*q_right, 0.5), quadratic_point(p0, p1, p2, 0.7))

    b0, b1, b2, b3 = Point(0, 0), Point(20, 80), Point(80, -40), Point(100, 10)
    c_left, c_right = split_cubic(b0, b1, b2, b3, 0.5)
    _assert_points_close(c_left[3], cubic_point(b0, b1, b2, b3, 0.5))
    _assert_points_close(cubic_point(*c_left, 0.5), cubic_point(b0, b1, b2, b3, 0.25))
    _assert_points_close(cubic_point(*c_right, 0.5), cubic_point(b0, b1, b2, b3, 0.75))

    _assert_points_close(quadratic_derivative(p0, p1, p2, 0.0), Point(80, 200))
    _assert_points_close(cubic_derivative(b0, b1, b2, b3, 0.0), Point(60, 240))
    assert is_quadratic_flat_line(Point(0, 0), Point(5, 0), Point(10, 0))
    assert not is_quadratic_flat_line(Point(0, 0), Point(5, 5), Point(10, 0))


@pytest.mark.parametrize("call", [
    lambda: quadratic_point(Point(0, 0), Point(5, 5), Point(10, 0), -0.1),
    lambda: quadratic_point(Point(0, 0), Point(5, 5), Point(10, 0), float("nan")),
    lambda: cubic_point(Point(0, 0), Point(1, 2), Point(3, 4), Point(5, 6), True),
    lambda: quadratic_control_from_midpoint(Point(0, 0), Point(0, 0), Point(10, 0), t=0.0),
    lambda: quadratic_control_from_midpoint(Point(0, 0), Point(10, 0), Point(10, 0), t=1.0),
    lambda: validate_quadratic(Point(1, 1), Point(1, 1), Point(1, 1)),
    lambda: validate_cubic(Point(1, 1), Point(1, 1), Point(1, 1), Point(1, 1)),
])
def test_bezier_rejects_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------------
# Path generator
# ---------------------------------------------------------------------------

def test_path_generator_supports_beziers_and_primitive_builders():
    commands = document()["layers"][0]["shapes"][1]["commands"]
    assert path_data(commands, precision=2) == "M 0 0 Q 50 80 100 0 C 120 0 140 80 180 20"
    assert path_from_document(document(), "curve", precision=2) == "M 0 0 Q 50 80 100 0 C 120 0 140 80 180 20"
    assert path_data(line_commands(Line(Point(1, 2), Point(3, 4)))) == "M 1 2 L 3 4"
    assert path_data(rect_commands(Rectangle(0, 0, 10, 5))) == "M 0 0 L 10 0 L 10 5 L 0 5 Z"
    assert path_data(polygon_commands((Point(0, 0), Point(10, 0), Point(5, 8)))) == "M 0 0 L 10 0 L 5 8 Z"
    assert path_data(quadratic_commands(Point(0, 0), Point(5, 10), Point(10, 0))) == "M 0 0 Q 5 10 10 0"
    assert path_data(cubic_commands(Point(0, 0), Point(2, 8), Point(8, 8), Point(10, 0))) == "M 0 0 C 2 8 8 8 10 0"
    assert format_number(-0.00001, precision=3) == "0"


@pytest.mark.parametrize("bad_commands", [
    [],
    [{"cmd": "L", "x": 0, "y": 0}],
    [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "M", "x": 1, "y": 1}],
    [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "H", "x": 5}],
    [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "m", "x": 1, "y": 1}],
    [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "A", "x": 1, "y": 1}],
    [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "Z"}, {"cmd": "L", "x": 5, "y": 5}],
    [{"cmd": "M", "x": float("nan"), "y": 0}],
    [{"cmd": "M", "x": 0, "y": float("inf")}],
    [{"cmd": "M", "x": 0, "y": 0, "extra": 1}],
    [{"cmd": "Q", "x1": 1, "y1": 2, "x": 3}],
])
def test_path_data_rejects_malformed_paths(bad_commands):
    with pytest.raises(VectorValidationError):
        path_data(bad_commands)


def test_path_generator_rejects_invalid_numbers_and_lookup():
    with pytest.raises(VectorValidationError):
        format_number(float("nan"))
    with pytest.raises(VectorValidationError):
        format_number(True)
    with pytest.raises(ValueError):
        format_number(1.0, precision=True)  # type: ignore[arg-type]
    with pytest.raises(VectorValidationError):
        path_from_document(document(), "disk")
    with pytest.raises(VectorValidationError):
        path_from_document(document(), "missing")


# ---------------------------------------------------------------------------
# SVG generation & XML validity
# ---------------------------------------------------------------------------

def test_svg_generation_preserves_layers_and_editable_path_data():
    svg = document_to_svg(document())
    assert f'xmlns="{SVG_NS}"' in svg
    assert "ns0:" not in svg
    assert 'id="base"' in svg
    assert 'display="none"' in svg
    assert "<path" in svg and 'd="M 0 0 Q 50 80 100 0' in svg
    assert 'data-parent-id="disk"' in svg
    assert "<image" not in svg.lower()


def test_svg_generation_all_shapes_relationships_and_xml_validity():
    doc = full_shapes_document()
    svg = document_to_svg(json.dumps(doc))
    root = ET.fromstring(svg)
    assert root.tag == f"{{{SVG_NS}}}svg"
    assert root.get("width") == "400"
    assert root.get("height") == "300"
    assert root.get("viewBox") == "10 20 380 260"
    assert json.loads(root.get("data-vectormind-relationships", "[]")) == doc["relationships"]

    tags = [node.tag.rsplit("}", 1)[-1] for node in root.iter()]
    for expected in ("title", "g", "circle", "ellipse", "rect", "polygon", "path"):
        assert expected in tags
    assert "image" not in tags
    assert 'rx="6"' in svg and 'ry="4"' in svg
    assert 'data-related-to="c1"' in svg
    assert 'data-layer-name="Layer data: overview"' in svg


# ---------------------------------------------------------------------------
# Security & validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda value: value["layers"][0]["shapes"][1].update({"commands": [{"cmd": "L", "x": 0, "y": 0}]}),
    lambda value: value["layers"][0]["shapes"][1].update({"commands": [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "Z"}, {"cmd": "L", "x": 1, "y": 1}]}),
    lambda value: value["layers"][0]["shapes"][0].update({"fill": "url(http://bad)"}),
    lambda value: value["layers"][0]["shapes"][0].update({"stroke": "javascript:alert(1)"}),
    lambda value: value["layers"][0]["shapes"][0].update({"stroke_width": -1}),
    lambda value: value["layers"][0]["shapes"][0].update({"id": "box"}),
    lambda value: value["layers"][0]["shapes"][0].update({"id": "base"}),  # collides with layer id
    lambda value: value["layers"][1].update({"id": "base"}),  # duplicate layer id
    lambda value: value["layers"][0]["shapes"][0].update({"cx": float("inf")}),
    lambda value: value["layers"][0]["shapes"][0].update({"cy": float("nan")}),
    lambda value: value["layers"][0]["shapes"][0].update({"r": 0}),
    lambda value: value["layers"][0]["shapes"][0].update({"cx": True}),
    lambda value: value["layers"][0]["shapes"][0].update({"cx": 999999}),
    lambda value: value["layers"][0]["shapes"][0].update({"type": ["unhashable"]}),
    lambda value: value["canvas"].update({"view_box": [0, 0, -100, 100]}),
    lambda value: value["canvas"].update({"view_box": [0, 0, 100, 0]}),
    lambda value: value["layers"][0]["shapes"][0].update({"parent_id": "nonexistent"}),
    lambda value: value["layers"][0]["shapes"][0].update({"parent_id": "curve"}),  # cycle with curve->disk
    lambda value: value["layers"][0]["shapes"][0].update({"related_to": ["bad id!"]}),
    lambda value: value["relationships"].append({"from": ["unhashable"], "to": "disk", "kind": "align"}),
    lambda value: value["relationships"].append({"from": "curve", "to": "base", "kind": "align"}),  # layer id
    lambda value: value["relationships"].append({"from": "curve", "to": "disk", "kind": ["bad"]}),
    lambda value: value.update({"title": "bad\x00title"}),
    lambda value: value["layers"][0].update({"name": "bad\x07name"}),
])
def test_validator_rejects_malformed_documents(mutate):
    value = document()
    mutate(value)
    with pytest.raises(VectorValidationError):
        validate_document(value)


@pytest.mark.parametrize("bad_json", [
    "",
    "{not valid json",
    "[]",
    '{"schema_version": "1.0", "schema_version": "1.0", "canvas": {"width": 10, "height": 10}, "layers": []}',
    '{"schema_version": "1.0", "canvas": {"width": NaN, "height": 10}, "layers": []}',
    '{"schema_version": "1.0", "canvas": {"width": Infinity, "height": 10}, "layers": []}',
    '{"schema_version": "1.0", "canvas": {"width": -Infinity, "height": 10}, "layers": []}',
    "{" * 500 + "}" * 500,
])
def test_validator_rejects_malformed_json_strings(bad_json):
    with pytest.raises(VectorValidationError):
        validate_document(bad_json)


@pytest.mark.parametrize("unsafe_svg", [
    "",
    "not xml at all",
    "<g><circle cx='1' cy='1' r='1'/></g>",
    '<svg onload="x"><path d="M 0 0" /></svg>',
    '<svg><path ONCLICK="alert(1)" d="M 0 0" /></svg>',
    '<svg><script>alert(1)</script></svg>',
    '<svg><SCRIPT>alert(1)</SCRIPT></svg>',
    '<svg><foreignObject><div>hi</div></foreignObject></svg>',
    '<svg><iframe src="https://example.invalid"></iframe></svg>',
    '<svg><style>@import "https://example.invalid/x.css";</style></svg>',
    '<svg><image href="https://example.invalid/x.png" /></svg>',
    '<svg xmlns:xlink="http://www.w3.org/1999/xlink"><use xlink:href="//evil.invalid/x.svg#a"/></svg>',
    '<svg><a href="javascript:alert(1)"><circle cx="5" cy="5" r="5"/></a></svg>',
    '<svg><animate attributeName="x" from="0" to="10"/></svg>',
    '<svg><path d="M 0 0" fill="url(https://example.invalid/g.svg#grad)" /></svg>',
    '<svg><path d="M 0 0" style="fill: url(https://example.invalid/x)" /></svg>',
    '<svg><path d="M 0 0" style="fi/*x*/ll: java&#x09;script:alert(1)" /></svg>',
    '<svg><path d="M 0 0" href="data:image/svg+xml;base64,AAAA" /></svg>',
    '<svg><path d="M 0 0" href="file:///etc/passwd" /></svg>',
    '<!DOCTYPE svg [<!ENTITY x "y">]><svg>&x;</svg>',
    '<?xml-stylesheet type="text/xsl" href="https://example.invalid/x.xsl"?><svg/>',
    '<svg><circle id="dup" cx="5" cy="5" r="2"/><circle id="dup" cx="9" cy="9" r="2"/></svg>',
])
def test_svg_sanitization_rejects_unsafe_svg(unsafe_svg):
    with pytest.raises(VectorValidationError):
        sanitize_svg(unsafe_svg)


def test_svg_sanitization_preserves_safe_svg_and_local_url_refs():
    safe = '<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="grad1"><stop offset="0%"/></linearGradient></defs><g data-layer-name="Layer data: overview"><rect x="0" y="0" width="10" height="10" fill="url(#grad1)"/></g></svg>'
    cleaned = sanitize_svg(safe)
    assert 'fill="url(#grad1)"' in cleaned
    assert "ns0:" not in cleaned


# ---------------------------------------------------------------------------
# Optimizer preservation
# ---------------------------------------------------------------------------

def test_optimizer_removes_redundant_lines_and_rounds_coordinates():
    value = document()
    original = deepcopy(value)
    value["layers"][0]["shapes"][1]["commands"] = [
        {"cmd": "M", "x": 0.00001, "y": 0},
        {"cmd": "L", "x": 10.00001, "y": 0},
        {"cmd": "L", "x": 20.00001, "y": 0},
        {"cmd": "L", "x": 20.00001, "y": 0},
    ]
    optimized = optimize_document(value, precision=2)
    commands = optimized["layers"][0]["shapes"][1]["commands"]
    assert commands == [{"cmd": "M", "x": 0, "y": 0}, {"cmd": "L", "x": 20, "y": 0}]
    assert validate_document(optimized)
    assert value["layers"][0]["shapes"][1]["commands"][0]["x"] == 0.00001
    assert original["layers"][0]["shapes"][0] == document()["layers"][0]["shapes"][0]


def test_optimizer_preserves_foldbacks_curves_dots_and_tiny_positive_dimensions():
    value = full_shapes_document()
    # Add tiny positive circle radius that would round to 0 at precision=2.
    value["layers"][0]["shapes"].append({
        "id": "tiny",
        "type": "circle",
        "cx": 5.004,
        "cy": 5.004,
        "r": 0.001,
        "fill": "#000",
        "stroke": "none",
        "stroke_width": 0,
    })
    # Add foldback straight line (MUST NOT collapse).
    value["layers"][0]["shapes"].append({
        "id": "spike",
        "type": "path",
        "fill": "none",
        "stroke": "#000",
        "stroke_width": 1,
        "commands": [
            {"cmd": "M", "x": 0, "y": 0},
            {"cmd": "L", "x": 10, "y": 0},
            {"cmd": "L", "x": 5, "y": 0},
        ],
    })
    # Add lone degenerate dot (MUST NOT collapse to bare M).
    value["layers"][0]["shapes"].append({
        "id": "dot",
        "type": "path",
        "fill": "none",
        "stroke": "#000",
        "stroke_width": 2,
        "commands": [
            {"cmd": "M", "x": 7, "y": 7},
            {"cmd": "L", "x": 7, "y": 7},
        ],
    })
    # Add closed path with redundant closing L == M before Z.
    value["layers"][0]["shapes"].append({
        "id": "closed",
        "type": "path",
        "fill": "#fff",
        "stroke": "#000",
        "stroke_width": 1,
        "commands": [
            {"cmd": "M", "x": 0, "y": 0},
            {"cmd": "L", "x": 10, "y": 0},
            {"cmd": "L", "x": 10, "y": 10},
            {"cmd": "L", "x": 0, "y": 0},
            {"cmd": "Z"},
        ],
    })
    # Add polygon with consecutive duplicate and closing duplicate.
    value["layers"][0]["shapes"][3]["points"] = [
        {"x": 120, "y": 120},
        {"x": 120, "y": 120},
        {"x": 180, "y": 120},
        {"x": 150, "y": 180},
        {"x": 120, "y": 120},
    ]

    optimized = optimize_document(value, precision=2)
    by_id = {shape["id"]: shape for shape in optimized["layers"][0]["shapes"]}

    # Curves remain intact.
    assert [c["cmd"] for c in by_id["path1"]["commands"]] == ["M", "L", "Q", "C", "Z"]
    # Tiny positive radius was NOT collapsed to 0.
    assert by_id["tiny"]["r"] == 0.001
    # Foldback spike preserved.
    assert by_id["spike"]["commands"] == [
        {"cmd": "M", "x": 0, "y": 0},
        {"cmd": "L", "x": 10, "y": 0},
        {"cmd": "L", "x": 5, "y": 0},
    ]
    # Lone dot preserved.
    assert by_id["dot"]["commands"] == [
        {"cmd": "M", "x": 7, "y": 7},
        {"cmd": "L", "x": 7, "y": 7},
    ]
    # Redundant closing L before Z removed.
    assert by_id["closed"]["commands"] == [
        {"cmd": "M", "x": 0, "y": 0},
        {"cmd": "L", "x": 10, "y": 0},
        {"cmd": "L", "x": 10, "y": 10},
        {"cmd": "Z"},
    ]
    # Polygon duplicates removed while preserving the triangle.
    assert by_id["p1"]["points"] == [
        {"x": 120, "y": 120},
        {"x": 180, "y": 120},
        {"x": 150, "y": 180},
    ]
    assert validate_document(optimized)
    ET.fromstring(document_to_svg(optimized))


@pytest.mark.parametrize("bad_precision", [-1, 11, True, 2.5])
def test_optimizer_rejects_invalid_precision(bad_precision):
    with pytest.raises(ValueError):
        optimize_document(document(), precision=bad_precision)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Renderer (CairoSVG missing / failing / mocked)
# ---------------------------------------------------------------------------

def test_renderer_handles_missing_cairosvg_without_fake_preview(monkeypatch):
    monkeypatch.setattr(renderer_module, "cairosvg", None)
    assert is_cairosvg_available() is False
    svg = document_to_svg(document())
    with pytest.raises(PreviewUnavailableError):
        render_preview(svg)
    # Security validation still runs before CairoSVG check.
    with pytest.raises(VectorValidationError):
        render_preview('<svg onload="alert(1)"/>')


def test_renderer_handles_failing_and_corrupt_cairosvg(monkeypatch):
    def boom(**kwargs):
        raise OSError("libcairo failed")

    monkeypatch.setattr(renderer_module, "cairosvg", SimpleNamespace(svg2png=boom))
    assert is_cairosvg_available() is True
    with pytest.raises(PreviewUnavailableError):
        render_preview(document_to_svg(document()))

    monkeypatch.setattr(renderer_module, "cairosvg", SimpleNamespace(svg2png=lambda **kwargs: b"not-a-png"))
    with pytest.raises(PreviewUnavailableError):
        render_preview(document_to_svg(document()))


def test_renderer_returns_real_png_from_cairosvg_after_svg_generation(monkeypatch):
    captured = {}
    fake_png = PNG_SIGNATURE + b"test-payload"

    def fake_svg2png(*, bytestring, scale):
        captured["svg"] = bytestring.decode("utf-8")
        captured["scale"] = scale
        return fake_png

    monkeypatch.setattr(renderer_module, "cairosvg", SimpleNamespace(svg2png=fake_svg2png))
    png = render_document_preview(document(), scale=2.0)
    assert png == fake_png
    assert captured["scale"] == 2.0
    assert f'xmlns="{SVG_NS}"' in captured["svg"]
    assert "<path" in captured["svg"]


@pytest.mark.parametrize("bad_scale", [0, -1, 9, float("nan"), float("inf"), True])
def test_renderer_rejects_invalid_scale(bad_scale):
    with pytest.raises(ValueError):
        render_preview(document_to_svg(document()), scale=bad_scale)
