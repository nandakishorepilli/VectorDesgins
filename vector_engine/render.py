"""Render the internal vector document into safe, editable SVG."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from model.schema import Circle, Polygon, VectorDocument
from utils.validation import validate_svg


def render_svg(document: VectorDocument) -> str:
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(document.width), height=str(document.height), viewBox=f"0 0 {document.width} {document.height}", role="img", **{"data-vectormind-source": document.source})
    ET.SubElement(root, "title").text = document.title
    for index, primitive in enumerate(document.primitives):
        attrs = {"data-vectormind-id": f"shape-{index}", "data-vectormind-name": primitive.name}
        if isinstance(primitive, Polygon):
            attrs.update({"points": " ".join(f"{x:g},{y:g}" for x, y in primitive.points), "fill": primitive.fill, "stroke": primitive.stroke, "stroke-width": f"{primitive.stroke_width:g}"})
            ET.SubElement(root, "polygon", **attrs)
        elif isinstance(primitive, Circle):
            attrs.update({"cx": f"{primitive.cx:g}", "cy": f"{primitive.cy:g}", "r": f"{primitive.r:g}", "fill": primitive.fill})
            ET.SubElement(root, "circle", **attrs)
    svg = ET.tostring(root, encoding="unicode")
    validate_svg(svg)
    return svg
