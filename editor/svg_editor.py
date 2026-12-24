from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from utils.validation import validate_svg
from vector_engine.validator import sanitize_svg


def editable_elements(svg: str) -> list[dict]:
    root = validate_svg(svg)
    elements = []
    index = 0
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in {"path", "rect", "circle", "ellipse", "polygon", "polyline"}:
            elements.append({"index": index, "tag": tag, "fill": elem.get("fill", "none"), "stroke": elem.get("stroke", "none"), "stroke_width": elem.get("stroke-width", "0"), "visible": elem.get("display", "") != "none", "geometry": {key: value for key, value in elem.attrib.items() if key in {"d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"}}})
            index += 1
    return elements


def edit_svg(svg: str, edits: dict[int, dict], background: str | None = None) -> str:
    root = validate_svg(svg)
    drawables = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] in {"path", "rect", "circle", "ellipse", "polygon", "polyline"}]
    for index, change in edits.items():
        if 0 <= index < len(drawables):
            node = drawables[index]
            for key in ("fill", "stroke", "stroke-width", "d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"):
                if key in change: node.set(key, str(change[key]))
            if "visible" in change: node.set("display", "inline" if change["visible"] else "none")
    if background:
        bg = ET.Element("{http://www.w3.org/2000/svg}rect", x="0", y="0", width="100%", height="100%", fill=background, **{"data-vectormind-background": "true"})
        root.insert(0, bg)
    return sanitize_svg(ET.tostring(root, encoding="unicode"))


def editable_layers(svg: str) -> list[dict]:
    root = validate_svg(svg)
    return [{"index": index, "name": node.get("data-layer-name", node.get("id", f"Layer {index + 1}")), "visible": node.get("display") != "none"} for index, node in enumerate(root.iter()) if node.tag.rsplit("}", 1)[-1] == "g"]


def edit_layers(svg: str, visibility: dict[int, bool]) -> str:
    root = validate_svg(svg); layers = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "g"]
    for index, visible in visibility.items():
        if 0 <= index < len(layers): layers[index].set("display", "inline" if visible else "none")
    return sanitize_svg(ET.tostring(root, encoding="unicode"))
