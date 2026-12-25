"""Bounded, deterministic post-SVG repair engine (fixed-schema allowlist).

Never executes free-form SVG XML regeneration. Every candidate repair is
validated via ``utils.validation.validate_svg`` and
``vector_engine.validator.sanitize_svg`` before replacing the original SVG;
invalid or degraded candidates automatically roll back to the unmodified input.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from math import hypot, isfinite
import re
from typing import Any
import xml.etree.ElementTree as ET

from utils.validation import ValidationError, validate_svg
from vector_engine.validator import SVG_NS, VectorValidationError, sanitize_svg

ET.register_namespace("", SVG_NS)

ALLOWED_ACTIONS = frozenset({"stroke_bleed", "close_subpaths", "promote_ink_order"})
MAX_REPAIR_STEPS = 3
MAX_STROKE_BLEED_PX = 2.5
MAX_CLOSE_TOLERANCE = 1.5
MAX_INK_LUMA_THRESHOLD = 180.0
DEFAULT_STROKE_BLEED_PX = 0.6
DEFAULT_CLOSE_TOLERANCE = 1.0
DEFAULT_INK_LUMA_THRESHOLD = 95.0

_DRAWABLE_TAGS = frozenset({"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"})
_TOKEN_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _local_tag(elem: ET.Element) -> str:
    return elem.tag.rsplit("}", 1)[-1].lower()


def _parse_hex_luma(color: str | None) -> float | None:
    if not color:
        return None
    raw = color.strip()
    match = _HEX_RE.fullmatch(raw)
    if not match:
        return None
    hex_part = match.group(1)
    if len(hex_part) == 3:
        hex_part = "".join(ch * 2 for ch in hex_part)
    r = int(hex_part[0:2], 16)
    g = int(hex_part[2:4], 16)
    b = int(hex_part[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _count_drawables(root: ET.Element) -> int:
    return sum(1 for node in root.iter() if _local_tag(node) in _DRAWABLE_TAGS)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(float(value))


def _normalize_operation(op: Any) -> dict[str, Any]:
    """Validate and normalize a single repair operation against the strict allowlist."""
    if not isinstance(op, dict):
        raise ValueError("Each repair operation must be a JSON object.")
    action = str(op.get("action") or "").strip().lower()
    if action not in ALLOWED_ACTIONS:
        raise ValueError(
            f"Unsupported repair action {action!r}. Allowed: {', '.join(sorted(ALLOWED_ACTIONS))}."
        )

    if action == "stroke_bleed":
        width_raw = op.get("width", DEFAULT_STROKE_BLEED_PX)
        if not _is_finite_number(width_raw):
            raise ValueError("stroke_bleed.width must be a finite number.")
        width = float(width_raw)
        if width <= 0.0 or width > MAX_STROKE_BLEED_PX:
            raise ValueError(
                f"stroke_bleed.width must be in (0, {MAX_STROKE_BLEED_PX}] (got {width})."
            )
        layer = op.get("layer")
        if layer is not None and not isinstance(layer, str):
            raise ValueError("stroke_bleed.layer must be a string when provided.")
        ids_raw = op.get("ids")
        ids: list[str] | None = None
        if ids_raw is not None:
            if not isinstance(ids_raw, list) or not all(isinstance(x, str) and x.strip() for x in ids_raw):
                raise ValueError("stroke_bleed.ids must be a list of non-empty element IDs.")
            ids = [x.strip() for x in ids_raw]
        return {
            "action": "stroke_bleed",
            "width": round(width, 3),
            "layer": layer.strip() if isinstance(layer, str) and layer.strip() else None,
            "ids": ids,
        }

    if action == "close_subpaths":
        tol_raw = op.get("tolerance", DEFAULT_CLOSE_TOLERANCE)
        if not _is_finite_number(tol_raw):
            raise ValueError("close_subpaths.tolerance must be a finite number.")
        tolerance = float(tol_raw)
        if tolerance <= 0.0 or tolerance > MAX_CLOSE_TOLERANCE:
            raise ValueError(
                f"close_subpaths.tolerance must be in (0, {MAX_CLOSE_TOLERANCE}] (got {tolerance})."
            )
        return {
            "action": "close_subpaths",
            "tolerance": round(tolerance, 4),
        }

    # action == "promote_ink_order"
    luma_raw = op.get("luma_threshold", DEFAULT_INK_LUMA_THRESHOLD)
    if not _is_finite_number(luma_raw):
        raise ValueError("promote_ink_order.luma_threshold must be a finite number.")
    luma = float(luma_raw)
    if luma <= 0.0 or luma > MAX_INK_LUMA_THRESHOLD:
        raise ValueError(
            f"promote_ink_order.luma_threshold must be in (0, {MAX_INK_LUMA_THRESHOLD}] (got {luma})."
        )
    return {
        "action": "promote_ink_order",
        "luma_threshold": round(luma, 2),
    }


def validate_repair_plan(plan: Any) -> list[dict[str, Any]]:
    """Validate a repair plan dict and return normalized operations (max ``MAX_REPAIR_STEPS``)."""
    if not isinstance(plan, dict):
        raise ValueError("Repair plan must be a JSON object.")
    ops = plan.get("operations")
    if not isinstance(ops, list):
        raise ValueError("Repair plan must contain an 'operations' list.")
    if len(ops) > MAX_REPAIR_STEPS:
        raise ValueError(f"Repair plan exceeds maximum of {MAX_REPAIR_STEPS} steps (got {len(ops)}).")
    return [_normalize_operation(op) for op in ops]


def _apply_stroke_bleed(root: ET.Element, op: dict[str, Any]) -> int:
    width = float(op["width"])
    target_layer = op["layer"].lower() if op["layer"] else None
    target_ids = set(op["ids"]) if op["ids"] is not None else None
    changed = 0

    def walk(node: ET.Element, current_layer: str) -> None:
        nonlocal changed
        tag = _local_tag(node)
        next_layer = (node.get("id") or current_layer).lower() if tag == "g" else current_layer
        if tag in _DRAWABLE_TAGS:
            elem_id = (node.get("id") or "").strip()
            fill = (node.get("fill") or "").strip()
            stroke = (node.get("stroke") or "").strip().lower()
            is_bg = next_layer == "background"
            if target_ids is not None:
                if elem_id not in target_ids:
                    return
            elif target_layer is not None:
                if next_layer != target_layer:
                    return
            elif is_bg:
                return

            if _HEX_RE.fullmatch(fill) and stroke in ("", "none", fill.lower()):
                try:
                    existing_sw = float(node.get("stroke-width") or 0.0)
                except ValueError:
                    existing_sw = 0.0
                if stroke in ("", "none") or existing_sw < width:
                    node.set("stroke", fill)
                    node.set("stroke-width", f"{width:g}")
                    node.set("stroke-linejoin", "round")
                    node.set("stroke-linecap", "round")
                    if stroke in ("", "none") and not node.get("paint-order"):
                        node.set("paint-order", "stroke fill")
                    changed += 1
            return

        for child in node:
            walk(child, next_layer)

    walk(root, "")
    return changed


def _close_open_subpaths_in_d(d: str, tolerance: float) -> tuple[str, int]:
    tokens = _TOKEN_RE.findall(d or "")
    if not tokens:
        return d, 0
    out_parts: list[str] = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    in_open_subpath = False
    cmd = ""
    idx = 0
    closed_count = 0

    def has_nums(count: int) -> bool:
        if idx + count > len(tokens):
            return False
        for offset in range(count):
            tok = tokens[idx + offset]
            if len(tok) == 1 and tok.isalpha():
                return False
        return True

    def take_float() -> tuple[str, float]:
        nonlocal idx
        raw = tokens[idx]
        idx += 1
        return raw, float(raw)

    def maybe_close_before_next_move() -> None:
        nonlocal in_open_subpath, closed_count
        if in_open_subpath:
            dist = hypot(cur[0] - start[0], cur[1] - start[1])
            if 0.0 < dist <= tolerance:
                out_parts.append("Z")
                closed_count += 1
        in_open_subpath = False

    while idx < len(tokens):
        tok = tokens[idx]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            idx += 1
        elif not cmd:
            return d, 0

        if cmd in ("M", "m"):
            if not has_nums(2):
                return d, 0
            maybe_close_before_next_move()
            rx, x = take_float()
            ry, y = take_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "m" else (x, y)
            start = cur
            in_open_subpath = True
            out_parts.append(f"{cmd} {rx} {ry}")
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            if not has_nums(2):
                return d, 0
            rx, x = take_float()
            ry, y = take_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "l" else (x, y)
            out_parts.append(f"{cmd} {rx} {ry}")
        elif cmd in ("H", "h"):
            if not has_nums(1):
                return d, 0
            rx, x = take_float()
            cur = (cur[0] + x, cur[1]) if cmd == "h" else (x, cur[1])
            out_parts.append(f"{cmd} {rx}")
        elif cmd in ("V", "v"):
            if not has_nums(1):
                return d, 0
            ry, y = take_float()
            cur = (cur[0], cur[1] + y) if cmd == "v" else (cur[0], y)
            out_parts.append(f"{cmd} {ry}")
        elif cmd in ("C", "c"):
            if not has_nums(6):
                return d, 0
            pairs = [take_float() for _ in range(6)]
            x, y = pairs[4][1], pairs[5][1]
            cur = (cur[0] + x, cur[1] + y) if cmd == "c" else (x, y)
            out_parts.append(f"{cmd} " + " ".join(p[0] for p in pairs))
        elif cmd in ("Q", "q"):
            if not has_nums(4):
                return d, 0
            pairs = [take_float() for _ in range(4)]
            x, y = pairs[2][1], pairs[3][1]
            cur = (cur[0] + x, cur[1] + y) if cmd == "q" else (x, y)
            out_parts.append(f"{cmd} " + " ".join(p[0] for p in pairs))
        elif cmd in ("S", "s"):
            if not has_nums(4):
                return d, 0
            pairs = [take_float() for _ in range(4)]
            x, y = pairs[2][1], pairs[3][1]
            cur = (cur[0] + x, cur[1] + y) if cmd == "s" else (x, y)
            out_parts.append(f"{cmd} " + " ".join(p[0] for p in pairs))
        elif cmd in ("T", "t"):
            if not has_nums(2):
                return d, 0
            rx, x = take_float()
            ry, y = take_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "t" else (x, y)
            out_parts.append(f"{cmd} {rx} {ry}")
        elif cmd in ("A", "a"):
            if not has_nums(7):
                return d, 0
            pairs = [take_float() for _ in range(7)]
            x, y = pairs[5][1], pairs[6][1]
            cur = (cur[0] + x, cur[1] + y) if cmd == "a" else (x, y)
            out_parts.append(f"{cmd} " + " ".join(p[0] for p in pairs))
        elif cmd in ("Z", "z"):
            out_parts.append(cmd)
            cur = start
            in_open_subpath = False
            cmd = ""
        else:
            return d, 0

    maybe_close_before_next_move()
    if closed_count == 0:
        return d, 0
    return " ".join(out_parts), closed_count


def _apply_close_subpaths(root: ET.Element, op: dict[str, Any]) -> int:
    tolerance = float(op["tolerance"])
    changed = 0
    for elem in root.iter():
        if _local_tag(elem) != "path":
            continue
        d = elem.get("d", "")
        if not d:
            continue
        new_d, closed_n = _close_open_subpaths_in_d(d, tolerance)
        if closed_n > 0:
            elem.set("d", new_d)
            changed += closed_n
    return changed


_CANONICAL_LAYER_RANK: dict[str, int] = {
    "background": 0,
    "fills": 1,
    "shading": 2,
    "strokes": 3,
    "micro-details": 4,
}
_PROTECTED_LAYER_ORDER_IDS = frozenset({"background", "strokes", "micro-details"})
_MAX_STRIPE_ENERGY_INCREASE_RATIO = 0.02
_MAX_BG_ARTIFACT_INCREASE_RATIO = 0.005
_MAX_OUTSIDE_COMPONENT_AREA_RATIO = 0.002


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = (root.get("viewBox") or "").strip()
    if vb:
        parts = re.split(r"[\s,]+", vb)
        if len(parts) == 4:
            try:
                x, y, w, h = (float(p) for p in parts)
                if w > 0 and h > 0 and all(isfinite(v) for v in (x, y, w, h)):
                    return (x, y, w, h)
            except ValueError:
                pass
    try:
        w = float((root.get("width") or "0").replace("px", ""))
        h = float((root.get("height") or "0").replace("px", ""))
        if w > 0 and h > 0 and isfinite(w) and isfinite(h):
            return (0.0, 0.0, w, h)
    except ValueError:
        pass
    return (0.0, 0.0, 100.0, 100.0)


def _element_bbox(elem: ET.Element) -> tuple[float, float, float, float] | None:
    """Compute an approximate axis-aligned bounding box ``(x0, y0, x1, y1)`` for a drawable SVG element."""
    tag = _local_tag(elem)
    xs: list[float] = []
    ys: list[float] = []

    if tag == "rect":
        try:
            x = float(elem.get("x") or 0.0)
            y = float(elem.get("y") or 0.0)
            w = float(elem.get("width") or 0.0)
            h = float(elem.get("height") or 0.0)
            if w > 0 and h > 0:
                return (x, y, x + w, y + h)
        except ValueError:
            return None
        return None
    if tag == "circle":
        try:
            cx, cy, r = float(elem.get("cx") or 0.0), float(elem.get("cy") or 0.0), float(elem.get("r") or 0.0)
            return (cx - r, cy - r, cx + r, cy + r)
        except ValueError:
            return None
    if tag == "ellipse":
        try:
            cx, cy = float(elem.get("cx") or 0.0), float(elem.get("cy") or 0.0)
            rx, ry = float(elem.get("rx") or 0.0), float(elem.get("ry") or 0.0)
            return (cx - rx, cy - ry, cx + rx, cy + ry)
        except ValueError:
            return None
    if tag == "line":
        try:
            x1, y1 = float(elem.get("x1") or 0.0), float(elem.get("y1") or 0.0)
            x2, y2 = float(elem.get("x2") or 0.0), float(elem.get("y2") or 0.0)
            return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        except ValueError:
            return None
    if tag in ("polygon", "polyline"):
        nums = [float(t) for t in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", elem.get("points") or "")]
        if len(nums) >= 2:
            xs = nums[0::2]
            ys = nums[1::2]
            return (min(xs), min(ys), max(xs), max(ys))
        return None
    if tag == "path":
        d = elem.get("d") or ""
        tokens = _TOKEN_RE.findall(d)
        if not tokens:
            return None
        cur = (0.0, 0.0)
        start = (0.0, 0.0)
        cmd = ""
        idx = 0

        def take() -> float:
            nonlocal idx
            val = float(tokens[idx])
            idx += 1
            return val

        def has_n(n: int) -> bool:
            return idx + n <= len(tokens) and all(not (len(tokens[idx + o]) == 1 and tokens[idx + o].isalpha()) for o in range(n))

        while idx < len(tokens):
            tok = tokens[idx]
            if len(tok) == 1 and tok.isalpha():
                cmd = tok
                idx += 1
            elif not cmd:
                break
            if cmd in ("M", "m") and has_n(2):
                x, y = take(), take()
                cur = (cur[0] + x, cur[1] + y) if cmd == "m" else (x, y)
                start = cur
                xs.append(cur[0])
                ys.append(cur[1])
                cmd = "l" if cmd == "m" else "L"
            elif cmd in ("L", "l", "T", "t") and has_n(2):
                x, y = take(), take()
                cur = (cur[0] + x, cur[1] + y) if cmd.islower() else (x, y)
                xs.append(cur[0])
                ys.append(cur[1])
            elif cmd in ("H", "h") and has_n(1):
                x = take()
                cur = (cur[0] + x, cur[1]) if cmd == "h" else (x, cur[1])
                xs.append(cur[0])
                ys.append(cur[1])
            elif cmd in ("V", "v") and has_n(1):
                y = take()
                cur = (cur[0], cur[1] + y) if cmd == "v" else (cur[0], y)
                xs.append(cur[0])
                ys.append(cur[1])
            elif cmd in ("C", "c") and has_n(6):
                vals = [take() for _ in range(6)]
                base_x, base_y = (cur[0], cur[1]) if cmd == "c" else (0.0, 0.0)
                for ox, oy in ((0, 1), (2, 3), (4, 5)):
                    xs.append(base_x + vals[ox])
                    ys.append(base_y + vals[oy])
                cur = (base_x + vals[4], base_y + vals[5])
            elif cmd in ("Q", "q", "S", "s") and has_n(4):
                vals = [take() for _ in range(4)]
                base_x, base_y = (cur[0], cur[1]) if cmd.islower() else (0.0, 0.0)
                for ox, oy in ((0, 1), (2, 3)):
                    xs.append(base_x + vals[ox])
                    ys.append(base_y + vals[oy])
                cur = (base_x + vals[2], base_y + vals[3])
            elif cmd in ("A", "a") and has_n(7):
                vals = [take() for _ in range(7)]
                base_x, base_y = (cur[0], cur[1]) if cmd == "a" else (0.0, 0.0)
                cur = (base_x + vals[5], base_y + vals[6])
                xs.append(cur[0])
                ys.append(cur[1])
            elif cmd in ("Z", "z"):
                cur = start
                cmd = ""
            else:
                break
        if xs and ys:
            return (min(xs), min(ys), max(xs), max(ys))
    return None


def _compute_svg_bbox(root: ET.Element) -> tuple[float, float, float, float] | None:
    """Compute union bounding box across all visible drawable elements (excluding background)."""
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    found = False

    def walk(node: ET.Element, in_bg: bool) -> None:
        nonlocal min_x, min_y, max_x, max_y, found
        tag = _local_tag(node)
        if (node.get("display") or "").strip().lower() == "none":
            return
        gid = (node.get("id") or "").strip().lower()
        next_bg = in_bg or (tag == "g" and gid == "background")
        if tag in _DRAWABLE_TAGS and not next_bg:
            bb = _element_bbox(node)
            if bb is not None:
                min_x = min(min_x, bb[0])
                min_y = min(min_y, bb[1])
                max_x = max(max_x, bb[2])
                max_y = max(max_y, bb[3])
                found = True
            return
        for child in node:
            walk(child, next_bg)

    walk(root, False)
    if not found:
        return None
    return (round(min_x, 2), round(min_y, 2), round(max_x, 2), round(max_y, 2))


def _canonical_node_tuple(node: ET.Element) -> tuple[Any, ...]:
    tag = _local_tag(node)
    attrs = tuple(
        sorted(
            (k.rsplit("}", 1)[-1], v.strip())
            for k, v in node.attrib.items()
            if not k.rsplit("}", 1)[-1].lower().startswith("data-vectormind-repair")
        )
    )
    children = tuple(_canonical_node_tuple(c) for c in node)
    text = (node.text or "").strip()
    return (tag, attrs, text, children)


def svg_content_hash(svg_content: str) -> str:
    """Return a deterministic content hash of the rendered SVG structure and styling.

    Normalizes XML whitespace and attribute ordering so no-op/formatting-only
    rewrites produce the exact same hash.
    """
    if not isinstance(svg_content, str) or not svg_content.strip():
        return hashlib.sha256(b"").hexdigest()
    try:
        root = ET.fromstring(svg_content)
        payload = repr(_canonical_node_tuple(root)).encode("utf-8")
    except ET.ParseError:
        payload = svg_content.strip().encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize_svg_diff(before_svg: str, after_svg: str) -> dict[str, Any]:
    """Compute a concise structural, color, order, and bounding-box diff between two SVGs."""
    result: dict[str, Any] = {
        "paths_before": 0,
        "paths_after": 0,
        "paths_added": 0,
        "paths_removed": 0,
        "colors_changed": 0,
        "order_changed": False,
        "bbox_before": None,
        "bbox_after": None,
        "bbox_delta": None,
        "content_changed": svg_content_hash(before_svg) != svg_content_hash(after_svg),
        "summary_text": "No visual changes detected.",
    }
    try:
        root_b = ET.fromstring(before_svg)
        root_a = ET.fromstring(after_svg)
    except ET.ParseError:
        result["summary_text"] = "SVG structure changed (unable to parse diff)."
        return result

    def collect_drawables(root: ET.Element) -> list[tuple[str, str, str, str, str]]:
        items: list[tuple[str, str, str, str, str]] = []
        for node in root.iter():
            tag = _local_tag(node)
            if tag in _DRAWABLE_TAGS:
                eid = (node.get("id") or "").strip()
                fill = (node.get("fill") or "").strip().lower()
                stroke = (node.get("stroke") or "").strip().lower()
                d_sig = (node.get("d") or node.get("points") or "").strip()
                items.append((eid, tag, fill, stroke, d_sig))
        return items

    items_b = collect_drawables(root_b)
    items_a = collect_drawables(root_a)
    result["paths_before"] = len(items_b)
    result["paths_after"] = len(items_a)

    map_b = {item[0]: item for item in items_b if item[0]}
    map_a = {item[0]: item for item in items_a if item[0]}
    if map_b or map_a:
        ids_b = set(map_b)
        ids_a = set(map_a)
        result["paths_added"] = len(ids_a - ids_b)
        result["paths_removed"] = len(ids_b - ids_a)
        common_ids = ids_a & ids_b
        result["colors_changed"] = sum(
            1 for cid in common_ids if (map_b[cid][2], map_b[cid][3]) != (map_a[cid][2], map_a[cid][3])
        )
        seq_b = [item[0] for item in items_b if item[0] in common_ids]
        seq_a = [item[0] for item in items_a if item[0] in common_ids]
        result["order_changed"] = seq_b != seq_a
    else:
        delta = len(items_a) - len(items_b)
        result["paths_added"] = max(0, delta)
        result["paths_removed"] = max(0, -delta)
        result["order_changed"] = items_b != items_a

    bb_b = _compute_svg_bbox(root_b)
    bb_a = _compute_svg_bbox(root_a)
    result["bbox_before"] = bb_b
    result["bbox_after"] = bb_a
    if bb_b is not None and bb_a is not None:
        bw_b, bh_b = bb_b[2] - bb_b[0], bb_b[3] - bb_b[1]
        bw_a, bh_a = bb_a[2] - bb_a[0], bb_a[3] - bb_a[1]
        result["bbox_delta"] = (
            round(bb_a[0] - bb_b[0], 2),
            round(bb_a[1] - bb_b[1], 2),
            round(bw_a - bw_b, 2),
            round(bh_a - bh_b, 2),
        )

    parts: list[str] = []
    if result["paths_added"] or result["paths_removed"]:
        parts.append(f"+{result['paths_added']}/-{result['paths_removed']} paths")
    if result["colors_changed"]:
        parts.append(f"{result['colors_changed']} color edits")
    if result["order_changed"]:
        parts.append("layer/draw order updated")
    if result["bbox_delta"] is not None:
        dx, dy, dw, dh = result["bbox_delta"]
        if any(abs(v) > 0.01 for v in (dx, dy, dw, dh)):
            parts.append(f"bbox delta dx={dx:+.1f}, dy={dy:+.1f}, dw={dw:+.1f}, dh={dh:+.1f}")
        else:
            parts.append("bbox unchanged")
    if not parts:
        result["summary_text"] = "Geometry/style attributes updated." if result["content_changed"] else "No visual changes detected."
    else:
        result["summary_text"] = " · ".join(parts)
    return result


def _render_svg_rgb_for_guard(svg_content: str, target_max_dim: int = 256) -> Any:
    """Best-effort rasterization to an HxWx3 uint8 RGB numpy array for artifact guarding."""
    try:
        import numpy as np
        from PIL import Image
        from export_utils import pdf_to_png_bytes, svg_to_pdf_bytes
    except ImportError:
        return None
    try:
        root = ET.fromstring(svg_content)
        _, _, vw, vh = _parse_viewbox(root)
        scale = max(0.1, min(1.0, float(target_max_dim) / max(1.0, max(vw, vh))))
        pdf = svg_to_pdf_bytes(svg_content)
        png = pdf_to_png_bytes(pdf, scale=scale)
        return np.asarray(Image.open(BytesIO(png)).convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _evaluate_repair_artifacts(
    original_svg: str,
    candidate_svg: str,
    original_root: ET.Element,
    candidate_root: ET.Element,
) -> tuple[bool, str, dict[str, Any]]:
    """Reject repairs that increase background/stripe artifacts or add out-of-bounds blobs."""
    metrics: dict[str, Any] = {
        "checked_raster": False,
        "stripe_energy_before": 0.0,
        "stripe_energy_after": 0.0,
        "extreme_bg_before": 0.0,
        "extreme_bg_after": 0.0,
        "outside_component_area_ratio": 0.0,
    }
    orig_rgb = _render_svg_rgb_for_guard(original_svg)
    cand_rgb = _render_svg_rgb_for_guard(candidate_svg)
    if orig_rgb is None or cand_rgb is None or orig_rgb.shape != cand_rgb.shape:
        return True, "", metrics

    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        return True, "", metrics

    metrics["checked_raster"] = True
    h, w, _ = orig_rgb.shape
    total_px = float(max(1, h * w))

    # Measure vertical stripe energy (adjacent-column mean absolute luminance gradient).
    luma_b = (0.299 * orig_rgb[:, :, 0] + 0.587 * orig_rgb[:, :, 1] + 0.114 * orig_rgb[:, :, 2])
    luma_a = (0.299 * cand_rgb[:, :, 0] + 0.587 * cand_rgb[:, :, 1] + 0.114 * cand_rgb[:, :, 2])
    stripe_b = float(np.mean(np.abs(np.diff(luma_b, axis=1)))) if w > 1 else 0.0
    stripe_a = float(np.mean(np.abs(np.diff(luma_a, axis=1)))) if w > 1 else 0.0
    metrics["stripe_energy_before"] = round(stripe_b, 4)
    metrics["stripe_energy_after"] = round(stripe_a, 4)

    # Measure extreme white/black background-like area (possible exposed canvas or black-bar takeover).
    bg_b = float(np.mean((luma_b >= 250.0) | (luma_b <= 5.0)))
    bg_a = float(np.mean((luma_a >= 250.0) | (luma_a <= 5.0)))
    metrics["extreme_bg_before"] = round(bg_b, 4)
    metrics["extreme_bg_after"] = round(bg_a, 4)

    if bg_a - bg_b > _MAX_BG_ARTIFACT_INCREASE_RATIO:
        return (
            False,
            f"Repair increased extreme white/black background artifact area ({bg_b:.3%} -> {bg_a:.3%}); rolled back.",
            metrics,
        )

    if stripe_b > 0.0 and (stripe_a - stripe_b) / max(1.0, stripe_b) > _MAX_STRIPE_ENERGY_INCREASE_RATIO and (stripe_a - stripe_b) > 0.5:
        return (
            False,
            f"Repair increased vertical stripe/edge artifact energy ({stripe_b:.2f} -> {stripe_a:.2f}); rolled back.",
            metrics,
        )

    # Check for large newly introduced non-source pixels outside the original subject bounds.
    vb_x, vb_y, vb_w, vb_h = _parse_viewbox(original_root)
    subj_bb = _compute_svg_bbox(original_root)
    if subj_bb is not None:
        pad = 2.0
        px0 = max(0, int(((subj_bb[0] - pad) - vb_x) / max(1.0, vb_w) * w))
        py0 = max(0, int(((subj_bb[1] - pad) - vb_y) / max(1.0, vb_h) * h))
        px1 = min(w, int(((subj_bb[2] + pad) - vb_x) / max(1.0, vb_w) * w) + 1)
        py1 = min(h, int(((subj_bb[3] + pad) - vb_y) / max(1.0, vb_h) * h) + 1)
        outside_mask = np.ones((h, w), dtype=bool)
        outside_mask[py0:py1, px0:px1] = False
        if np.any(outside_mask):
            diff = np.max(np.abs(cand_rgb.astype(np.int16) - orig_rgb.astype(np.int16)), axis=2)
            new_outside = outside_mask & (diff > 24)
            outside_ratio = float(np.count_nonzero(new_outside)) / total_px
            metrics["outside_component_area_ratio"] = round(outside_ratio, 5)
            if outside_ratio > _MAX_OUTSIDE_COMPONENT_AREA_RATIO:
                return (
                    False,
                    f"Repair introduced non-source pixels outside subject bounds ({outside_ratio:.3%}); rolled back.",
                    metrics,
                )

    return True, "", metrics


def _is_ink_element(elem: ET.Element, luma_threshold: float, *, max_dark_fill_area: float | None = None) -> bool:
    tag = _local_tag(elem)
    if tag == "g":
        gid = (elem.get("id") or "").strip().lower()
        return gid in ("strokes", "ink", "lineart", "outlines")
    if tag not in _DRAWABLE_TAGS:
        return False
    fill = (elem.get("fill") or "").strip().lower()
    stroke = (elem.get("stroke") or "").strip().lower()
    try:
        sw = float(elem.get("stroke-width") or 0.0)
    except ValueError:
        sw = 0.0
    stroke_luma = _parse_hex_luma(stroke)
    fill_luma = _parse_hex_luma(fill)
    if fill in ("", "none") and stroke_luma is not None and stroke_luma <= luma_threshold and sw > 0:
        return True
    if stroke_luma is not None and stroke_luma <= luma_threshold and sw > 0 and stroke != fill:
        return True
    if tag == "path" and fill_luma is not None and fill_luma <= luma_threshold and stroke in ("", "none"):
        # Guard against promoting large dark fills (e.g. background bars, hair masses,
        # silhouettes) on top of lighter foreground artwork.
        if max_dark_fill_area is not None:
            bb = _element_bbox(elem)
            if bb is not None:
                area = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                if area > max_dark_fill_area:
                    return False
        return True
    return False


def _is_fill_group_or_element(elem: ET.Element) -> bool:
    tag = _local_tag(elem)
    if tag == "g":
        gid = (elem.get("id") or "").strip().lower()
        return gid in ("fills", "shading")
    return tag in _DRAWABLE_TAGS


def _apply_promote_ink_order(root: ET.Element, op: dict[str, Any]) -> int:
    luma_threshold = float(op["luma_threshold"])
    _, _, vw, vh = _parse_viewbox(root)
    max_dark_fill_area = max(100.0, vw * vh * 0.04)
    moved = 0

    def reorder_container(container: ET.Element) -> None:
        nonlocal moved
        children = list(container)
        is_root = container is root
        if len(children) >= 2:
            if is_root and any(_local_tag(c) == "g" and (c.get("id") or "").strip().lower() in _CANONICAL_LAYER_RANK for c in children):
                # Preserve canonical VectorMind layer ordering:
                # background -> fills -> shading -> strokes -> micro-details.
                # Never bury micro-details (eye catchlights, highlights) under strokes!
                def _root_sort_key(child: ET.Element) -> int:
                    tag = _local_tag(child)
                    if tag in ("defs", "title", "desc"):
                        return -1
                    if tag == "g":
                        gid = (child.get("id") or "").strip().lower()
                        if gid in _CANONICAL_LAYER_RANK:
                            return _CANONICAL_LAYER_RANK[gid]
                    if _is_ink_element(child, luma_threshold, max_dark_fill_area=max_dark_fill_area):
                        return _CANONICAL_LAYER_RANK["strokes"]
                    return _CANONICAL_LAYER_RANK["fills"]

                reordered = sorted(children, key=_root_sort_key)
            else:
                # Stable partition: keep background first, fills/other next, dark ink last.
                background_items: list[ET.Element] = []
                fill_or_other: list[ET.Element] = []
                ink_items: list[ET.Element] = []
                for child in children:
                    cid = (child.get("id") or "").strip().lower()
                    if _local_tag(child) == "g" and cid == "background":
                        background_items.append(child)
                    elif _is_ink_element(child, luma_threshold, max_dark_fill_area=max_dark_fill_area):
                        ink_items.append(child)
                    elif _is_fill_group_or_element(child) or _local_tag(child) not in ("defs", "title", "desc"):
                        fill_or_other.append(child)
                    else:
                        background_items.append(child)
                reordered = background_items + fill_or_other + ink_items

            if reordered != children:
                for child in children:
                    container.remove(child)
                for child in reordered:
                    container.append(child)
                moved += sum(1 for a, b in zip(children, reordered) if a is not b)

        for child in container:
            if _local_tag(child) == "g":
                cid = (child.get("id") or "").strip().lower()
                # Preserve internal painter's z-order inside background, strokes
                # (hollow rings first, details on top), and micro-details (pupils
                # first, white catchlights on top).
                if cid not in _PROTECTED_LAYER_ORDER_IDS:
                    reorder_container(child)

    reorder_container(root)
    return moved


def apply_repair_plan(svg_content: str, plan: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Apply a bounded, allowlisted repair plan to ``svg_content``.

    Returns ``(result_svg, report)``. If validation fails or the repair degrades
    structure, ``result_svg`` is the exact unmodified ``svg_content`` and
    ``report["rolled_back"]`` is ``True`` with ``report["reason"]`` explaining why.
    """
    report: dict[str, Any] = {
        "applied": False,
        "kept": False,
        "rolled_back": False,
        "reason": "",
        "operations_applied": [],
        "changes_count": 0,
        "original_elements": 0,
        "repaired_elements": 0,
    }

    if not isinstance(svg_content, str) or not svg_content.strip():
        report["rolled_back"] = True
        report["reason"] = "Input SVG content must be a non-empty string."
        return svg_content, report

    # Validate original input first.
    try:
        validate_svg(svg_content)
        sanitize_svg(svg_content)
        root = ET.fromstring(svg_content)
    except (ValidationError, VectorValidationError, ET.ParseError, ValueError) as exc:
        report["rolled_back"] = True
        report["reason"] = f"Original SVG failed validation: {exc}"
        return svg_content, report

    original_count = _count_drawables(root)
    report["original_elements"] = original_count
    report["repaired_elements"] = original_count

    # Validate repair plan against strict allowlist.
    try:
        operations = validate_repair_plan(plan)
    except ValueError as exc:
        report["rolled_back"] = True
        report["reason"] = f"Invalid repair plan: {exc}"
        return svg_content, report

    if not operations:
        report["reason"] = "Empty repair plan; no changes applied."
        return svg_content, report

    total_changes = 0
    applied_ops: list[str] = []
    for op in operations:
        action = op["action"]
        if action == "stroke_bleed":
            changed = _apply_stroke_bleed(root, op)
        elif action == "close_subpaths":
            changed = _apply_close_subpaths(root, op)
        elif action == "promote_ink_order":
            changed = _apply_promote_ink_order(root, op)
        else:  # pragma: no cover - guarded by validate_repair_plan
            changed = 0
        if changed > 0:
            applied_ops.append(action)
            total_changes += changed

    if total_changes == 0:
        report["reason"] = "No elements required modification for the requested plan."
        return svg_content, report

    try:
        candidate = ET.tostring(root, encoding="unicode")
        # Validate candidate strictly via existing validators.
        validate_svg(candidate)
        sanitize_svg(candidate)
        original_root = ET.fromstring(svg_content)
        candidate_root = ET.fromstring(candidate)
        repaired_count = _count_drawables(candidate_root)
        if repaired_count < original_count:
            report["rolled_back"] = True
            report["reason"] = (
                f"Repaired SVG degraded element count ({repaired_count} < {original_count}); rolled back."
            )
            return svg_content, report
        ok_artifacts, artifact_reason, artifact_metrics = _evaluate_repair_artifacts(
            svg_content, candidate, original_root, candidate_root
        )
        report["artifact_metrics"] = artifact_metrics
        if not ok_artifacts:
            report["rolled_back"] = True
            report["reason"] = artifact_reason
            return svg_content, report
    except (ValidationError, VectorValidationError, ET.ParseError, ValueError) as exc:
        report["rolled_back"] = True
        report["reason"] = f"Repaired SVG failed validation: {exc}"
        return svg_content, report

    report["applied"] = True
    report["kept"] = True
    report["operations_applied"] = applied_ops
    report["changes_count"] = total_changes
    report["repaired_elements"] = repaired_count
    return candidate, report
