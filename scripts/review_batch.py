"""Automated structural, visual (Pillow/NumPy), and regression reviewer for VectorMind AI runs."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import quote
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_advisor import (
    PROVIDERS as AI_PROVIDERS,
    advise_reconstruction,
    propose_repair_plan,
    resolve_provider,
)
from export_utils import svg_to_pdf_bytes
from svg_repair import apply_repair_plan

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback path tested via monkeypatch
    np = None

try:
    from PIL import Image, ImageDraw, ImageOps
except ImportError:  # pragma: no cover - optional fallback path tested via monkeypatch
    Image = None
    ImageDraw = None
    ImageOps = None

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
_DRAWABLE_TAGS = frozenset({"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"})
_TOKEN_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

VERDICT_RANK = {"PASS": 0, "WATCH": 1, "REVIEW": 2, "FAIL": 3}

_SCENE_KEYWORDS = (
    "girl",
    "boy",
    "room",
    "portrait",
    "face",
    "smile",
    "pose",
    "body",
    "daughter",
    "father",
    "picture",
    "scene",
    "vertical",
    "monster",
    "sticker",
    "luffy",
    "rukia",
    "mikasa",
    "miakasa",
    "naruto",
    "itachi",
    "hinata",
    "sakura",
    "shizuku",
    "slayer",
    "vishunu",
)

HIGH_COMPLEXITY_PATHS = 700
HIGH_COMPLEXITY_COMMANDS = 10_000
WATCH_COMPLEXITY_PATHS = 400
WATCH_COMPLEXITY_COMMANDS = 6_000
WATCH_SVG_BYTES = 500_000


@dataclass(frozen=True)
class ReviewSummary:
    run_dir: Path
    total_items: int
    verdict_counts: dict[str, int]
    metrics_csv: Path
    queue_txt: Path
    report_html: Path
    regressions_csv: Path | None
    improved_count: int
    regressed_count: int
    unchanged_count: int
    new_count: int


def _parse_hex_rgb(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    text = value.strip().lower()
    if text in {"", "none", "transparent"} or text.startswith("url("):
        return None
    if text.startswith("#"):
        raw = text[1:]
        if len(raw) == 3:
            raw = "".join(ch * 2 for ch in raw)
        if len(raw) == 6:
            try:
                return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
            except ValueError:
                return None
    return None


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float] | None:
    vb = root.get("viewBox") or root.get("viewbox")
    if vb:
        nums = [float(x) for x in _NUMBER_RE.findall(vb)]
        if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
            return nums[0], nums[1], nums[2], nums[3]
    w_raw = root.get("width", "")
    h_raw = root.get("height", "")
    w_nums = _NUMBER_RE.findall(w_raw)
    h_nums = _NUMBER_RE.findall(h_raw)
    if w_nums and h_nums:
        w, h = float(w_nums[0]), float(h_nums[0])
        if w > 0 and h > 0:
            return 0.0, 0.0, w, h
    return None


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        inv = 1.0 - t
        x = inv**3 * p0[0] + 3 * inv**2 * t * p1[0] + 3 * inv * t**2 * p2[0] + t**3 * p3[0]
        y = inv**3 * p0[1] + 3 * inv**2 * t * p1[1] + 3 * inv * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 6,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        inv = 1.0 - t
        x = inv**2 * p0[0] + 2 * inv * t * p1[0] + t**2 * p2[0]
        y = inv**2 * p0[1] + 2 * inv * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def parse_path_subpaths(d: str) -> tuple[list[tuple[list[tuple[float, float]], bool]], int, int, int]:
    """Parse an SVG path ``d`` string into sampled subpaths.

    Returns ``(subpaths, command_count, curve_count, line_count)`` where each
    subpath is ``(points, is_closed)``.
    """
    tokens = _TOKEN_RE.findall(d or "")
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    current_pts: list[tuple[float, float]] = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    cmd = ""
    idx = 0
    command_count = 0
    curve_count = 0
    line_count = 0

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    def has_num(count: int) -> bool:
        if idx + count > len(tokens):
            return False
        for offset in range(count):
            t = tokens[idx + offset]
            if len(t) == 1 and t.isalpha():
                return False
        return True

    while idx < len(tokens):
        tok = tokens[idx]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            idx += 1
        elif not cmd:
            break

        if cmd in {"M", "m"}:
            if not has_num(2):
                break
            if current_pts:
                subpaths.append((current_pts, False))
                current_pts = []
            x, y = next_float(), next_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "m" else (x, y)
            start = cur
            current_pts = [cur]
            command_count += 1
            cmd = "l" if cmd == "m" else "L"
        elif cmd in {"L", "l"}:
            if not has_num(2):
                break
            x, y = next_float(), next_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "l" else (x, y)
            current_pts.append(cur)
            command_count += 1
            line_count += 1
        elif cmd in {"H", "h"}:
            if not has_num(1):
                break
            x = next_float()
            cur = (cur[0] + x, cur[1]) if cmd == "h" else (x, cur[1])
            current_pts.append(cur)
            command_count += 1
            line_count += 1
        elif cmd in {"V", "v"}:
            if not has_num(1):
                break
            y = next_float()
            cur = (cur[0], cur[1] + y) if cmd == "v" else (cur[0], y)
            current_pts.append(cur)
            command_count += 1
            line_count += 1
        elif cmd in {"C", "c"}:
            if not has_num(6):
                break
            x1, y1, x2, y2, x, y = [next_float() for _ in range(6)]
            if cmd == "c":
                p1 = (cur[0] + x1, cur[1] + y1)
                p2 = (cur[0] + x2, cur[1] + y2)
                p3 = (cur[0] + x, cur[1] + y)
            else:
                p1, p2, p3 = (x1, y1), (x2, y2), (x, y)
            current_pts.extend(_sample_cubic(cur, p1, p2, p3))
            cur = p3
            command_count += 1
            curve_count += 1
        elif cmd in {"Q", "q"}:
            if not has_num(4):
                break
            x1, y1, x, y = [next_float() for _ in range(4)]
            if cmd == "q":
                p1 = (cur[0] + x1, cur[1] + y1)
                p2 = (cur[0] + x, cur[1] + y)
            else:
                p1, p2 = (x1, y1), (x, y)
            current_pts.extend(_sample_quad(cur, p1, p2))
            cur = p2
            command_count += 1
            curve_count += 1
        elif cmd in {"Z", "z"}:
            if current_pts:
                subpaths.append((current_pts, True))
                current_pts = []
            cur = start
            command_count += 1
            cmd = ""
        elif cmd in {"S", "s"}:
            if not has_num(4):
                break
            x2, y2, x, y = [next_float() for _ in range(4)]
            p2 = (cur[0] + x2, cur[1] + y2) if cmd == "s" else (x2, y2)
            p3 = (cur[0] + x, cur[1] + y) if cmd == "s" else (x, y)
            current_pts.extend(_sample_cubic(cur, cur, p2, p3))
            cur = p3
            command_count += 1
            curve_count += 1
        elif cmd in {"T", "t"}:
            if not has_num(2):
                break
            x, y = next_float(), next_float()
            p2 = (cur[0] + x, cur[1] + y) if cmd == "t" else (x, y)
            current_pts.extend(_sample_quad(cur, cur, p2))
            cur = p2
            command_count += 1
            curve_count += 1
        elif cmd in {"A", "a"}:
            if not has_num(7):
                break
            _ = [next_float() for _ in range(5)]
            x, y = next_float(), next_float()
            cur = (cur[0] + x, cur[1] + y) if cmd == "a" else (x, y)
            current_pts.append(cur)
            command_count += 1
            curve_count += 1
        else:
            break

    if current_pts:
        subpaths.append((current_pts, False))
    return subpaths, command_count, curve_count, line_count


def _iter_visible_drawables(root: ET.Element):
    """Yield ``(layer_id, element)`` for visible drawable SVG elements."""
    def walk(node: ET.Element, layer_id: str, hidden: bool):
        tag = node.tag.rsplit("}", 1)[-1].lower()
        is_hidden = hidden or (node.get("display", "").strip().lower() == "none")
        next_layer = node.get("id", layer_id) if tag == "g" else layer_id
        if tag in _DRAWABLE_TAGS:
            yield next_layer, node, is_hidden
        for child in node:
            yield from walk(child, next_layer, is_hidden)

    yield from walk(root, "", False)


def _primitive_to_subpaths(tag: str, elem: ET.Element) -> tuple[list[tuple[list[tuple[float, float]], bool]], int, int, int]:
    if tag == "path":
        return parse_path_subpaths(elem.get("d", ""))
    if tag == "rect":
        x = float(elem.get("x", "0") or 0)
        y = float(elem.get("y", "0") or 0)
        w = float(elem.get("width", "0") or 0)
        h = float(elem.get("height", "0") or 0)
        if w <= 0 or h <= 0:
            return [], 0, 0, 0
        return [([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], True)], 4, 0, 4
    if tag == "circle":
        cx = float(elem.get("cx", "0") or 0)
        cy = float(elem.get("cy", "0") or 0)
        r = float(elem.get("r", "0") or 0)
        if r <= 0:
            return [], 0, 0, 0
        pts = [(cx + r * math.cos(2 * math.pi * i / 24), cy + r * math.sin(2 * math.pi * i / 24)) for i in range(24)]
        return [(pts, True)], 1, 1, 0
    if tag == "ellipse":
        cx = float(elem.get("cx", "0") or 0)
        cy = float(elem.get("cy", "0") or 0)
        rx = float(elem.get("rx", "0") or 0)
        ry = float(elem.get("ry", "0") or 0)
        if rx <= 0 or ry <= 0:
            return [], 0, 0, 0
        pts = [(cx + rx * math.cos(2 * math.pi * i / 24), cy + ry * math.sin(2 * math.pi * i / 24)) for i in range(24)]
        return [(pts, True)], 1, 1, 0
    if tag in {"polygon", "polyline"}:
        nums = [float(v) for v in _NUMBER_RE.findall(elem.get("points", ""))]
        pts = list(zip(nums[0::2], nums[1::2]))
        if len(pts) < 2:
            return [], 0, 0, 0
        return [(pts, tag == "polygon")], len(pts), 0, max(0, len(pts) - 1)
    if tag == "line":
        x1 = float(elem.get("x1", "0") or 0)
        y1 = float(elem.get("y1", "0") or 0)
        x2 = float(elem.get("x2", "0") or 0)
        y2 = float(elem.get("y2", "0") or 0)
        return [([(x1, y1), (x2, y2)], False)], 2, 0, 1
    return [], 0, 0, 0


def analyze_svg_structure(svg_path: Path) -> dict[str, Any]:
    """Parse an SVG and return structural geometry metrics without requiring CairoSVG."""
    result: dict[str, Any] = {
        "valid_xml": False,
        "non_empty_geometry": False,
        "svg_bytes": 0,
        "path_count": 0,
        "command_count": 0,
        "curve_count": 0,
        "line_count": 0,
        "bbox_coverage": 0.0,
        "svg_strategy": "",
        "viewbox": "",
        "canvas_w": 0.0,
        "canvas_h": 0.0,
        "layer_counts": {},
        "parse_error": "",
        "_parsed_shapes": [],
        "_viewbox_tuple": None,
    }
    if not svg_path.is_file():
        result["parse_error"] = "SVG file missing"
        return result
    try:
        raw_bytes = svg_path.read_bytes()
        result["svg_bytes"] = len(raw_bytes)
        if not raw_bytes:
            result["parse_error"] = "SVG file is empty"
            return result
        root = ET.fromstring(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ET.ParseError) as exc:
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
        return result

    if root.tag.rsplit("}", 1)[-1].lower() != "svg":
        result["parse_error"] = "Root element is not <svg>"
        return result

    result["valid_xml"] = True
    result["svg_strategy"] = root.get("data-vectormind-strategy", "")
    vb = _parse_viewbox(root)
    if vb is None:
        result["parse_error"] = "Missing or non-positive SVG viewBox/dimensions"
        return result

    vb_x, vb_y, vb_w, vb_h = vb
    result["viewbox"] = f"{vb_x:g} {vb_y:g} {vb_w:g} {vb_h:g}"
    result["canvas_w"] = vb_w
    result["canvas_h"] = vb_h
    result["_viewbox_tuple"] = vb

    layer_counts: dict[str, int] = {}
    parsed_shapes: list[dict[str, Any]] = []
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    fg_min_x, fg_min_y = float("inf"), float("inf")
    fg_max_x, fg_max_y = float("-inf"), float("-inf")
    total_paths = 0
    total_commands = 0
    total_curves = 0
    total_lines = 0

    for layer_id, elem, is_hidden in _iter_visible_drawables(root):
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        subpaths, cmd_cnt, curve_cnt, line_cnt = _primitive_to_subpaths(tag, elem)
        total_paths += 1
        total_commands += cmd_cnt
        total_curves += curve_cnt
        total_lines += line_cnt
        key = layer_id or "default"
        layer_counts[key] = layer_counts.get(key, 0) + 1

        fill_rgb = _parse_hex_rgb(elem.get("fill"))
        stroke_rgb = _parse_hex_rgb(elem.get("stroke"))
        try:
            sw = float(elem.get("stroke-width", "0") or 0)
        except ValueError:
            sw = 0.0

        if not is_hidden:
            parsed_shapes.append({
                "subpaths": subpaths,
                "fill": fill_rgb,
                "stroke": stroke_rgb,
                "stroke_width": sw,
            })

        is_bg = layer_id.lower() == "background"
        for pts, _ in subpaths:
            for px, py in pts:
                if px < min_x:
                    min_x = px
                if py < min_y:
                    min_y = py
                if px > max_x:
                    max_x = px
                if py > max_y:
                    max_y = py
                if not is_bg:
                    if px < fg_min_x:
                        fg_min_x = px
                    if py < fg_min_y:
                        fg_min_y = py
                    if px > fg_max_x:
                        fg_max_x = px
                    if py > fg_max_y:
                        fg_max_y = py

    # Prefer foreground bbox coverage when non-background shapes exist so a full-bleed
    # background rect never hides a tiny or clipped subject.
    if fg_max_x >= fg_min_x and fg_max_y >= fg_min_y:
        bx0, by0, bx1, by1 = fg_min_x, fg_min_y, fg_max_x, fg_max_y
    elif max_x >= min_x and max_y >= min_y:
        bx0, by0, bx1, by1 = min_x, min_y, max_x, max_y
    else:
        bx0 = by0 = bx1 = by1 = 0.0

    # Clip to viewBox before measuring coverage fraction.
    cx0 = max(vb_x, bx0)
    cy0 = max(vb_y, by0)
    cx1 = min(vb_x + vb_w, bx1)
    cy1 = min(vb_y + vb_h, by1)
    coverage = 0.0
    if cx1 > cx0 and cy1 > cy0:
        coverage = ((cx1 - cx0) * (cy1 - cy0)) / (vb_w * vb_h)

    result["path_count"] = total_paths
    result["command_count"] = total_commands
    result["curve_count"] = total_curves
    result["line_count"] = total_lines
    result["non_empty_geometry"] = total_paths > 0 and total_commands > 0
    result["bbox_coverage"] = round(min(1.0, max(0.0, coverage)), 4)
    result["layer_counts"] = layer_counts
    result["_parsed_shapes"] = parsed_shapes
    return result


def compute_strategy_mismatch_flags(image_name: str, strategy: str) -> list[str]:
    """Detect heuristic strategy mismatches from filename hints without needing a renderer."""
    flags: list[str] = []
    stem = Path(image_name).stem.lower()
    strat = (strategy or "").strip().lower()
    if not strat:
        return flags

    has_logo = "logo" in stem
    has_sig = bool(re.search(r"\b(signature|sig)\b", stem))
    has_scene = any(keyword in stem for keyword in _SCENE_KEYWORDS)

    if has_logo and strat == "signature":
        flags.append("logo_as_signature")
    elif has_logo and strat == "illustration":
        flags.append("logo_as_illustration")

    if has_sig and strat != "signature":
        flags.append("signature_as_non_signature")

    if has_scene and not has_logo and strat == "logo":
        flags.append("scene_as_logo")
    return flags


def _rasterize_with_pillow(
    parsed_shapes: list[dict[str, Any]],
    viewbox: tuple[float, float, float, float],
    max_dim: int = 256,
):
    """Best-effort Pillow/NumPy rasterization of parsed SVG geometry (no CairoSVG needed)."""
    if Image is None or ImageDraw is None or np is None:
        return None
    vb_x, vb_y, vb_w, vb_h = viewbox
    if vb_w <= 0 or vb_h <= 0:
        return None
    scale = min(1.0, max_dim / max(vb_w, vb_h))
    out_w = max(1, int(round(vb_w * scale)))
    out_h = max(1, int(round(vb_h * scale)))
    sx = out_w / vb_w
    sy = out_h / vb_h

    canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for shape in parsed_shapes:
        fill = shape["fill"]
        stroke = shape["stroke"]
        sw = max(1, int(round(float(shape["stroke_width"]) * max(sx, sy)))) if shape["stroke_width"] > 0 else 0
        for pts, closed in shape["subpaths"]:
            if len(pts) < 2:
                continue
            mapped = [((x - vb_x) * sx, (y - vb_y) * sy) for x, y in pts]
            if closed and fill is not None and len(mapped) >= 3:
                draw.polygon(mapped, fill=fill, outline=stroke if (stroke is not None and sw == 1) else None)
            if stroke is not None and sw > 0 and (fill is None or stroke != fill or sw > 1):
                line_pts = mapped + [mapped[0]] if closed else mapped
                draw.line(line_pts, fill=stroke, width=sw)
    return np.asarray(canvas, dtype=np.uint8)


def _dilate_bool_numpy(mask, radius: int = 2):
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0_dst = max(0, dy)
            y1_dst = h + min(0, dy)
            x0_dst = max(0, dx)
            x1_dst = w + min(0, dx)
            y0_src = max(0, -dy)
            y1_src = h - max(0, dy)
            x0_src = max(0, -dx)
            x1_src = w - max(0, dx)
            out[y0_dst:y1_dst, x0_dst:x1_dst] |= mask[y0_src:y1_src, x0_src:x1_src]
    return out


def _compute_edge_overlap(src_rgb, rec_rgb) -> float:
    src_gray = (0.299 * src_rgb[:, :, 0] + 0.587 * src_rgb[:, :, 1] + 0.114 * src_rgb[:, :, 2]).astype(np.float32)
    rec_gray = (0.299 * rec_rgb[:, :, 0] + 0.587 * rec_rgb[:, :, 1] + 0.114 * rec_rgb[:, :, 2]).astype(np.float32)

    def edges(g):
        gx = np.zeros_like(g)
        gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.hypot(gx, gy)
        thresh = max(24.0, float(np.percentile(mag, 90)) * 0.65)
        return mag >= thresh

    e_src = edges(src_gray)
    e_rec = edges(rec_gray)
    if not np.any(e_src) and not np.any(e_rec):
        return 1.0
    if not np.any(e_src) or not np.any(e_rec):
        return 0.0
    precision = float(np.sum(e_rec & _dilate_bool_numpy(e_src, 2)) / np.sum(e_rec))
    recall = float(np.sum(e_src & _dilate_bool_numpy(e_rec, 2)) / np.sum(e_src))
    if precision + recall == 0.0:
        return 0.0
    return round((2.0 * precision * recall) / (precision + recall), 4)


def _compute_silhouette_iou(src_rgb, rec_rgb, src_alpha) -> float:
    border = np.concatenate((src_rgb[0, :], src_rgb[-1, :], src_rgb[:, 0], src_rgb[:, -1]), axis=0)
    bg = np.median(border.astype(np.float32), axis=0)
    src_fg = (src_alpha > 16) & (np.linalg.norm(src_rgb.astype(np.float32) - bg[None, None, :], axis=2) > 20.0)
    rec_fg = np.linalg.norm(rec_rgb.astype(np.float32) - bg[None, None, :], axis=2) > 20.0
    union = int(np.sum(src_fg | rec_fg))
    if union == 0:
        return 1.0
    return round(float(np.sum(src_fg & rec_fg) / union), 4)


def compute_raster_metrics(
    input_path: Path | None,
    svg_info: dict[str, Any],
    *,
    disable_raster: bool = False,
    max_dim: int = 256,
) -> tuple[float | str, float | str, float | str]:
    """Return ``(rgb_mae, edge_overlap, silhouette_iou)`` or ``('N/A', 'N/A', 'N/A')``."""
    if disable_raster or Image is None or ImageDraw is None or ImageOps is None or np is None:
        return "N/A", "N/A", "N/A"
    if input_path is None or not input_path.is_file():
        return "N/A", "N/A", "N/A"
    vb = svg_info.get("_viewbox_tuple")
    if not svg_info.get("valid_xml") or not svg_info.get("non_empty_geometry") or vb is None:
        return "N/A", "N/A", "N/A"
    try:
        rec_rgb = _rasterize_with_pillow(svg_info["_parsed_shapes"], vb, max_dim=max_dim)
        if rec_rgb is None:
            return "N/A", "N/A", "N/A"
        out_h, out_w = rec_rgb.shape[:2]
        with Image.open(input_path) as opened:
            src_rgba = ImageOps.exif_transpose(opened).convert("RGBA").resize((out_w, out_h), Image.Resampling.LANCZOS)
        src_arr = np.asarray(src_rgba, dtype=np.uint8)
        src_rgb = src_arr[:, :, :3]
        src_alpha = src_arr[:, :, 3]
        # Composite transparent inputs onto white to match Pillow SVG raster canvas.
        alpha_f = (src_alpha.astype(np.float32) / 255.0)[:, :, None]
        comp_rgb = np.round(src_rgb.astype(np.float32) * alpha_f + 255.0 * (1.0 - alpha_f)).astype(np.uint8)

        mae = round(float(np.mean(np.abs(comp_rgb.astype(np.float32) - rec_rgb.astype(np.float32)))), 3)
        edge_ov = _compute_edge_overlap(comp_rgb, rec_rgb)
        sil_iou = _compute_silhouette_iou(src_rgb, rec_rgb, src_alpha)
        return mae, edge_ov, sil_iou
    except Exception:
        return "N/A", "N/A", "N/A"


def assign_verdict_and_score(
    *,
    manifest_status: str,
    valid_xml: bool,
    non_empty_geometry: bool,
    path_count: int,
    command_count: int,
    svg_bytes: int,
    bbox_coverage: float,
    mismatch_flags: list[str],
    rgb_mae: float | str,
    edge_overlap: float | str,
    silhouette_iou: float | str,
) -> tuple[str, float, list[str]]:
    """Assign deterministic ``(verdict, triage_score, reason_flags)``."""
    reasons: list[str] = []

    if manifest_status == "duplicate_of":
        return "PASS", 0.0, ["duplicate_of"]

    if manifest_status == "failure" or not valid_xml or not non_empty_geometry or svg_bytes <= 0:
        if manifest_status == "failure":
            reasons.append("manifest_failure")
        if not valid_xml:
            reasons.append("invalid_xml")
        if not non_empty_geometry:
            reasons.append("empty_geometry")
        if svg_bytes <= 0:
            reasons.append("empty_svg_file")
        score = min(100.0, 100.0)
        return "FAIL", score, reasons

    score = 0.0
    verdict = "PASS"

    def elevate(level: str) -> None:
        nonlocal verdict
        if VERDICT_RANK[level] > VERDICT_RANK[verdict]:
            verdict = level

    # Complexity penalties & flags.
    score += min(15.0, path_count / 70.0)
    score += min(15.0, command_count / 1000.0)
    if path_count > HIGH_COMPLEXITY_PATHS:
        reasons.append("high_paths")
        elevate("REVIEW")
    elif path_count > WATCH_COMPLEXITY_PATHS:
        reasons.append("elevated_paths")
        elevate("WATCH")

    if command_count > HIGH_COMPLEXITY_COMMANDS:
        reasons.append("high_commands")
        elevate("REVIEW")
    elif command_count > WATCH_COMPLEXITY_COMMANDS:
        reasons.append("elevated_commands")
        elevate("WATCH")

    if svg_bytes > WATCH_SVG_BYTES:
        reasons.append("large_svg")
        elevate("WATCH")

    # Geometry coverage.
    if bbox_coverage < 0.15:
        reasons.append("low_bbox_coverage")
        score += 12.0
        elevate("REVIEW")
    elif bbox_coverage < 0.40:
        reasons.append("moderate_bbox_coverage")
        score += 5.0
        elevate("WATCH")

    # Strategy mismatch flags.
    severe_mismatches = {"logo_as_signature", "signature_as_non_signature"}
    for flag in mismatch_flags:
        reasons.append(flag)
        if flag in severe_mismatches:
            score += 15.0
            elevate("REVIEW")
        else:
            score += 6.0
            elevate("WATCH")

    # Raster fidelity metrics (only when available).
    if isinstance(rgb_mae, (int, float)):
        score += min(35.0, float(rgb_mae) * 0.7)
        if rgb_mae > 45.0:
            reasons.append("high_rgb_mae")
            elevate("REVIEW")
        elif rgb_mae > 25.0:
            reasons.append("elevated_rgb_mae")
            elevate("WATCH")

    if isinstance(silhouette_iou, (int, float)):
        score += (1.0 - float(silhouette_iou)) * 20.0
        if silhouette_iou < 0.45:
            reasons.append("low_silhouette_iou")
            elevate("REVIEW")
        elif silhouette_iou < 0.70:
            reasons.append("moderate_silhouette_iou")
            elevate("WATCH")

    if isinstance(edge_overlap, (int, float)):
        score += (1.0 - float(edge_overlap)) * 15.0
        if edge_overlap < 0.35:
            reasons.append("low_edge_overlap")
            elevate("REVIEW")
        elif edge_overlap < 0.55:
            reasons.append("moderate_edge_overlap")
            elevate("WATCH")

    return verdict, round(min(99.9, max(0.0, score)), 2), reasons


def _find_input_path(entry: dict[str, Any], suite_dir: Path | None) -> Path | None:
    recorded = entry.get("input_path")
    if recorded:
        candidate = Path(recorded)
        if candidate.is_file():
            return candidate
        rel = REPO_ROOT / recorded
        if rel.is_file():
            return rel
    if suite_dir is not None:
        inputs_dir = suite_dir / "inputs"
        image_name = entry.get("image_name") or entry.get("id") or ""
        direct = inputs_dir / image_name
        if direct.is_file():
            return direct
        stem = Path(image_name).stem
        for ext in IMAGE_EXTENSIONS:
            cand = inputs_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _rel_url(target: Path | None, base_dir: Path) -> str:
    if target is None or not target.is_file():
        return ""
    try:
        rel = os.path.relpath(target.resolve(), base_dir.resolve()).replace("\\", "/")
    except ValueError:
        rel = target.as_posix()
    return quote(rel, safe="/:._-")


def _to_float_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.upper() == "N/A":
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _review_run_rows(
    run_dir: Path,
    suite_dir: Path | None,
    *,
    disable_raster: bool = False,
) -> list[dict[str, Any]]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: dict[str, dict[str, Any]] = manifest.get("items", {})
    rows: list[dict[str, Any]] = []

    for item_id in sorted(items.keys(), key=lambda s: s.lower()):
        entry = items[item_id]
        image_name = str(entry.get("image_name") or item_id)
        manifest_status = str(entry.get("status") or "")
        svg_name = entry.get("svg_name") or ""
        output_path_str = entry.get("output_path")
        svg_path = Path(output_path_str) if output_path_str else (run_dir / "svgs" / svg_name if svg_name else None)
        if svg_path is not None and not svg_path.is_file():
            alt = REPO_ROOT / svg_path
            if alt.is_file():
                svg_path = alt
        input_path = _find_input_path(entry, suite_dir)

        if manifest_status == "duplicate_of":
            verdict, triage_score, reasons = assign_verdict_and_score(
                manifest_status=manifest_status,
                valid_xml=False,
                non_empty_geometry=False,
                path_count=0,
                command_count=0,
                svg_bytes=0,
                bbox_coverage=0.0,
                mismatch_flags=[],
                rgb_mae="N/A",
                edge_overlap="N/A",
                silhouette_iou="N/A",
            )
            rows.append({
                "image_name": image_name,
                "svg_name": "",
                "status": manifest_status,
                "source_id": entry.get("source_id") or "",
                "strategy": entry.get("strategy") or "",
                "valid_xml": False,
                "non_empty_geometry": False,
                "path_count": 0,
                "command_count": 0,
                "curve_count": 0,
                "line_count": 0,
                "svg_bytes": 0,
                "bbox_coverage": 0.0,
                "runtime_ms": entry.get("runtime_ms") if entry.get("runtime_ms") is not None else "N/A",
                "high_complexity": False,
                "strategy_mismatch": "",
                "rgb_mae": "N/A",
                "edge_overlap": "N/A",
                "silhouette_iou": "N/A",
                "verdict": verdict,
                "triage_score": triage_score,
                "flags": ";".join(reasons),
                "error": entry.get("error") or "",
                "input_rel_url": _rel_url(input_path, run_dir),
                "svg_rel_url": "",
                "delta_paths": "N/A",
                "delta_commands": "N/A",
                "delta_mae": "N/A",
                "delta_sil_iou": "N/A",
                "delta_triage_score": "N/A",
                "regression_reasons": "",
                "comparison_status": "",
                "ai_note": "",
                "repair_status": "",
                "repaired_svg_path": "",
                "repaired_pdf_path": "",
            })
            continue

        svg_info = analyze_svg_structure(svg_path) if svg_path is not None else analyze_svg_structure(run_dir / "__missing__.svg")
        strategy = str(entry.get("strategy") or svg_info["svg_strategy"] or "")
        mismatch_flags = compute_strategy_mismatch_flags(image_name, strategy)
        rgb_mae, edge_overlap, silhouette_iou = compute_raster_metrics(
            input_path,
            svg_info,
            disable_raster=disable_raster,
        )
        verdict, triage_score, reasons = assign_verdict_and_score(
            manifest_status=manifest_status,
            valid_xml=bool(svg_info["valid_xml"]),
            non_empty_geometry=bool(svg_info["non_empty_geometry"]),
            path_count=int(svg_info["path_count"]),
            command_count=int(svg_info["command_count"]),
            svg_bytes=int(svg_info["svg_bytes"]),
            bbox_coverage=float(svg_info["bbox_coverage"]),
            mismatch_flags=mismatch_flags,
            rgb_mae=rgb_mae,
            edge_overlap=edge_overlap,
            silhouette_iou=silhouette_iou,
        )
        high_complexity = (
            int(svg_info["path_count"]) > HIGH_COMPLEXITY_PATHS
            or int(svg_info["command_count"]) > HIGH_COMPLEXITY_COMMANDS
        )
        runtime_ms = entry.get("runtime_ms")
        rows.append({
            "image_name": image_name,
            "svg_name": svg_path.name if (svg_path and svg_path.is_file()) else svg_name,
            "status": manifest_status,
            "source_id": entry.get("source_id") or "",
            "strategy": strategy,
            "valid_xml": bool(svg_info["valid_xml"]),
            "non_empty_geometry": bool(svg_info["non_empty_geometry"]),
            "path_count": int(svg_info["path_count"]),
            "command_count": int(svg_info["command_count"]),
            "curve_count": int(svg_info["curve_count"]),
            "line_count": int(svg_info["line_count"]),
            "svg_bytes": int(svg_info["svg_bytes"]),
            "bbox_coverage": float(svg_info["bbox_coverage"]),
            "runtime_ms": runtime_ms if isinstance(runtime_ms, (int, float)) else "N/A",
            "high_complexity": high_complexity,
            "strategy_mismatch": ";".join(mismatch_flags),
            "rgb_mae": rgb_mae,
            "edge_overlap": edge_overlap,
            "silhouette_iou": silhouette_iou,
            "verdict": verdict,
            "triage_score": triage_score,
            "flags": ";".join(reasons),
            "error": entry.get("error") or svg_info.get("parse_error") or "",
            "input_rel_url": _rel_url(input_path, run_dir),
            "svg_rel_url": _rel_url(svg_path, run_dir),
            "delta_paths": "N/A",
            "delta_commands": "N/A",
            "delta_mae": "N/A",
            "delta_sil_iou": "N/A",
            "delta_triage_score": "N/A",
            "regression_reasons": "",
            "comparison_status": "",
            "ai_note": "",
            "repair_status": "",
            "repaired_svg_path": "",
            "repaired_pdf_path": "",
        })
    return rows


def _load_baseline_metrics(baseline_run: Path, suite_dir: Path | None, disable_raster: bool) -> dict[str, dict[str, Any]]:
    csv_path = baseline_run / "review_metrics.csv"
    if csv_path.is_file():
        loaded: dict[str, dict[str, Any]] = {}
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                name = row.get("image_name", "")
                if name:
                    loaded[name] = {
                        "image_name": name,
                        "verdict": row.get("verdict", "PASS"),
                        "path_count": int(float(row.get("path_count", 0) or 0)),
                        "command_count": int(float(row.get("command_count", 0) or 0)),
                        "rgb_mae": _to_float_or_none(row.get("rgb_mae")),
                        "silhouette_iou": _to_float_or_none(row.get("silhouette_iou")),
                        "triage_score": float(row.get("triage_score", 0) or 0),
                    }
        return loaded
    rows = _review_run_rows(baseline_run, suite_dir, disable_raster=disable_raster)
    return {
        row["image_name"]: {
            "image_name": row["image_name"],
            "verdict": row["verdict"],
            "path_count": int(row["path_count"]),
            "command_count": int(row["command_count"]),
            "rgb_mae": _to_float_or_none(row["rgb_mae"]),
            "silhouette_iou": _to_float_or_none(row["silhouette_iou"]),
            "triage_score": float(row["triage_score"]),
        }
        for row in rows
    }


def apply_baseline_comparison(
    rows: list[dict[str, Any]],
    baseline_map: dict[str, dict[str, Any]],
) -> tuple[int, int, int, int, list[dict[str, Any]]]:
    """Populate delta fields on ``rows`` and return ``(improved, regressed, unchanged, new, regressions)``.

    Flags regressions on verdict drop, silhouette IoU drop (>= 0.05), RGB MAE
    spike (>= 1.5), command-count regression (>= max(500, 20% of baseline)),
    or triage score increase (>= 2.0).
    """
    improved = 0
    regressed = 0
    unchanged = 0
    new_count = 0
    regressions: list[dict[str, Any]] = []

    for row in rows:
        base = baseline_map.get(row["image_name"])
        if base is None:
            row["comparison_status"] = "new"
            row["regression_reasons"] = ""
            new_count += 1
            continue

        base_paths = int(base["path_count"])
        base_cmds = int(base["command_count"])
        d_paths = int(row["path_count"]) - base_paths
        d_cmds = int(row["command_count"]) - base_cmds
        cur_mae = _to_float_or_none(row["rgb_mae"])
        base_mae = _to_float_or_none(base["rgb_mae"])
        d_mae: float | str = round(cur_mae - base_mae, 3) if (cur_mae is not None and base_mae is not None) else "N/A"
        cur_iou = _to_float_or_none(row["silhouette_iou"])
        base_iou = _to_float_or_none(base.get("silhouette_iou"))
        d_iou: float | str = round(cur_iou - base_iou, 4) if (cur_iou is not None and base_iou is not None) else "N/A"
        d_score = round(float(row["triage_score"]) - float(base["triage_score"]), 2)

        row["delta_paths"] = d_paths
        row["delta_commands"] = d_cmds
        row["delta_mae"] = d_mae
        row["delta_sil_iou"] = d_iou
        row["delta_triage_score"] = d_score

        cur_rank = VERDICT_RANK.get(str(row["verdict"]), 3)
        base_rank = VERDICT_RANK.get(str(base["verdict"]), 3)

        reg_reasons: list[str] = []
        if cur_rank > base_rank:
            reg_reasons.append("verdict_drop")
        if isinstance(d_iou, float) and d_iou <= -0.05:
            reg_reasons.append("sil_iou_drop")
        if isinstance(d_mae, float) and d_mae >= 1.5:
            reg_reasons.append("mae_spike")
        cmd_reg_thresh = max(500, int(0.20 * max(1, base_cmds)))
        if d_cmds >= cmd_reg_thresh:
            reg_reasons.append("command_regression")
        if d_score >= 2.0:
            reg_reasons.append("triage_score_spike")

        if reg_reasons:
            comp = "regressed"
        elif cur_rank < base_rank:
            comp = "improved"
        elif isinstance(d_iou, float) and d_iou >= 0.05:
            comp = "improved"
        elif isinstance(d_mae, float) and d_mae <= -1.0:
            comp = "improved"
        elif d_score <= -2.0:
            comp = "improved"
        else:
            comp = "unchanged"

        row["comparison_status"] = comp
        row["regression_reasons"] = ";".join(reg_reasons)
        if comp == "improved":
            improved += 1
        elif comp == "regressed":
            regressed += 1
            regressions.append({
                "image_name": row["image_name"],
                "baseline_verdict": base["verdict"],
                "current_verdict": row["verdict"],
                "delta_paths": d_paths,
                "delta_commands": d_cmds,
                "delta_mae": d_mae,
                "delta_sil_iou": d_iou,
                "delta_triage_score": d_score,
                "regression_reasons": ";".join(reg_reasons),
                "flags": row["flags"],
                "error": row["error"],
            })
        else:
            unchanged += 1

    return improved, regressed, unchanged, new_count, regressions


_CSV_FIELDS = [
    "image_name",
    "svg_name",
    "status",
    "source_id",
    "strategy",
    "verdict",
    "triage_score",
    "valid_xml",
    "non_empty_geometry",
    "path_count",
    "command_count",
    "curve_count",
    "line_count",
    "svg_bytes",
    "bbox_coverage",
    "runtime_ms",
    "high_complexity",
    "strategy_mismatch",
    "rgb_mae",
    "edge_overlap",
    "silhouette_iou",
    "delta_paths",
    "delta_commands",
    "delta_mae",
    "delta_sil_iou",
    "delta_triage_score",
    "regression_reasons",
    "comparison_status",
    "ai_note",
    "repair_status",
    "repaired_svg_path",
    "repaired_pdf_path",
    "flags",
    "error",
]


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_regressions_csv(path: Path, regressions: list[dict[str, Any]]) -> None:
    fields = [
        "image_name",
        "baseline_verdict",
        "current_verdict",
        "delta_paths",
        "delta_commands",
        "delta_mae",
        "delta_sil_iou",
        "delta_triage_score",
        "regression_reasons",
        "flags",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(regressions)


def _write_queue_txt(path: Path, rows: list[dict[str, Any]], top_n: int) -> None:
    ranked = sorted(
        rows,
        key=lambda r: (-VERDICT_RANK.get(r["verdict"], 0), -float(r["triage_score"]), r["image_name"].lower()),
    )[: max(0, top_n)]
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"VectorMind AI Automated Review Queue (top {len(ranked)} items)\n")
        stream.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        for idx, row in enumerate(ranked, 1):
            stream.write(f"{idx}. [{row['verdict']}] {row['image_name']} (triage_score={row['triage_score']})\n")
            stream.write(
                f"   strategy={row['strategy'] or '-'} paths={row['path_count']} "
                f"commands={row['command_count']} bytes={row['svg_bytes']} "
                f"bbox_cov={row['bbox_coverage']} mae={row['rgb_mae']} "
                f"edge_ov={row['edge_overlap']} sil_iou={row['silhouette_iou']}\n"
            )
            if row["flags"]:
                stream.write(f"   flags: {row['flags']}\n")
            if row["comparison_status"]:
                stream.write(
                    f"   delta: {row['comparison_status']} "
                    f"(paths={row['delta_paths']}, cmds={row['delta_commands']}, mae={row['delta_mae']})\n"
                )
            if row["error"]:
                stream.write(f"   error: {row['error']}\n")
            if row.get("ai_note"):
                stream.write(f"   ai_note: {row['ai_note']}\n")
            stream.write("\n")


def _write_report_html(
    path: Path,
    run_dir: Path,
    rows: list[dict[str, Any]],
    verdict_counts: dict[str, int],
    *,
    baseline_label: str | None = None,
    improved_count: int = 0,
    regressed_count: int = 0,
    unchanged_count: int = 0,
    new_count: int = 0,
) -> None:
    ranked = sorted(
        rows,
        key=lambda r: (-VERDICT_RANK.get(r["verdict"], 0), -float(r["triage_score"]), r["image_name"].lower()),
    )
    mae_values = [float(r["rgb_mae"]) for r in rows if isinstance(r["rgb_mae"], (int, float))]
    avg_mae = f"{sum(mae_values) / len(mae_values):.2f}" if mae_values else "N/A"
    avg_paths = f"{sum(int(r['path_count']) for r in rows) / max(1, len(rows)):.1f}"

    cards_html: list[str] = []
    for row in ranked:
        verdict = row["verdict"]
        comp = row["comparison_status"] or ""
        img_name_esc = html.escape(row["image_name"])
        flags_esc = html.escape(row["flags"] or "none")
        error_html = f'<div class="error">{html.escape(row["error"])}</div>' if row["error"] else ""
        ai_note_html = f'<div class="ai-note"><b>AI triage:</b> {html.escape(row["ai_note"])}</div>' if row.get("ai_note") else ""
        in_src = html.escape(row["input_rel_url"])
        svg_src = html.escape(row["svg_rel_url"])
        in_box = f'<img loading="lazy" src="{in_src}" alt="Input {img_name_esc}">' if in_src else '<div class="missing">No input</div>'
        if row["status"] == "duplicate_of":
            svg_box = f'<div class="missing">duplicate_of: {html.escape(row["source_id"])}</div>'
        elif svg_src:
            svg_box = f'<img loading="lazy" src="{svg_src}" alt="SVG {img_name_esc}">'
        else:
            svg_box = '<div class="missing">No SVG</div>'

        delta_html = ""
        if comp:
            delta_html = (
                f'<span class="comp comp-{html.escape(comp)}">{html.escape(comp)}</span> '
                f'<span class="muted">Δpaths={html.escape(str(row["delta_paths"]))} '
                f'Δcmds={html.escape(str(row["delta_commands"]))} '
                f'Δmae={html.escape(str(row["delta_mae"]))}</span>'
            )

        cards_html.append(
            f'<article class="card" data-verdict="{html.escape(verdict)}" '
            f'data-comp="{html.escape(comp)}" '
            f'data-search="{html.escape((row["image_name"] + " " + row["strategy"] + " " + row["flags"]).lower())}">'
            f'<header>'
            f'<span class="badge badge-{html.escape(verdict)}">{html.escape(verdict)}</span>'
            f'<strong>{img_name_esc}</strong>'
            f'<span class="score">triage {row["triage_score"]}</span>'
            f'{delta_html}'
            f'</header>'
            f'<div class="media">'
            f'<figure><figcaption>Input</figcaption>{in_box}</figure>'
            f'<figure><figcaption>SVG</figcaption>{svg_box}</figure>'
            f'</div>'
            f'<div class="metrics">'
            f'<span><b>strategy:</b> {html.escape(row["strategy"] or "-")}</span>'
            f'<span><b>paths:</b> {row["path_count"]}</span>'
            f'<span><b>commands:</b> {row["command_count"]} (C/Q={row["curve_count"]}, L={row["line_count"]})</span>'
            f'<span><b>bytes:</b> {row["svg_bytes"]}</span>'
            f'<span><b>bbox:</b> {row["bbox_coverage"]}</span>'
            f'<span><b>RGB MAE:</b> {html.escape(str(row["rgb_mae"]))}</span>'
            f'<span><b>edge ov:</b> {html.escape(str(row["edge_overlap"]))}</span>'
            f'<span><b>sil IoU:</b> {html.escape(str(row["silhouette_iou"]))}</span>'
            f'<span><b>flags:</b> {flags_esc}</span>'
            f'</div>'
            f'{error_html}'
            f'{ai_note_html}'
            f'</article>'
        )

    baseline_banner = ""
    regression_btn = ""
    if baseline_label:
        baseline_banner = (
            f'<div class="kpi"><b>Baseline</b><span>{html.escape(baseline_label)}</span></div>'
            f'<div class="kpi ok"><b>Improved</b><span>{improved_count}</span></div>'
            f'<div class="kpi bad"><b>Regressed</b><span>{regressed_count}</span></div>'
            f'<div class="kpi"><b>Unchanged</b><span>{unchanged_count}</span></div>'
            f'<div class="kpi"><b>New</b><span>{new_count}</span></div>'
        )
        regression_btn = '<button data-filter="REGRESSED">Regressed only</button>'

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VectorMind AI Review Report — {html.escape(run_dir.name)}</title>
<style>
  :root {{ color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }}
  body {{ margin: 0; padding: 20px; background: #10131a; color: #e6ebf5; }}
  h1 {{ margin: 0 0 12px; font-size: 20px; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  .kpi {{ background: #1a202c; border: 1px solid #2d3748; border-radius: 8px; padding: 8px 14px; }}
  .kpi b {{ display: block; font-size: 11px; color: #9aa6be; text-transform: uppercase; }}
  .kpi span {{ font-size: 16px; font-weight: 600; }}
  .kpi.ok span {{ color: #4ade80; }}
  .kpi.bad span {{ color: #f87171; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }}
  button {{ background: #1f2736; color: #e6ebf5; border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; cursor: pointer; }}
  button.active {{ background: #3b82f6; border-color: #3b82f6; color: #fff; }}
  input[type=search] {{ background: #1a202c; color: #e6ebf5; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; min-width: 240px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 14px; }}
  .card {{ background: #161b26; border: 1px solid #283142; border-radius: 10px; padding: 12px; }}
  .card.hidden {{ display: none; }}
  header {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge-PASS {{ background: #14532d; color: #86efac; }}
  .badge-WATCH {{ background: #713f12; color: #fde047; }}
  .badge-REVIEW {{ background: #7c2d12; color: #fdba74; }}
  .badge-FAIL {{ background: #7f1d1d; color: #fca5a5; }}
  .comp {{ padding: 1px 6px; border-radius: 4px; font-size: 11px; }}
  .comp-improved {{ background: #14532d; color: #86efac; }}
  .comp-regressed {{ background: #7f1d1d; color: #fca5a5; }}
  .comp-unchanged {{ background: #1e293b; color: #cbd5e1; }}
  .comp-new {{ background: #1e3a8a; color: #93c5fd; }}
  .score {{ margin-left: auto; font-size: 12px; color: #94a3b8; }}
  .muted {{ font-size: 11px; color: #94a3b8; }}
  .media {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
  figure {{ margin: 0; background: #fff; border-radius: 6px; overflow: hidden; display: flex; flex-direction: column; }}
  figcaption {{ background: #1f2736; color: #cbd5e1; font-size: 11px; padding: 3px 6px; }}
  figure img {{ width: 100%; height: 220px; object-fit: contain; display: block; }}
  .missing {{ height: 220px; display: flex; align-items: center; justify-content: center; color: #64748b; font-size: 12px; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 6px 12px; font-size: 12px; color: #cbd5e1; }}
  .error {{ margin-top: 8px; padding: 6px 8px; border-radius: 6px; background: #3f1d24; color: #fca5a5; font-size: 12px; }}
  .ai-note {{ margin-top: 8px; padding: 6px 8px; border-radius: 6px; background: #1e293b; color: #bae6fd; font-size: 12px; }}
</style>
</head>
<body>
<h1>VectorMind AI Review Report — {html.escape(run_dir.as_posix())}</h1>
<div class="kpis">
  <div class="kpi"><b>Total</b><span>{len(rows)}</span></div>
  <div class="kpi ok"><b>PASS</b><span>{verdict_counts.get('PASS', 0)}</span></div>
  <div class="kpi"><b>WATCH</b><span>{verdict_counts.get('WATCH', 0)}</span></div>
  <div class="kpi"><b>REVIEW</b><span>{verdict_counts.get('REVIEW', 0)}</span></div>
  <div class="kpi bad"><b>FAIL</b><span>{verdict_counts.get('FAIL', 0)}</span></div>
  <div class="kpi"><b>Avg Paths</b><span>{avg_paths}</span></div>
  <div class="kpi"><b>Avg RGB MAE</b><span>{avg_mae}</span></div>
  {baseline_banner}
</div>
<div class="controls">
  <button class="active" data-filter="ALL">All ({len(rows)})</button>
  <button data-filter="FAIL">FAIL ({verdict_counts.get('FAIL', 0)})</button>
  <button data-filter="REVIEW">REVIEW ({verdict_counts.get('REVIEW', 0)})</button>
  <button data-filter="WATCH">WATCH ({verdict_counts.get('WATCH', 0)})</button>
  <button data-filter="PASS">PASS ({verdict_counts.get('PASS', 0)})</button>
  {regression_btn}
  <input id="search" type="search" placeholder="Filter by filename, strategy, flag...">
</div>
<section class="grid" id="grid">
{''.join(cards_html)}
</section>
<script>
(() => {{
  let activeFilter = 'ALL';
  const search = document.getElementById('search');
  const cards = Array.from(document.querySelectorAll('.card'));
  const buttons = Array.from(document.querySelectorAll('button[data-filter]'));
  function apply() {{
    const q = (search.value || '').trim().toLowerCase();
    for (const card of cards) {{
      const v = card.dataset.verdict;
      const c = card.dataset.comp;
      const matchFilter = activeFilter === 'ALL' || (activeFilter === 'REGRESSED' ? c === 'regressed' : v === activeFilter);
      const matchSearch = !q || (card.dataset.search || '').includes(q);
      card.classList.toggle('hidden', !(matchFilter && matchSearch));
    }}
  }}
  buttons.forEach(btn => btn.addEventListener('click', () => {{
    buttons.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeFilter = btn.dataset.filter;
    apply();
  }}));
  search.addEventListener('input', apply);
}})();
</script>
</body>
</html>
"""
    path.write_text(html_doc, encoding="utf-8")


def apply_ai_triage(
    rows: list[dict[str, Any]],
    *,
    provider: str = "auto",
) -> int:
    """Query configured AI advisor ONLY for ``REVIEW`` or regressed items.

    Returns the number of items annotated with an AI note. Cleanly returns ``0``
    if the provider is disabled or unavailable.
    """
    resolved, _ = resolve_provider(provider)
    if resolved is None:
        return 0
    annotated = 0
    for row in rows:
        is_target = row.get("verdict") == "REVIEW" or row.get("comparison_status") == "regressed"
        if not is_target:
            continue
        result = advise_reconstruction(
            row,
            provider=resolved,
            image_name=str(row.get("image_name") or ""),
            context=f"verdict={row.get('verdict')} comparison={row.get('comparison_status')}",
        )
        note = result.format_note()
        if note:
            row["ai_note"] = note
            annotated += 1
    return annotated


def apply_ai_repairs(
    rows: list[dict[str, Any]],
    run_path: Path,
    *,
    provider: str = "auto",
) -> int:
    """Propose & apply bounded repairs ONLY for ``REVIEW`` or regressed items.

    Saves ``<stem>.repaired.svg`` (and ``<stem>.repaired.pdf`` via
    ``export_utils.svg_to_pdf_bytes``) alongside the original ``<stem>.svg``
    so run comparisons stay auditable. Never mutates original SVGs.
    """
    resolved, _ = resolve_provider(provider)
    if resolved is None:
        return 0
    repaired_count = 0
    svgs_dir = run_path / "svgs"
    for row in rows:
        is_target = row.get("verdict") == "REVIEW" or row.get("comparison_status") == "regressed"
        svg_name = str(row.get("svg_name") or "")
        if not is_target or not svg_name:
            continue
        orig_svg_path = svgs_dir / svg_name
        if not orig_svg_path.is_file():
            continue
        try:
            orig_svg = orig_svg_path.read_text(encoding="utf-8")
        except OSError:
            continue

        plan = propose_repair_plan(
            row,
            review_notes=str(row.get("ai_note") or row.get("flags") or ""),
            provider=resolved,
        )
        repaired_svg, report = apply_repair_plan(orig_svg, plan)
        if not report.get("kept"):
            row["repair_status"] = "rolled_back" if report.get("rolled_back") else "noop"
            continue

        stem = orig_svg_path.stem
        repaired_svg_path = svgs_dir / f"{stem}.repaired.svg"
        repaired_pdf_path = svgs_dir / f"{stem}.repaired.pdf"
        repaired_svg_path.write_text(repaired_svg, encoding="utf-8")
        row["repaired_svg_path"] = repaired_svg_path.as_posix()
        try:
            pdf_bytes = svg_to_pdf_bytes(repaired_svg)
            repaired_pdf_path.write_bytes(pdf_bytes)
            row["repaired_pdf_path"] = repaired_pdf_path.as_posix()
        except Exception:
            row["repaired_pdf_path"] = ""
        row["repair_status"] = "repaired:" + ",".join(report.get("operations_applied", []))
        repaired_count += 1
    return repaired_count


def review_run(
    run_dir: str | Path,
    *,
    suite_dir: str | Path | None = None,
    baseline_run: str | Path | None = None,
    top_n: int = 15,
    disable_raster: bool = False,
    ai_triage: bool = False,
    ai_repair: bool = False,
    ai_provider: str = "auto",
) -> ReviewSummary:
    run_path = Path(run_dir)
    if suite_dir is None:
        # Infer <suite>/runs/<run> layout when possible.
        if run_path.parent.name == "runs":
            suite_path: Path | None = run_path.parent.parent
        else:
            suite_path = None
    else:
        suite_path = Path(suite_dir)

    rows = _review_run_rows(run_path, suite_path, disable_raster=disable_raster)
    improved_count = regressed_count = unchanged_count = new_count = 0
    regressions_csv: Path | None = None
    baseline_label: str | None = None

    if baseline_run is not None:
        baseline_path = Path(baseline_run)
        baseline_label = baseline_path.as_posix()
        baseline_map = _load_baseline_metrics(baseline_path, suite_path, disable_raster=disable_raster)
        improved_count, regressed_count, unchanged_count, new_count, regressions = apply_baseline_comparison(rows, baseline_map)
        regressions_csv = run_path / "regressions.csv"
        _write_regressions_csv(regressions_csv, regressions)

    if ai_triage:
        apply_ai_triage(rows, provider=ai_provider)
    if ai_repair:
        apply_ai_repairs(rows, run_path, provider=ai_provider)

    verdict_counts: dict[str, int] = {"PASS": 0, "WATCH": 0, "REVIEW": 0, "FAIL": 0}
    for row in rows:
        verdict_counts[row["verdict"]] = verdict_counts.get(row["verdict"], 0) + 1

    metrics_csv = run_path / "review_metrics.csv"
    queue_txt = run_path / "review_queue.txt"
    report_html = run_path / "review_report.html"
    _write_metrics_csv(metrics_csv, rows)
    _write_queue_txt(queue_txt, rows, top_n=top_n)
    _write_report_html(
        report_html,
        run_path,
        rows,
        verdict_counts,
        baseline_label=baseline_label,
        improved_count=improved_count,
        regressed_count=regressed_count,
        unchanged_count=unchanged_count,
        new_count=new_count,
    )

    return ReviewSummary(
        run_dir=run_path,
        total_items=len(rows),
        verdict_counts=verdict_counts,
        metrics_csv=metrics_csv,
        queue_txt=queue_txt,
        report_html=report_html,
        regressions_csv=regressions_csv,
        improved_count=improved_count,
        regressed_count=regressed_count,
        unchanged_count=unchanged_count,
        new_count=new_count,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated reviewer & comparator for VectorMind AI batch runs.")
    parser.add_argument("--run-dir", required=True, help="Path to run directory containing manifest.json and svgs/.")
    parser.add_argument("--suite", default=None, help="Optional suite directory containing inputs/.")
    parser.add_argument("--baseline-run", default=None, help="Optional baseline run directory for delta/regression comparison.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of worst items to write into review_queue.txt.")
    parser.add_argument("--no-raster", action="store_true", default=False, help="Skip Pillow/NumPy rasterization and emit N/A metrics.")
    parser.add_argument("--ai-triage", action="store_true", default=False, help="Query configured AI advisor only for REVIEW or regressed items.")
    parser.add_argument("--ai-repair", action="store_true", default=False, help="Propose & apply bounded repairs saved as <stem>.repaired.svg/.pdf for REVIEW or regressed items.")
    parser.add_argument("--ai-provider", default="auto", choices=AI_PROVIDERS, help="AI advisor provider for --ai-triage / --ai-repair.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = review_run(
        args.run_dir,
        suite_dir=args.suite,
        baseline_run=args.baseline_run,
        top_n=args.top_n,
        disable_raster=args.no_raster,
        ai_triage=args.ai_triage,
        ai_repair=args.ai_repair,
        ai_provider=args.ai_provider,
    )
    print(f"Reviewed {summary.total_items} items in {summary.run_dir.as_posix()}")
    print(
        f"Verdicts: PASS={summary.verdict_counts['PASS']} WATCH={summary.verdict_counts['WATCH']} "
        f"REVIEW={summary.verdict_counts['REVIEW']} FAIL={summary.verdict_counts['FAIL']}"
    )
    print(f"Outputs: {summary.metrics_csv.as_posix()}, {summary.queue_txt.as_posix()}, {summary.report_html.as_posix()}")
    if summary.regressions_csv is not None:
        print(
            f"Baseline comparison: improved={summary.improved_count} regressed={summary.regressed_count} "
            f"unchanged={summary.unchanged_count} new={summary.new_count} "
            f"regressions={summary.regressions_csv.as_posix()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
