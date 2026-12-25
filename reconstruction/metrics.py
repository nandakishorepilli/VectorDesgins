"""Honest raster-vs-IR evaluation metrics (not a substitute for CairoSVG preview)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from learning.reconstruction import binary_iou, boundary_f_score, chamfer_distance, dice_score
from reconstruction.color import mean_delta_e_stats
from vector_engine.bezier import cubic_point, quadratic_point
from vector_engine.geometry import Point

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _hex_to_bgr(color: str) -> tuple[int, int, int] | None:
    if not isinstance(color, str) or color == "none":
        return None
    raw = color.lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return None
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    return (b, g, r)


def _sample_commands(commands: list[dict[str, Any]], samples_per_curve: int = 12) -> tuple[np.ndarray, bool]:
    pts: list[tuple[float, float]] = []
    closed = False
    current = Point(0.0, 0.0)
    for command in commands:
        cmd = command["cmd"]
        if cmd == "M":
            current = Point(float(command["x"]), float(command["y"]))
            pts.append((current.x, current.y))
        elif cmd == "L":
            current = Point(float(command["x"]), float(command["y"]))
            pts.append((current.x, current.y))
        elif cmd == "Q":
            ctrl = Point(float(command["x1"]), float(command["y1"]))
            end = Point(float(command["x"]), float(command["y"]))
            for i in range(1, samples_per_curve + 1):
                p = quadratic_point(current, ctrl, end, i / samples_per_curve)
                pts.append((p.x, p.y))
            current = end
        elif cmd == "C":
            c1 = Point(float(command["x1"]), float(command["y1"]))
            c2 = Point(float(command["x2"]), float(command["y2"]))
            end = Point(float(command["x"]), float(command["y"]))
            for i in range(1, samples_per_curve + 1):
                p = cubic_point(current, c1, c2, end, i / samples_per_curve)
                pts.append((p.x, p.y))
            current = end
        elif cmd == "Z":
            closed = True
    return np.asarray(pts, dtype=np.float64), closed


def rasterize_ir_document(document: dict[str, Any], out_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a VectorMind IR document strictly for offline metric evaluation.

    Returns ``(rgb, alpha)`` uint8 arrays. This is an evaluation helper only — it is
    never used to fabricate a preview image or replace CairoSVG export.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV is required for IR metric rasterization.")
    canvas_info = document["canvas"]
    vb = canvas_info.get("view_box", [0, 0, canvas_info["width"], canvas_info["height"]])
    vb_x, vb_y, vb_w, vb_h = [float(v) for v in vb]
    if out_size is None:
        out_w, out_h = int(round(canvas_info["width"])), int(round(canvas_info["height"]))
    else:
        out_w, out_h = int(out_size[0]), int(out_size[1])

    sx = out_w / vb_w
    sy = out_h / vb_h
    bgr = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    alpha = np.zeros((out_h, out_w), dtype=np.uint8)

    for layer in document["layers"]:
        if layer.get("visible") is False:
            continue
        for shape in layer["shapes"]:
            if shape["type"] != "path":
                continue
            pts, closed = _sample_commands(shape["commands"])
            if len(pts) < 2:
                continue
            mapped = np.empty_like(pts)
            mapped[:, 0] = (pts[:, 0] - vb_x) * sx
            mapped[:, 1] = (pts[:, 1] - vb_y) * sy
            poly = np.round(mapped).astype(np.int32).reshape(-1, 1, 2)
            # Clip coordinates conservatively only inside drawing canvas? OpenCV handles clipping!
            fill_bgr = _hex_to_bgr(shape.get("fill", "none"))
            stroke_bgr = _hex_to_bgr(shape.get("stroke", "none"))
            sw = max(1, int(round(float(shape.get("stroke_width", 0.0)) * max(sx, sy))))
            if closed and fill_bgr is not None and len(pts) >= 3:
                cv2.fillPoly(bgr, [poly], color=fill_bgr)
                cv2.fillPoly(alpha, [poly], color=255)
            if stroke_bgr is not None and float(shape.get("stroke_width", 0.0)) > 0:
                cv2.polylines(bgr, [poly], isClosed=closed, color=stroke_bgr, thickness=sw, lineType=cv2.LINE_AA)
                cv2.polylines(alpha, [poly], isClosed=closed, color=255, thickness=sw, lineType=cv2.LINE_AA)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, alpha


def _edge_map(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150) > 0
    return edges & (alpha > 16)


def _safe_chamfer(pred_edges: np.ndarray, target_edges: np.ndarray, max_points: int = 1200) -> float:
    a = np.argwhere(pred_edges)
    b = np.argwhere(target_edges)
    if not len(a) and not len(b):
        return 0.0
    if not len(a) or not len(b):
        return float("inf")
    if len(a) > max_points:
        a = a[np.linspace(0, len(a) - 1, max_points, dtype=int)]
    if len(b) > max_points:
        b = b[np.linspace(0, len(b) - 1, max_points, dtype=int)]
    dists = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
    return float((dists.min(axis=1).mean() + dists.min(axis=0).mean()) / 2.0)


def _document_node_stats(document: dict[str, Any]) -> dict[str, Any]:
    path_count = 0
    node_count = 0
    command_counts: dict[str, int] = {"M": 0, "L": 0, "Q": 0, "C": 0, "Z": 0}
    layer_counts: dict[str, int] = {}
    for layer in document["layers"]:
        layer_shapes = layer["shapes"]
        layer_counts[layer["id"]] = len(layer_shapes)
        for shape in layer_shapes:
            path_count += 1
            for command in shape.get("commands", []):
                cmd = command["cmd"]
                node_count += 1
                command_counts[cmd] = command_counts.get(cmd, 0) + 1
    return {
        "path_count": path_count,
        "node_count": node_count,
        "command_counts": command_counts,
        "layer_counts": layer_counts,
    }


def evaluate_document_against_image(source_image: Image.Image, document: dict[str, Any]) -> dict[str, Any]:
    """Compute real reconstruction metrics between ``source_image`` and a Vector IR document."""
    src_rgba = np.asarray(source_image.convert("RGBA"), dtype=np.uint8)
    src_h, src_w = src_rgba.shape[:2]
    # Keep evaluation resolution bounded for fast repeatable Chamfer/ΔE calculations.
    eval_scale = min(1.0, 512 / max(src_w, src_h))
    eval_w = max(1, round(src_w * eval_scale))
    eval_h = max(1, round(src_h * eval_scale))
    src_eval = np.asarray(source_image.convert("RGBA").resize((eval_w, eval_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    src_rgb = src_eval[:, :, :3]
    src_alpha = src_eval[:, :, 3]

    rec_rgb, rec_alpha = rasterize_ir_document(document, out_size=(eval_w, eval_h))
    # Foreground mask: non-border-white opaque pixels (or simply non-white/non-background pixels).
    src_bg = np.median(
        np.concatenate((src_rgb[0, :], src_rgb[-1, :], src_rgb[:, 0], src_rgb[:, -1]), axis=0),
        axis=0,
    )
    src_fg = (src_alpha > 16) & (np.linalg.norm(src_rgb.astype(np.float32) - src_bg[None, None, :], axis=2) > 18.0)
    rec_fg = (rec_alpha > 16) & (np.linalg.norm(rec_rgb.astype(np.float32) - src_bg[None, None, :], axis=2) > 18.0)

    src_edges = _edge_map(src_rgb, src_alpha)
    rec_edges = _edge_map(rec_rgb, np.full_like(src_alpha, 255))
    mean_de, p95_de = mean_delta_e_stats(src_rgb, rec_rgb, mask=src_alpha > 16)

    # Full-resolution canvas coverage check along the rightmost and bottommost pixel edges.
    full_rec_rgb, full_rec_alpha = rasterize_ir_document(document, out_size=(src_w, src_h))
    right_src_opaque = src_alpha_full = src_rgba[:, -1, 3] > 16
    bottom_src_opaque = src_rgba[-1, :, 3] > 16
    right_gap_ratio = float(np.mean(full_rec_alpha[:, -1][right_src_opaque] <= 16)) if np.any(right_src_opaque) else 0.0
    bottom_gap_ratio = float(np.mean(full_rec_alpha[-1, :][bottom_src_opaque] <= 16)) if np.any(bottom_src_opaque) else 0.0

    # Also detect unintended white right-edge strip when source right edge is non-white.
    right_non_white = right_src_opaque & (np.mean(src_rgba[:, -1, :3], axis=1) < 235)
    right_white_bleed = (
        float(np.mean(np.mean(full_rec_rgb[:, -1, :][right_non_white], axis=1) >= 245))
        if np.any(right_non_white)
        else 0.0
    )

    stats = _document_node_stats(document)
    return {
        **stats,
        "canvas_width": src_w,
        "canvas_height": src_h,
        "eval_size": [eval_w, eval_h],
        "foreground_iou": binary_iou(rec_fg, src_fg),
        "foreground_dice": dice_score(rec_fg, src_fg),
        "boundary_f_score": boundary_f_score(rec_edges, src_edges, tolerance=2),
        "chamfer_distance": _safe_chamfer(rec_edges, src_edges),
        "mean_delta_e_2000": mean_de,
        "p95_delta_e_2000": p95_de,
        "right_edge_gap_ratio": right_gap_ratio,
        "bottom_edge_gap_ratio": bottom_gap_ratio,
        "right_edge_white_bleed_ratio": right_white_bleed,
    }


def main() -> None:
    from reconstruction.engine import reconstruct_image

    parser = argparse.ArgumentParser(description="Evaluate VectorMind image reconstruction on a local raster fixture.")
    parser.add_argument("image_path", help="Path to local PNG/JPG/WebP image fixture.")
    parser.add_argument("--strategy", default="auto", choices=("auto", "signature", "logo", "illustration"))
    parser.add_argument("--detail", type=int, default=6)
    parser.add_argument("--save-svg", default=None, help="Optional path to save reconstructed SVG.")
    args = parser.parse_args()

    image = Image.open(Path(args.image_path))
    result = reconstruct_image(image, strategy=args.strategy, detail=args.detail)
    metrics = evaluate_document_against_image(image, result.document)
    metrics["strategy"] = result.strategy
    metrics["region_count"] = result.region_count
    metrics["svg_path_count"] = result.svg_path_count
    metrics["curve_segment_count"] = result.curve_segment_count
    metrics["corner_count"] = result.corner_count
    if args.save_svg:
        Path(args.save_svg).write_text(result.svg, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
