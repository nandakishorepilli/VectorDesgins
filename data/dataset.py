"""Reproducible, license-aware SVG dataset preparation utilities.

This module deliberately imports *only* samples with supplied provenance and a
reviewed description.  It is a curation tool, not a source of annotations.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
from typing import Any, Iterable
import xml.etree.ElementTree as ET

from vector_engine.validator import VectorValidationError, sanitize_svg, validate_document

DATASET_SCHEMA_VERSION = "1.0"
DEFAULT_CANVAS = 256
_NS = "{http://www.w3.org/2000/svg}"
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_TOKENS = re.compile(rf"([MLQCZmlqcz])|({_NUMBER})|([,\s]+)")
_COLOUR = re.compile(r"^(?:none|#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6})$")


class DatasetImportError(ValueError):
    """An SVG cannot safely be represented by the current VectorMind IR."""


@dataclass(frozen=True)
class ValidationReport:
    path: str
    status: str
    code: str
    message: str
    sample_id: str | None = None


def discover_svg_files(directory: str | Path) -> list[Path]:
    """Return SVG files in deterministic order (including nested directories)."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"SVG source directory does not exist: {root}")
    return sorted((path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".svg"), key=lambda p: p.as_posix().lower())


def _local(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1].lower()


def _number(value: str | None, field: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise DatasetImportError(f"Missing {field}.")
        return default
    try:
        result = float(value)
    except ValueError as exc:
        raise DatasetImportError(f"Invalid numeric {field}.") from exc
    if not result == result or result in (float("inf"), float("-inf")):
        raise DatasetImportError(f"Invalid numeric {field}.")
    return result


def _paint(node: ET.Element, inherited: dict[str, str]) -> dict[str, Any]:
    # CSS style syntax is intentionally not accepted: sanitization makes it safe,
    # but computed CSS is outside this small, reproducible IR.
    if "style" in node.attrib:
        raise DatasetImportError("Inline CSS styles are unsupported; use presentation attributes.")
    fill = node.attrib.get("fill", inherited["fill"]).strip()
    stroke = node.attrib.get("stroke", inherited["stroke"]).strip()
    width = _number(node.attrib.get("stroke-width", inherited["stroke_width"]), "stroke-width", 0)
    if not _COLOUR.fullmatch(fill) or not _COLOUR.fullmatch(stroke) or width < 0:
        raise DatasetImportError("Only hex/none fill and stroke values with non-negative stroke width are supported.")
    return {"fill": fill.lower(), "stroke": stroke.lower(), "stroke_width": width}


def _parse_points(value: str | None) -> list[dict[str, float]]:
    if not value:
        raise DatasetImportError("Polygon/polyline has no points.")
    numbers = [float(token) for token in re.findall(_NUMBER, value)]
    if len(numbers) < 4 or len(numbers) % 2:
        raise DatasetImportError("Invalid polygon/polyline points.")
    return [{"x": numbers[i], "y": numbers[i + 1]} for i in range(0, len(numbers), 2)]


def _parse_path(value: str | None) -> list[dict[str, Any]]:
    if not value:
        raise DatasetImportError("Path has no d attribute.")
    tokens: list[str] = []
    position = 0
    for match in _TOKENS.finditer(value):
        if match.start() != position and value[position:match.start()].strip(", \t\r\n"):
            raise DatasetImportError("Path contains unsupported syntax.")
        position = match.end()
        if match.group(1) or match.group(2):
            tokens.append(match.group(1) or match.group(2))
    if value[position:].strip(", \t\r\n"):
        raise DatasetImportError("Path contains unsupported syntax.")
    result: list[dict[str, Any]] = []
    index = 0
    command: str | None = None
    arity = {"M": 2, "L": 2, "Q": 4, "C": 6, "Z": 0}
    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command not in arity:
                raise DatasetImportError(f"Unsupported path command {command!r}; use absolute M/L/Q/C/Z.")
        if command is None:
            raise DatasetImportError("Path must begin with a command.")
        if command == "Z":
            result.append({"cmd": "Z"})
            command = None
            continue
        count = arity[command]
        if index + count > len(tokens) or any(item.isalpha() for item in tokens[index:index + count]):
            raise DatasetImportError("Incomplete path command.")
        values = [float(item) for item in tokens[index:index + count]]
        index += count
        effective = "L" if command == "M" and any(item["cmd"] == "M" for item in result) else command
        keys = {"M": ("x", "y"), "L": ("x", "y"), "Q": ("x1", "y1", "x", "y"), "C": ("x1", "y1", "x2", "y2", "x", "y")}[effective]
        result.append({"cmd": effective, **dict(zip(keys, values))})
    return result


def _transform_value(value: float, offset: float, scale: float) -> float:
    return round((value - offset) * scale, 6)


def _normalise_shape(shape: dict[str, Any], x: float, y: float, scale: float) -> None:
    for key in ("cx", "x"):
        if key in shape:
            shape[key] = _transform_value(shape[key], x, scale)
    for key in ("cy", "y"):
        if key in shape:
            shape[key] = _transform_value(shape[key], y, scale)
    for key in ("r", "rx", "ry", "width", "height", "stroke_width"):
        if key in shape:
            shape[key] = round(shape[key] * scale, 6)
    for point in shape.get("points", []):
        point["x"] = _transform_value(point["x"], x, scale)
        point["y"] = _transform_value(point["y"], y, scale)
    for command in shape.get("commands", []):
        for key in ("x", "x1", "x2"):
            if key in command:
                command[key] = _transform_value(command[key], x, scale)
        for key in ("y", "y1", "y2"):
            if key in command:
                command[key] = _transform_value(command[key], y, scale)


def svg_to_document(svg: str, canvas_size: int = DEFAULT_CANVAS) -> tuple[str, dict[str, Any]]:
    """Sanitize SVG, extract supported geometry, and normalize it to a square canvas."""
    if isinstance(canvas_size, bool) or not isinstance(canvas_size, int) or canvas_size <= 0:
        raise ValueError("canvas_size must be a positive integer.")
    safe_svg = sanitize_svg(svg)
    root = ET.fromstring(safe_svg)
    if "transform" in root.attrib:
        raise DatasetImportError("SVG transforms are unsupported; flatten transforms before import.")
    if "style" in root.attrib:
        raise DatasetImportError("Inline CSS styles are unsupported; use presentation attributes.")
    vb = root.attrib.get("viewBox")
    if vb:
        values = [float(part) for part in re.findall(_NUMBER, vb)]
        if len(values) != 4 or values[2] <= 0 or values[3] <= 0:
            raise DatasetImportError("SVG has an invalid viewBox.")
        origin_x, origin_y, width, height = values
    else:
        origin_x = origin_y = 0.0
        width, height = _number(root.attrib.get("width"), "svg width"), _number(root.attrib.get("height"), "svg height")
        if width <= 0 or height <= 0:
            raise DatasetImportError("SVG dimensions must be positive.")
    scale = canvas_size / max(width, height)
    layers: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    shape_index = 0

    def visit(node: ET.Element, paint: dict[str, str], target: list[dict[str, Any]]) -> None:
        nonlocal shape_index
        tag = _local(node)
        if "transform" in node.attrib:
            raise DatasetImportError("SVG transforms are unsupported; flatten transforms before import.")
        if "style" in node.attrib:
            raise DatasetImportError("Inline CSS styles are unsupported; use presentation attributes.")
        inherited = {"fill": node.attrib.get("fill", paint["fill"]), "stroke": node.attrib.get("stroke", paint["stroke"]), "stroke_width": node.attrib.get("stroke-width", paint["stroke_width"])}
        if tag in {"svg", "g", "title", "desc"}:
            for child in node:
                if _local(child) not in {"title", "desc"}:
                    visit(child, inherited, target)
            return
        if tag in {"defs", "lineargradient", "radialgradient", "stop", "clippath", "mask"}:
            raise DatasetImportError(f"Unsupported non-geometric SVG element <{tag}>.")
        shape_index += 1
        item: dict[str, Any] = {"id": f"shape{shape_index}", **_paint(node, paint)}
        if tag == "circle":
            item.update(type="circle", cx=_number(node.get("cx"), "cx", 0), cy=_number(node.get("cy"), "cy", 0), r=_number(node.get("r"), "r"))
        elif tag == "ellipse":
            item.update(type="ellipse", cx=_number(node.get("cx"), "cx", 0), cy=_number(node.get("cy"), "cy", 0), rx=_number(node.get("rx"), "rx"), ry=_number(node.get("ry"), "ry"))
        elif tag == "rect":
            item.update(type="rect", x=_number(node.get("x"), "x", 0), y=_number(node.get("y"), "y", 0), width=_number(node.get("width"), "width"), height=_number(node.get("height"), "height"))
            for key in ("rx", "ry"):
                if key in node.attrib:
                    item[key] = _number(node.get(key), key)
        elif tag == "polygon":
            item.update(type="polygon", points=_parse_points(node.get("points")))
        elif tag == "polyline":
            points = _parse_points(node.get("points"))
            item.update(type="path", commands=[{"cmd": "M", **points[0]}] + [{"cmd": "L", **point} for point in points[1:]])
        elif tag == "line":
            item.update(type="path", commands=[{"cmd": "M", "x": _number(node.get("x1"), "x1", 0), "y": _number(node.get("y1"), "y1", 0)}, {"cmd": "L", "x": _number(node.get("x2"), "x2", 0), "y": _number(node.get("y2"), "y2", 0)}])
        elif tag == "path":
            item.update(type="path", commands=_parse_path(node.get("d")))
        else:
            raise DatasetImportError(f"Unsupported SVG element <{tag}>.")
        _normalise_shape(item, origin_x, origin_y, scale)
        target.append(item)

    base_paint = {"fill": root.attrib.get("fill", "#000000"), "stroke": root.attrib.get("stroke", "none"), "stroke_width": root.attrib.get("stroke-width", "0")}
    groups = [child for child in root if _local(child) == "g"]
    ungrouped = [child for child in root if _local(child) not in {"g", "title", "desc"}]
    if ungrouped:
        visit_root = ET.Element(_NS + "g")
        for child in ungrouped:
            visit_root.append(child)
        visit(visit_root, base_paint, shapes)
    if shapes:
        layers.append({"id": "layer1", "name": "Artwork", "shapes": shapes})
    for group in groups:
        layer_shapes: list[dict[str, Any]] = []
        visit(group, base_paint, layer_shapes)
        if layer_shapes:
            layers.append({"id": f"layer{len(layers) + 1}", "name": group.attrib.get("data-layer-name", group.attrib.get("id", "Layer"))[:128], "shapes": layer_shapes})
    if not layers:
        raise DatasetImportError("SVG contains no supported drawable geometry.")
    document = {"schema_version": "1.0", "canvas": {"width": canvas_size, "height": canvas_size, "view_box": [0, 0, canvas_size, canvas_size]}, "layers": layers, "title": (root.findtext(_NS + "title") or "Imported SVG")[:256]}
    return safe_svg, validate_document(document)


def _load_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Metadata JSON must map source-relative SVG paths to metadata objects.")
    return data


def _sample_metadata(metadata: dict[str, dict[str, Any]], relative_path: str) -> dict[str, Any]:
    value = metadata.get(relative_path) or metadata.get(relative_path.replace("\\", "/"))
    if not isinstance(value, dict):
        raise DatasetImportError("No metadata entry: description, description_status, source, and license are required.")
    required = ("description", "description_status", "source", "license")
    if any(not isinstance(value.get(key), str) or not value[key].strip() for key in required):
        raise DatasetImportError("Metadata requires non-empty description, description_status, source, and license.")
    if value["description_status"] not in {"reviewed_manual", "reviewed_user", "reviewed_curated"}:
        raise DatasetImportError("Description is not reviewed ground truth; use a reviewed_* description_status.")
    return value


def _geometry_fingerprint(document: dict[str, Any]) -> str:
    detached = json.loads(json.dumps(document))
    detached.pop("title", None)
    for layer in detached["layers"]:
        layer.pop("id", None)
        layer.pop("name", None)
        for shape in layer["shapes"]:
            shape.pop("id", None)
    return sha256(json.dumps(detached, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def import_svgs(source_dir: str | Path, dataset_dir: str | Path, metadata_path: str | Path | None, version: str) -> list[ValidationReport]:
    """Import approved SVGs and write sample JSON/SVG files plus an audit report."""
    if not version or not isinstance(version, str):
        raise ValueError("Dataset version is required.")
    source, destination = Path(source_dir), Path(dataset_dir)
    metadata = _load_metadata(Path(metadata_path) if metadata_path else None)
    existing = list(load_samples(destination)) if destination.exists() else []
    hashes = {sample["svg_sha256"] for sample in existing} | {sample["geometry_sha256"] for sample in existing}
    reports: list[ValidationReport] = []
    for file in discover_svg_files(source):
        relative = file.relative_to(source).as_posix()
        try:
            if file.stat().st_size == 0:
                raise DatasetImportError("SVG file is empty.")
            info = _sample_metadata(metadata, relative)
            safe_svg, document = svg_to_document(file.read_text(encoding="utf-8"))
            svg_hash, geometry_hash = sha256(safe_svg.encode()).hexdigest(), _geometry_fingerprint(document)
            if svg_hash in hashes or geometry_hash in hashes:
                raise DatasetImportError("Duplicate SVG or normalized geometry already exists in this dataset.")
            sample_id = f"svg-{geometry_hash[:16]}"
            sample = {"dataset_schema_version": DATASET_SCHEMA_VERSION, "sample_id": sample_id, "description": info["description"].strip(), "description_status": info["description_status"], "svg_path": f"samples/{sample_id}.svg", "vector_path": f"samples/{sample_id}.json", "source": info["source"].strip(), "license": info["license"].strip(), "license_url": str(info.get("license_url", "")).strip(), "validation_status": "validated", "dataset_version": version, "svg_sha256": svg_hash, "geometry_sha256": geometry_hash, "vector": document}
            sample_dir = destination / "samples"
            sample_dir.mkdir(parents=True, exist_ok=True)
            (sample_dir / f"{sample_id}.svg").write_text(safe_svg, encoding="utf-8")
            (sample_dir / f"{sample_id}.json").write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            hashes.update({svg_hash, geometry_hash})
            reports.append(ValidationReport(relative, "validated", "ok", "Imported approved SVG.", sample_id))
        except (OSError, UnicodeError, json.JSONDecodeError, VectorValidationError, DatasetImportError, ValueError) as exc:
            reports.append(ValidationReport(relative, "rejected", "import_failed", str(exc)))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "validation-report.json").write_text(json.dumps([asdict(report) for report in reports], indent=2) + "\n", encoding="utf-8")
    return reports


def load_samples(dataset_dir: str | Path, validated_only: bool = True) -> Iterable[dict[str, Any]]:
    """Yield samples deterministically and revalidate their embedded VectorMind IR."""
    root = Path(dataset_dir) / "samples"
    if not root.exists():
        return
    for path in sorted(root.glob("*.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        if validated_only and sample.get("validation_status") != "validated":
            continue
        sample["vector"] = validate_document(sample["vector"])
        yield sample


def assign_splits(samples: Iterable[dict[str, Any]], seed: str = "vectormind-v1") -> list[dict[str, Any]]:
    """Deterministically split by geometry family, preventing exact duplicates from leaking."""
    output: list[dict[str, Any]] = []
    for sample in samples:
        family = sample["geometry_sha256"]
        bucket = int(sha256(f"{seed}:{family}".encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        output.append({**sample, "split": split})
    return output


def generate_manifest(dataset_dir: str | Path, version: str | None = None) -> dict[str, Any]:
    root = Path(dataset_dir)
    samples = assign_splits(list(load_samples(root)))
    if version is not None and any(sample.get("dataset_version") != version for sample in samples):
        raise ValueError("All samples must match the requested dataset version.")
    manifest_samples = [{key: sample[key] for key in ("sample_id", "description", "description_status", "svg_path", "vector_path", "source", "license", "license_url", "validation_status", "dataset_version", "svg_sha256", "geometry_sha256", "split")} for sample in samples]
    stats = {"total_validated": len(samples), "splits": {name: sum(s["split"] == name for s in samples) for name in ("train", "validation", "test")}, "sources": sorted({s["source"] for s in samples}), "licenses": sorted({s["license"] for s in samples})}
    manifest = {"dataset_schema_version": DATASET_SCHEMA_VERSION, "dataset_version": version or (samples[0]["dataset_version"] if samples else "unversioned"), "samples": manifest_samples, "statistics": stats}
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "training.jsonl").write_text("".join(json.dumps({"sample_id": s["sample_id"], "prompt": s["description"], "vector": next(x["vector"] for x in samples if x["sample_id"] == s["sample_id"]), "split": s["split"], "license": s["license"], "dataset_version": s["dataset_version"]}, ensure_ascii=False, separators=(",", ":")) + "\n" for s in manifest_samples), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorMind license-aware SVG dataset tools")
    commands = parser.add_subparsers(dest="command", required=True)
    imp = commands.add_parser("import")
    imp.add_argument("source_dir"); imp.add_argument("dataset_dir"); imp.add_argument("metadata_json"); imp.add_argument("--version", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("dataset_dir"); manifest.add_argument("--version")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("dataset_dir"); inspect.add_argument("--sample-id")
    preview = commands.add_parser("preview", help="Print a sanitized SVG for piping to a file or browser tool")
    preview.add_argument("dataset_dir"); preview.add_argument("sample_id")
    args = parser.parse_args()
    if args.command == "import":
        reports = import_svgs(args.source_dir, args.dataset_dir, args.metadata_json, args.version)
        print(json.dumps([asdict(item) for item in reports], indent=2))
    elif args.command == "manifest":
        print(json.dumps(generate_manifest(args.dataset_dir, args.version), indent=2))
    elif args.command == "inspect":
        samples = list(load_samples(args.dataset_dir))
        if args.sample_id:
            samples = [sample for sample in samples if sample["sample_id"] == args.sample_id]
        print(json.dumps(samples, indent=2, ensure_ascii=False))
    else:
        match = next((sample for sample in load_samples(args.dataset_dir) if sample["sample_id"] == args.sample_id), None)
        if match is None:
            raise SystemExit(f"No validated sample named {args.sample_id!r}.")
        print((Path(args.dataset_dir) / match["svg_path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
