"""Paired raster/vector training-data contracts and synthetic annotations.

This module consumes only already-approved VectorMind SVG samples.  It keeps
the source SVG immutable and deterministically renders aligned raster inputs,
instance masks, boundary maps, and region-colour metadata from the validated
Vector IR.  It does not download data or train a model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from data.dataset import load_samples
from vector_engine.validator import validate_document

PAIRED_DATASET_SCHEMA_VERSION = "1.0"
CATEGORIES = frozenset({"signature", "logo", "anime_illustration", "general_artwork"})
ANNOTATION_STATUSES = frozenset({"synthetic_verified", "human_reviewed"})
QUALITY_STATUSES = frozenset({"approved", "needs_review", "rejected"})


class PairedDatasetError(ValueError):
    """A paired-sample contract or its alignment is invalid."""


@dataclass(frozen=True)
class TransformConfig:
    """Appearance-only raster transforms that preserve annotation alignment."""

    blur_radius: float = 0.0
    noise_stddev: float = 0.0
    jpeg_quality: int | None = None

    def validate(self) -> None:
        if self.blur_radius < 0 or self.noise_stddev < 0:
            raise PairedDatasetError("Blur and noise settings cannot be negative.")
        if self.jpeg_quality is not None and not 1 <= self.jpeg_quality <= 95:
            raise PairedDatasetError("JPEG quality must be between 1 and 95.")


def _annotation(value: Any, strict: bool = True) -> dict[str, str]:
    if not isinstance(value, dict):
        raise PairedDatasetError("Each sample requires an annotation object.")
    required = {"category", "annotation_status", "quality_review_status", "artwork_group_id"}
    if (strict and set(value) - required) or required - set(value):
        raise PairedDatasetError("Annotation requires category, annotation_status, quality_review_status, and artwork_group_id only.")
    if value["category"] not in CATEGORIES:
        raise PairedDatasetError(f"Unsupported image category: {value['category']!r}.")
    if value["annotation_status"] not in ANNOTATION_STATUSES or value["quality_review_status"] not in QUALITY_STATUSES:
        raise PairedDatasetError("Annotation or quality-review status is invalid.")
    if not isinstance(value["artwork_group_id"], str) or not value["artwork_group_id"].strip():
        raise PairedDatasetError("artwork_group_id is required to prevent family leakage.")
    return {key: value[key].strip() for key in required}


def load_annotations(path: str | Path) -> dict[str, dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PairedDatasetError("Annotation JSON must map sample IDs to annotation objects.")
    return {str(sample_id): _annotation(value) for sample_id, value in raw.items()}


def _rgb(value: str) -> tuple[int, int, int] | None:
    if value == "none":
        return None
    value = value.lstrip("#")
    if len(value) == 3:
        value = "".join(char * 2 for char in value)
    return tuple(int(value[index:index + 2], 16) for index in range(0, 6, 2))


def _points(shape: dict[str, Any]) -> list[tuple[float, float]]:
    if shape["type"] == "polygon":
        return [(point["x"], point["y"]) for point in shape["points"]]
    if shape["type"] != "path":
        return []
    points: list[tuple[float, float]] = []
    current = (0.0, 0.0)
    for command in shape["commands"]:
        if command["cmd"] in {"M", "L"}:
            current = (command["x"], command["y"]); points.append(current)
        elif command["cmd"] == "Q":
            start, control, end = current, (command["x1"], command["y1"]), (command["x"], command["y"])
            points.extend([((1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t * t * end[0], (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t * t * end[1]) for t in np.linspace(.1, 1, 10)])
            current = end
        elif command["cmd"] == "C":
            start, a, b, end = current, (command["x1"], command["y1"]), (command["x2"], command["y2"]), (command["x"], command["y"])
            points.extend([((1-t)**3*start[0]+3*(1-t)**2*t*a[0]+3*(1-t)*t*t*b[0]+t**3*end[0], (1-t)**3*start[1]+3*(1-t)**2*t*a[1]+3*(1-t)*t*t*b[1]+t**3*end[1]) for t in np.linspace(.1, 1, 14)])
            current = end
    return points


def render_vector_document(document: dict[str, Any]) -> tuple[Image.Image, Image.Image, Image.Image, list[dict[str, Any]]]:
    """Render strict IR and exact aligned region/boundary labels with Pillow."""
    document = validate_document(document)
    canvas = document["canvas"]
    width, height = int(canvas["width"]), int(canvas["height"])
    raster = Image.new("RGB", (width, height), "white")
    mask = Image.new("I", (width, height), 0)
    boundary = Image.new("L", (width, height), 0)
    draw, mask_draw, boundary_draw = ImageDraw.Draw(raster), ImageDraw.Draw(mask), ImageDraw.Draw(boundary)
    labels: list[dict[str, Any]] = []
    label = 0
    for layer in document["layers"]:
        for shape in layer["shapes"]:
            label += 1
            fill, stroke = _rgb(shape["fill"]), _rgb(shape["stroke"])
            width_px = max(1, round(shape["stroke_width"]))
            if shape["type"] == "circle":
                box = (shape["cx"]-shape["r"], shape["cy"]-shape["r"], shape["cx"]+shape["r"], shape["cy"]+shape["r"])
                draw.ellipse(box, fill=fill, outline=stroke, width=width_px); mask_draw.ellipse(box, fill=label); boundary_draw.ellipse(box, outline=255, width=1)
            elif shape["type"] == "ellipse":
                box = (shape["cx"]-shape["rx"], shape["cy"]-shape["ry"], shape["cx"]+shape["rx"], shape["cy"]+shape["ry"])
                draw.ellipse(box, fill=fill, outline=stroke, width=width_px); mask_draw.ellipse(box, fill=label); boundary_draw.ellipse(box, outline=255, width=1)
            elif shape["type"] == "rect":
                box = (shape["x"], shape["y"], shape["x"]+shape["width"], shape["y"]+shape["height"])
                draw.rectangle(box, fill=fill, outline=stroke, width=width_px); mask_draw.rectangle(box, fill=label); boundary_draw.rectangle(box, outline=255, width=1)
            else:
                points = _points(shape)
                if len(points) < 2:
                    continue
                closed = shape["type"] == "polygon" or shape["commands"][-1]["cmd"] == "Z"
                if closed and len(points) >= 3:
                    draw.polygon(points, fill=fill); mask_draw.polygon(points, fill=label); boundary_draw.line(points + [points[0]], fill=255, width=1, joint="curve")
                    if stroke: draw.line(points + [points[0]], fill=stroke, width=width_px, joint="curve")
                else:
                    draw.line(points, fill=stroke or fill or (0, 0, 0), width=width_px, joint="curve"); mask_draw.line(points, fill=label, width=width_px); boundary_draw.line(points, fill=255, width=1)
            labels.append({"label": label, "shape_id": shape["id"], "layer_id": layer["id"], "fill": shape["fill"], "stroke": shape["stroke"], "stroke_width": shape["stroke_width"]})
    return raster, mask, boundary, labels


def _transform(image: Image.Image, config: TransformConfig, seed: str) -> Image.Image:
    config.validate()
    output = image.copy()
    if config.blur_radius:
        output = output.filter(ImageFilter.GaussianBlur(config.blur_radius))
    if config.noise_stddev:
        random = np.random.default_rng(int(sha256(seed.encode()).hexdigest()[:16], 16))
        values = np.asarray(output, dtype=np.float32) + random.normal(0, config.noise_stddev, (output.height, output.width, 1))
        output = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), "RGB")
    if config.jpeg_quality is not None:
        compressed = BytesIO()
        output.save(compressed, format="JPEG", quality=config.jpeg_quality)
        output = Image.open(BytesIO(compressed.getvalue())).convert("RGB")
    return output


def generate_synthetic_pairs(source_dataset: str | Path, output_dir: str | Path, annotations: dict[str, dict[str, str]], transforms: TransformConfig = TransformConfig()) -> dict[str, Any]:
    """Build a deterministic aligned paired dataset from approved SVG samples."""
    transforms.validate()
    source, output = Path(source_dataset), Path(output_dir)
    samples = list(load_samples(source))
    manifest: list[dict[str, Any]] = []
    for sample in samples:
        annotation = annotations.get(sample["sample_id"])
        if annotation is None:
            raise PairedDatasetError(f"Missing annotation for {sample['sample_id']}.")
        annotation = _annotation(annotation)
        if annotation["quality_review_status"] != "approved":
            continue
        destination = output / "samples" / sample["sample_id"]
        destination.mkdir(parents=True, exist_ok=True)
        reference = source / sample["svg_path"]
        if not reference.is_file():
            raise PairedDatasetError(f"Approved SVG is missing for {sample['sample_id']}.")
        shutil.copy2(reference, destination / "reference.svg")
        raster, mask, boundary, labels = render_vector_document(sample["vector"])
        input_image = _transform(raster, transforms, sample["sample_id"])
        input_image.save(destination / "input.png")
        # PNG supports unsigned 16-bit labels, unlike Pillow's generic ``I`` mode.
        mask.convert("I;16").save(destination / "segmentation_mask.png")
        boundary.save(destination / "boundary_map.png")
        (destination / "regions.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
        item = {"sample_id": sample["sample_id"], "dataset_schema_version": PAIRED_DATASET_SCHEMA_VERSION, "input_path": f"samples/{sample['sample_id']}/input.png", "mask_path": f"samples/{sample['sample_id']}/segmentation_mask.png", "boundary_path": f"samples/{sample['sample_id']}/boundary_map.png", "reference_svg_path": f"samples/{sample['sample_id']}/reference.svg", "regions_path": f"samples/{sample['sample_id']}/regions.json", "width": raster.width, "height": raster.height, "source": sample["source"], "license": sample["license"], "license_url": sample["license_url"], "svg_sha256": sample["svg_sha256"], "geometry_sha256": sample["geometry_sha256"], **annotation}
        manifest.append(item)
    result = {"schema_version": PAIRED_DATASET_SCHEMA_VERSION, "samples": manifest, "transforms": asdict(transforms)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "paired-manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def validate_paired_dataset(dataset_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(dataset_dir); manifest = json.loads((root / "paired-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != PAIRED_DATASET_SCHEMA_VERSION or not isinstance(manifest.get("samples"), list):
        raise PairedDatasetError("Paired manifest schema is invalid.")
    for sample in manifest["samples"]:
        _annotation(sample, strict=False)
        images = [Image.open(root / sample[key]) for key in ("input_path", "mask_path", "boundary_path")]
        if len({item.size for item in images}) != 1 or images[0].size != (sample["width"], sample["height"]):
            raise PairedDatasetError(f"Image/annotation alignment failed for {sample.get('sample_id')}.")
        if not (root / sample["reference_svg_path"]).is_file():
            raise PairedDatasetError("Reference SVG is missing.")
    return manifest["samples"]
