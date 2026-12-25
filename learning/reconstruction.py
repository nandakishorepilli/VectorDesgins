"""Interfaces and offline evaluation utilities for reconstruction models.

No model implementation or pretrained weights are bundled.  A future adapter
must return these validated arrays, which are then handed to mathematical
reconstruction rather than directly producing an SVG.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import argparse
from datetime import datetime, timezone
from typing import Protocol

import numpy as np
from PIL import Image

from data.paired_dataset import validate_paired_dataset
from reconstruction.engine import reconstruct_image


@dataclass(frozen=True)
class ReconstructionPrediction:
    segmentation: np.ndarray  # HxW integer region labels
    boundaries: np.ndarray  # HxW probability or binary map
    palette: dict[int, tuple[int, int, int]]

    def validate(self) -> None:
        if self.segmentation.ndim != 2 or self.boundaries.shape != self.segmentation.shape:
            raise ValueError("Segmentation and boundary maps must have the same HxW dimensions.")
        if not np.issubdtype(self.segmentation.dtype, np.integer):
            raise ValueError("Segmentation labels must be integers.")
        if np.any(~np.isfinite(self.boundaries)):
            raise ValueError("Boundary values must be finite.")
        for label, color in self.palette.items():
            if not isinstance(label, int) or len(color) != 3 or any(not isinstance(value, int) or not 0 <= value <= 255 for value in color):
                raise ValueError("Palette entries must map integer labels to RGB bytes.")


class ReconstructionModel(Protocol):
    """Fine-tuned segmentation/boundary models implement this narrow contract."""
    def predict(self, image: Image.Image) -> ReconstructionPrediction: ...


def prediction_to_svg(prediction: ReconstructionPrediction, strategy: str = "auto") -> str:
    """Model prediction → colour regions → existing geometry reconstruction → SVG."""
    prediction.validate()
    rgb = np.full((*prediction.segmentation.shape, 3), 255, dtype=np.uint8)
    for label, color in prediction.palette.items():
        rgb[prediction.segmentation == label] = color
    return reconstruct_image(Image.fromarray(rgb, "RGB"), strategy=strategy).svg


def grouped_splits(samples: list[dict], seed: str = "vectormind-image-v1") -> list[dict]:
    """Deterministic splits by artwork group, preventing related-image leakage."""
    output = []
    for sample in samples:
        group = sample["artwork_group_id"]
        bucket = int(sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        output.append({**sample, "split": split})
    return output


def binary_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction, target = prediction.astype(bool), target.astype(bool)
    union = np.logical_or(prediction, target).sum()
    return 1.0 if union == 0 else float(np.logical_and(prediction, target).sum() / union)


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction, target = prediction.astype(bool), target.astype(bool)
    total = prediction.sum() + target.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(prediction, target).sum() / total)


def boundary_f_score(prediction: np.ndarray, target: np.ndarray, tolerance: int = 1) -> float:
    """Symmetric boundary F-score with pixel tolerance, dependency-free."""
    if tolerance < 0: raise ValueError("Boundary tolerance cannot be negative.")
    prediction, target = prediction.astype(bool), target.astype(bool)
    if not prediction.any() and not target.any(): return 1.0
    if not prediction.any() or not target.any(): return 0.0
    def dilate(array: np.ndarray) -> np.ndarray:
        output = array.copy()
        for dy in range(-tolerance, tolerance + 1):
            for dx in range(-tolerance, tolerance + 1):
                output[max(0, dy):array.shape[0]+min(0, dy), max(0, dx):array.shape[1]+min(0, dx)] |= array[max(0, -dy):array.shape[0]-max(0, dy), max(0, -dx):array.shape[1]-max(0, dx)]
        return output
    precision = (prediction & dilate(target)).sum() / prediction.sum()
    recall = (target & dilate(prediction)).sum() / target.sum()
    return float(0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))


def chamfer_distance(prediction: np.ndarray, target: np.ndarray) -> float:
    a, b = np.argwhere(prediction.astype(bool)), np.argwhere(target.astype(bool))
    if not len(a) and not len(b): return 0.0
    if not len(a) or not len(b): return float("inf")
    distances = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2) ** .5
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2)


def color_error(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[2] != 3:
        raise ValueError("Colour arrays must both be HxWx3.")
    return float(np.sqrt(((prediction.astype(float) - target.astype(float)) ** 2).sum(axis=2)).mean())


def svg_complexity(document: dict) -> dict[str, int]:
    shapes = [shape for layer in document["layers"] for shape in layer["shapes"]]
    return {"layers": len(document["layers"]), "shapes": len(shapes), "path_commands": sum(len(shape.get("commands", [])) for shape in shapes), "polygon_points": sum(len(shape.get("points", [])) for shape in shapes)}


def evaluate_prediction_directory(dataset_dir: str | Path, predictions_dir: str | Path) -> dict:
    """Evaluate saved PNG masks/boundaries; no inference or fabricated score."""
    samples = validate_paired_dataset(dataset_dir); root, predictions = Path(dataset_dir), Path(predictions_dir)
    results = []
    for sample in samples:
        mask_path, boundary_path = predictions / f"{sample['sample_id']}.mask.png", predictions / f"{sample['sample_id']}.boundary.png"
        if not mask_path.is_file() or not boundary_path.is_file():
            raise ValueError(f"Missing prediction files for {sample['sample_id']}.")
        target_mask = np.asarray(Image.open(root / sample["mask_path"])) > 0
        target_boundary = np.asarray(Image.open(root / sample["boundary_path"])) > 0
        predicted_mask, predicted_boundary = np.asarray(Image.open(mask_path)) > 0, np.asarray(Image.open(boundary_path)) > 0
        results.append({"sample_id": sample["sample_id"], "iou": binary_iou(predicted_mask, target_mask), "dice": dice_score(predicted_mask, target_mask), "boundary_f_score": boundary_f_score(predicted_boundary, target_boundary), "chamfer_distance": chamfer_distance(predicted_boundary, target_boundary)})
    return {"samples": results, "means": {key: float(np.mean([row[key] for row in results])) for key in ("iou", "dice", "boundary_f_score", "chamfer_distance")} if results else {}}


def prepare_training_run(dataset_dir: str | Path, output_dir: str | Path, model_source: str, model_license: str, seed: str = "vectormind-image-v1") -> dict:
    """Validate a paired corpus and record a reproducible fine-tuning run plan.

    This intentionally does not create a checkpoint or pretend to train when a
    reviewed pretrained architecture/weights source has not been selected.
    """
    if not model_source.strip() or not model_license.strip():
        raise ValueError("A verified model source and license are required before preparing training.")
    samples = grouped_splits(validate_paired_dataset(dataset_dir), seed)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    plan = {"schema_version": "1.0", "created_at": datetime.now(timezone.utc).isoformat(), "dataset_dir": str(Path(dataset_dir)), "model_source": model_source, "model_license": model_license, "seed": seed, "samples": [{"sample_id": sample["sample_id"], "split": sample["split"], "artwork_group_id": sample["artwork_group_id"]} for sample in samples], "status": "prepared_not_trained"}
    (output / "training-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="VectorMind image reconstruction training/evaluation utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("dataset_dir"); prepare.add_argument("output_dir"); prepare.add_argument("--model-source", required=True); prepare.add_argument("--model-license", required=True); prepare.add_argument("--seed", default="vectormind-image-v1")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("dataset_dir"); evaluate.add_argument("predictions_dir"); evaluate.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare": result = prepare_training_run(args.dataset_dir, args.output_dir, args.model_source, args.model_license, args.seed)
    else: result = evaluate_prediction_directory(args.dataset_dir, args.predictions_dir); Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
