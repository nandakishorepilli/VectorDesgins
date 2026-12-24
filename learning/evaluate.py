"""Honest evaluation helpers; unavailable metrics are explicitly not scored."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from data.dataset import assign_splits, load_samples
from learning.inference import generate


def complexity(document: dict[str, Any]) -> dict[str, int]:
    shapes = [shape for layer in document["layers"] for shape in layer["shapes"]]
    return {"layers": len(document["layers"]), "shapes": len(shapes), "path_commands": sum(len(shape.get("commands", [])) for shape in shapes)}


def evaluate(dataset_dir: str | Path, checkpoint: str | Path, checkpoints_dir: str | Path = "checkpoints") -> dict[str, Any]:
    samples = [sample for sample in assign_splits(list(load_samples(dataset_dir))) if sample["split"] == "test"]
    if not samples:
        return {"sample_count": 0, "status": "not_evaluated", "reason": "No validated held-out test samples exist; accuracy and relevance scores were not fabricated."}
    rows = []
    for sample in samples:
        started = perf_counter()
        try:
            result = generate(sample["description"], checkpoint, checkpoints_dir)
            rows.append({"sample_id": sample["sample_id"], "svg_valid": True, "geometry_valid": True, "generation_seconds": perf_counter() - started, "predicted_complexity": complexity(result["document"]), "reference_complexity": complexity(sample["vector"]), "coordinate_accuracy": "not_scored: no canonical shape alignment", "prompt_relevance": "not_scored: requires human review", "rendering_similarity": "not_scored: optional renderer/metric not configured"})
        except RuntimeError as exc:
            rows.append({"sample_id": sample["sample_id"], "svg_valid": False, "geometry_valid": False, "generation_seconds": perf_counter() - started, "error": str(exc)})
    return {"sample_count": len(rows), "svg_valid_rate": sum(row["svg_valid"] for row in rows) / len(rows), "geometry_valid_rate": sum(row["geometry_valid"] for row in rows) / len(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("dataset_dir"); parser.add_argument("checkpoint"); parser.add_argument("--checkpoints-dir", default="checkpoints"); parser.add_argument("--output")
    args = parser.parse_args(); result = evaluate(args.dataset_dir, args.checkpoint, args.checkpoints_dir)
    if args.output: Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else: print(json.dumps(result, indent=2))
