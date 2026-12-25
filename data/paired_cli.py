"""CLI entry point for generating reviewed synthetic raster/vector pairs."""
from __future__ import annotations

import argparse
import json

from data.paired_dataset import TransformConfig, generate_synthetic_pairs, load_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VectorMind paired image/vector annotations")
    parser.add_argument("source_dataset"); parser.add_argument("output_dir"); parser.add_argument("annotations_json")
    parser.add_argument("--blur-radius", type=float, default=0); parser.add_argument("--noise-stddev", type=float, default=0); parser.add_argument("--jpeg-quality", type=int)
    args = parser.parse_args()
    result = generate_synthetic_pairs(args.source_dataset, args.output_dir, load_annotations(args.annotations_json), TransformConfig(args.blur_radius, args.noise_stddev, args.jpeg_quality))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
