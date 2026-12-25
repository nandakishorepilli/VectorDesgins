"""CLI entry point for incremental VectorMind AI batch reconstruction benchmarks."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reconstruction.batch import format_summary_table, load_only_list, run_incremental_batch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VectorMind AI image-to-vector reconstruction incrementally over a benchmark suite.",
    )
    parser.add_argument(
        "--suite",
        default="benchmarks/suite_1",
        help="Path to benchmark suite directory containing inputs/ and runs/.",
    )
    parser.add_argument(
        "--run",
        required=True,
        help="Run name inside <suite>/runs/ (e.g. run_1 or run_2).",
    )
    parser.add_argument(
        "--strategy",
        default="auto",
        choices=("auto", "signature", "logo", "illustration"),
        help="Requested reconstruction strategy.",
    )
    parser.add_argument(
        "--detail",
        type=int,
        default=6,
        help="Geometry detail level (1-10).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Maximum number of newly reconstructed items to execute in this invocation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from existing manifest.json and skip matching SHA-256 + engine config items.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        default=False,
        help="Re-run items previously recorded with status 'failure'.",
    )
    parser.add_argument(
        "--only-list",
        default=None,
        help="Optional path to a JSON or TXT file listing image stems/filenames for focused re-runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    suite_dir = Path(args.suite)
    inputs_dir = suite_dir / "inputs"
    run_dir = suite_dir / "runs" / args.run

    if not inputs_dir.is_dir():
        raise SystemExit(f"Inputs directory not found: {inputs_dir}")

    only_stems = load_only_list(args.only_list) if args.only_list else None
    # Default behavior preserves existing SHA-256 + config hash skipping in manifest.json;
    # passing --resume also explicitly skips already-failed entries unless --retry-failed is set.
    summary = run_incremental_batch(
        inputs_dir=inputs_dir,
        run_dir=run_dir,
        strategy=args.strategy,
        detail=args.detail,
        max_items=args.max_items,
        resume=True if (args.resume or (run_dir / "manifest.json").is_file() or (run_dir / "svgs").is_dir()) else False,
        retry_failed=args.retry_failed,
        only_stems=only_stems,
    )
    print(format_summary_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
