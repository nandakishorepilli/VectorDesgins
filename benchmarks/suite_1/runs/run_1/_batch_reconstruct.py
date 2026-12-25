from __future__ import annotations

from reconstruction.batch import format_summary_table, run_incremental_batch


def main() -> None:
    summary = run_incremental_batch(
        inputs_dir="benchmarks/suite_1/inputs",
        run_dir="benchmarks/suite_1/runs/run_1",
        strategy="auto",
        detail=6,
    )
    print(format_summary_table(summary))


if __name__ == "__main__":
    main()
