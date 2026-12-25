# VectorMind dataset curation

`data/dataset.py` imports SVGs only when each file has explicit, reviewed metadata. No files are downloaded and no description is inferred from a filename.

## Image reconstruction data direction

The current importer intentionally remains SVG/vector-only and must not be treated as an image-model dataset. For future VectorMind reconstruction research, keep a separately reviewed, licensed and consented raster original alongside its generated reconstruction, human-corrected SVG/IR, approval decision, and quality notes. Do not automatically ingest application uploads or train from feedback. Extend this contract deliberately before paired raster/vector training so provenance, duplicate grouping, rights, and train/validation/test separation cover both sides of each pair.

Directory layout:

```
datasets/<name>/
  samples/<sample-id>.svg       sanitized source SVG
  samples/<sample-id>.json      sample metadata and normalized VectorMind IR
  validation-report.json        one result for every discovered SVG
  manifest.json                 deterministic split and statistics
  training.jsonl                future-model input records
```

Create a metadata JSON object keyed by a source-relative filename. `description_status` must be `reviewed_manual`, `reviewed_user`, or `reviewed_curated`; unreviewed annotations are rejected, rather than promoted to ground truth.

```json
{
  "icons/example.svg": {
    "description": "A reviewed description of the actual graphic.",
    "description_status": "reviewed_manual",
    "source": "Creator or dataset name and source URL",
    "license": "SPDX identifier or exact license text",
    "license_url": "https://example.org/license"
  }
}
```

Use PowerShell:

```powershell
python -m data.dataset import .\incoming-svg .\datasets\approved .\metadata.json --version 0.1.0
python -m data.dataset manifest .\datasets\approved --version 0.1.0
python -m data.dataset inspect .\datasets\approved --sample-id svg-...
python -m data.dataset preview .\datasets\approved svg-... > preview.svg
```

The importer accepts only safe SVGs and the strict IR subset: circle, ellipse, rect, polygon, polyline, line, and absolute `M/L/Q/C/Z` paths. It rejects transforms, CSS styles, gradients/defs, unsupported path syntax, unsafe XML, missing metadata, missing licenses, duplicates, and empty files. Every discovery result is retained in `validation-report.json`.

There are intentionally no bundled samples. Add only files whose license permits the planned use and redistribution; retain source and license evidence in metadata. The deterministic split is grouped by normalized-geometry hash. This prevents exact or geometry-identical copies from crossing splits, but does not establish semantic-family separation; curate related variants as a single source/family before serious evaluation.
