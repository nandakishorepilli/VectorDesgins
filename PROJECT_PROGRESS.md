# VectorMind-AI project progress — Part 1

## Architecture realignment: image-to-editable-vector reconstruction (2026-12-25)

### Corrected product identity

VectorMind AI's primary mission is **raster image to editable vector reconstruction**. The previous prompt-first workbench is retained only as a secondary experiment; it does not define the application, training direction, or user workflow.

### Implemented in this realignment

- Restored raster upload as the primary application entry point, preserving the original image for comparison.
- Added `reconstruction/engine.py`, a local OpenCV baseline for palette clustering, spatial region masks, small-fragment filtering, morphology, contour hierarchy extraction, and simplified contour-to-Vector-IR conversion.
- Added selectable `auto`, `signature`, `logo`, and `illustration` strategies. They are modular configurations over one baseline, not claims of trained or fully specialised processors.
- Generates separate, safe editable SVG paths with their own region colours through the existing strict Vector IR validator and SVG generator. It does not embed a bitmap or apply one global average colour.
- Shows original image and detected boundary preview before the existing editing/export surface. Existing editor, exports, SVG security validation, controlled feedback, and human approval remain in use.
- Promoted NumPy/OpenCV from legacy-only optional dependencies to the primary requirements and added reconstruction/image-limit tests.

### Current limitations and next phase

- The geometry baseline currently simplifies contours to closed line paths. It does not yet fit Bézier/spline strokes, circles, ellipses, or logo primitives.
- Signature continuity, adaptive background removal, hole fill-rule semantics, complex transparency, and illustration segmentation require dedicated follow-up work.
- There is no trained image model, model checkpoint, benchmark, quality score, or automatic learning. Future model masks must feed the reconstruction interface and still pass IR/SVG validation.
- Dataset tools currently curate reviewed SVG/vector assets. Extend their metadata contract for paired raster inputs and human reconstruction corrections before any image-model training.

### Audit summary

Reused unchanged: `vector_engine/`, `editor/`, exports, SVG security validation, dataset sanitization/manifests/splits, controlled feedback/review, and their tests. The old `legacy_raster/` upload helper was reused while its VTracer fallback remains unused. The prompt baseline and local ML research modules remain compatible as an isolated experimental path.

### Verification (executed 2026-12-25)

- `.\.venv\Scripts\python.exe -m compileall app.py reconstruction utils`: completed successfully.
- Focused application/reconstruction tests: **6 passed**.
- `.\.venv\Scripts\pytest.exe -q`: **140 passed** in 1.59 seconds.
- Pytest printed the existing Windows temporary-directory cleanup `PermissionError` after reporting the passing result. This environment warning did not change pytest's zero exit code.

## Completed work

- Inspected the original application, source modules, tests, and project configuration.
- Created `backups/pre-vector-architecture-20261224-185012.zip` before refactoring because this checkout had no Git repository.
- Removed the external image-to-image API integration and its environment variables.
- Replaced raster upload/tracing/comparison UI with a local prompt-to-geometry workbench.
- Added a typed vector intermediate representation, direct SVG renderer, conservative future-training configuration, and JSONL training-record contract.
- Preserved SVG validation, element editing, and SVG/PNG/PDF exports; fixed the export module's missing validation import.
- Moved preprocessing, upload, comparison, and tracing into `legacy_raster/`, excluded from the app's imports.
- Kept the app runnable with a deterministic baseline. No model training or model downloads occur.

## Existing-code assessment

The original application was a Streamlit raster-to-vector converter. VTracer/OpenCV-style tracing, raster upload, preprocessing, and comparison were tied to that old workflow. SVG validation, element editing, and export were reusable. The `ai_enhancer` module was a remote image-to-image API integration and did not align with VectorMind-AI.

## Old versus new architecture

| Old | New |
| --- | --- |
| Raster upload → preprocessing → VTracer/OpenCV → SVG | Prompt → `model.VectorDocument` → `vector_engine.render_svg` → SVG |
| External image-to-image API | No network AI dependency |
| Dashboard and image comparison | Focused generation, editing, and export workbench |
| Mixed `modules/` concerns | `model/`, `vector_engine/`, `data/`, `learning/`, `editor/`, `utils/`, `tests/` |
| Raster was primary | Raster is isolated under `legacy_raster/` |

## Files retained, moved, removed, and added

- Retained/modified: `utils/validation.py`, `utils/helpers.py`, `app.py`, tests, and export/editor logic.
- Moved: `modules/export_manager.py` → `vector_engine/export.py`; `modules/svg_editor.py` → `editor/svg_editor.py`; raster modules → `legacy_raster/`.
- Removed: `modules/ai_enhancer.py`, remote API configuration, and primary upload/preprocess/compare/enhance paths.
- Added: `model/schema.py`, `model/baseline.py`, `vector_engine/render.py`, `data/records.py`, `learning/config.py`, `requirements-legacy-raster.txt`, and this document.

## Hardware feasibility

Part 1 runs on CPU. For a 4 GB RTX 3050 Laptop and 16 GB RAM, a future compact vector-DSL sequence model is realistic at a 256×256 logical canvas, ≤32 primitives, batch size 1, gradient accumulation 16, mixed precision, and `num_workers=0` on Windows. Fine-tuning a small model with checkpointing/offload and a small dataset is plausible. Training a large text-to-image or language model from scratch is not. Keep rendering/data work on CPU, reserve VRAM for training, and never auto-download weights.

## Vector engine hardening and completion (Part 2a)

- Hardened mathematical primitives in `vector_engine/geometry.py`: rejected booleans/non-finite/non-`Point` inputs; added `Line.midpoint`, `Line.point_at`, `Circle.area`/`circumference`, `Ellipse.area`, `Rectangle.area`/`perimeter`/`corners`, `Polygon` dataclass, scale-aware `are_collinear`, and monotonic `is_between_collinear`.
- Expanded `vector_engine/bezier.py`: strict `Point` and `t` validation; added `cubic_controls_from_quadratic` (exact degree elevation), `split_quadratic`, `split_cubic` (De Casteljau), `quadratic_derivative`, `cubic_derivative`, and `is_quadratic_flat_line`.
- Expanded `vector_engine/path_generator.py`: validated `precision`, finite numbers, and path commands inside `path_data`; added `line_commands`, `rect_commands`, `polygon_commands`, `quadratic_commands`, and `cubic_commands` builders using strictly `M, L, Q, C, Z`.
- Updated `vector_engine/svg_generator.py`: validated `precision`, accepted JSON strings directly, preserved SVG default namespace (no `ns0:` prefix), all five shape types, layers, paints, `data-parent-id`, `data-related-to`, and emitted root `data-vectormind-relationships` JSON metadata without raster intermediates.
- Hardened `vector_engine/validator.py`: strict JSON parsing (rejecting duplicate keys, `NaN`/`Infinity`/`-Infinity`, oversized/deeply nested input), bounded layer/polygon/relationship counts, positive `view_box` width/height, global uniqueness across layer and shape IDs, `parent_id` cycle detection, unhashable type safety, XML control character checks, exported `validate_path_commands`, and hardened `sanitize_svg` with DTD/entity/PI blocking, case-insensitive element allowlist, event-handler rejection, URI/CSS `url()` validation, and duplicate SVG `id` checks.
- Hardened `vector_engine/optimizer.py`: prevented rounding from collapsing tiny positive dimensions to zero; prevented collapsing foldback/reversal line segments and lone dots; removed redundant closing `L` before `Z` and consecutive/closing duplicate polygon vertices (keeping >= 3 points); ran post-rounding zero-length duplicate cleanup while preserving `Q`/`C` curves, layers, paints, and relationships.
- Updated `vector_engine/renderer.py`: added `PreviewUnavailableError` and `is_cairosvg_available()`; always sanitizes SVG before checking CairoSVG; fails explicitly on missing, crashing, or invalid CairoSVG output instead of returning a fake/blank fallback PNG. Preserved Part 1 `vector_engine/render.py` and `vector_engine/export.py` unchanged.
- Expanded `tests/test_vector_engine.py` with adversarial tests for geometry, Bézier math, malformed paths, XML/SVG validity, JSON/SVG security, optimizer preservation, and missing/failing/mocked CairoSVG behavior.
- Updated `docs/VECTOR_IR.md` to match current behavior and constraints.

## Latest test results (executed 2026-12-24)

- Updated `pytest.ini` to add `pythonpath = .` (keeping `testpaths = tests` and `addopts = -p no:cacheprovider`).
- Fixed `tests/test_app.py::test_app_renders_and_generates_a_draft` (1-line change: `app.form_submit_button[0]` → `app.button[0]`). The issue was in the test, not `app.py`: global Python has Streamlit `1.64.0` (which exposes form submit buttons under `app.button` and has no `app.form_submit_button` attribute), whereas `.venv` has Streamlit `1.69.0` (matches `requirements.txt` `streamlit>=1.69,<2` and exposes both). Using `app.button[0]` passes cleanly on both versions.
- Bare `pytest -q` (global Python, Streamlit `1.64.0`): **122 passed** in 3.46s.
- `.\.venv\Scripts\pytest.exe -q` (`.venv`, Streamlit `1.69.0`, `pytest 9.2.0`): **122 passed** in 5.49s.
- CairoSVG verification:
  - Global Python does not have `cairosvg` installed.
  - `.venv` has `cairosvg 2.9.1` installed, matching `requirements.txt` (`cairosvg>=2.7`), **but** importing it raises `OSError` because the native Windows Cairo runtime library (`cairo-2.dll` / `libcairo-2.dll`) is not available on this machine (only R's `winCairo.dll` was found under `Program Files`).
  - `vector_engine.renderer.is_cairosvg_available()` returns `False` and `render_preview()` cleanly raises `PreviewUnavailableError` without generating a fake or blank preview.

## Remaining tasks / known problems

- This checkout has no Git repository (`.git` not found), so no Git commit could be created.
- To verify a real CairoSVG SVG-to-PNG preview on Windows, install a native Cairo/GTK3 runtime providing `libcairo-2.dll` (and ensure it is on `PATH`), then run `.venv` with `cairosvg 2.9.1` (and install `requirements.txt` if running outside `.venv`).
- The current app generator is a deterministic geometry baseline, not ML. No datasets, model training, or external AI APIs exist.
- Define the vector DSL/token grammar, licensing policy, and dataset curation workflow before training.
- Add dataset validation, tokenization, model architecture, training loop, evaluation, and checkpointing in the next phase.
- `legacy_raster/` requires `requirements-legacy-raster.txt` if explicitly used; it is unsupported in the primary UI.
- The editor changes fill/visibility; Bézier-node editing is future work.

## Commands

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

Optional archived raster experiments: `pip install -r requirements-legacy-raster.txt`.

## Dataset preparation and validation (Part 2B)

- Added `data/dataset.py`: deterministic recursive SVG discovery; secure sanitization through the Part 2A validator; extraction of layers, paths, shapes, paints, and strokes; square-canvas coordinate/path normalization; conversion to the strict VectorMind JSON IR; content and normalized-geometry hashing; and explicit import reports.
- Added a license-aware sample contract. Every persisted sample has a stable content-derived ID, reviewed text description and description status, sanitized SVG/vector paths, source, license (and optional license URL), validation status, dataset version, and SVG/geometry hashes. A filename is never accepted as a description.
- Metadata requires one of `reviewed_manual`, `reviewed_user`, or `reviewed_curated`; absent, unreviewed, or malformed metadata rejects the file rather than making a synthetic label.
- Added manifest and training-record generation. `manifest.json` exposes statistics, source/license inventory, hashes, and deterministic train/validation/test assignment; `training.jsonl` provides prompt plus strict vector IR records compatible with a future tokenizer. Loading revalidates the embedded IR and supports incremental approved additions.
- Added lightweight inspection commands: `import`, `manifest`, `inspect`, and `preview`; failures remain in `validation-report.json`. Dataset usage and required metadata are documented in `data/README.md`.
- Added dataset tests for SVG extraction and normalization, import/loading, reviewed description and license metadata, unsafe/invalid rejection, duplicate detection, split family containment, manifests, and unsupported relative paths/transforms.

### Dataset sources, statistics, and limitations

- There are intentionally no bundled samples and no automatic downloads: **0 actual validated samples**, 0 source datasets, and no claim that the corpus is sufficient for training.
- SVG import is intentionally conservative. It accepts safe SVGs containing circle, ellipse, rect, polygon, polyline, line, or absolute `M/L/Q/C/Z` paths with presentation-attribute hex/`none` paints. CSS, transforms, gradients/defs, other path commands, and unsupported elements are reported and rejected until flattened and curated.
- Geometry-hash split grouping prevents exact and normalized-geometry duplicates from crossing train/validation/test. It does not by itself detect semantic near-duplicates, common icon families, or source-collection relationships; curators must assign related variants to one family before evaluation.
- License text and source are mandatory metadata, but the curator remains responsible for verifying downstream training and redistribution rights. No automated legal determination is made.

### Latest dataset test result (executed 2026-12-24)

- `.\\.venv\\Scripts\\pytest.exe -q`: **130 passed** in 2.84s. The sandbox printed a non-test Windows temporary-directory cleanup `PermissionError` after pytest had reported the passing suite; this is environmental and does not alter the test result.

## Local ML model development (Part 3)

- Added the offline ML package under `learning/`: `tokenizer.py`, `model.py`, `dataset.py`, `train.py`, `evaluate.py`, `inference.py`, and `checkpoint_manager.py`. These are deliberately separate from the existing `model/` package, which retains the Part 1 typed baseline.
- Chose **structured VectorMind IR prediction**, not raw SVG/XML prediction. The model serializes layers, supported primitive types, `M/L/Q/C/Z` commands and Bézier controls, quantized coordinates, RGB/none paint, and stroke width into a bounded grammar. Decoding regenerates IDs and calls the strict Part 2A validator before `document_to_svg`; an invalid predicted program is rejected rather than rendered.
- Implemented a compact conditional encoder-decoder Transformer (default: width 192, 4 heads, two encoder and two decoder layers, max prompt length 64, max vector program length 512). It is sized for the 4 GB RTX 3050 plan: batch size 1, gradient accumulation 16, CUDA AMP only when available, `num_workers=0`, gradient clipping, CPU fallback, deterministic seeds, local logs, and resume support.
- Added versioned atomic checkpoints with sidecar metric metadata. Existing checkpoint versions are not overwritten by default. No checkpoints have been created because no training has run.
- Added an honest evaluation path: strict SVG/geometry validity, timing, and path complexity are recorded; coordinate accuracy, rendered similarity, and prompt relevance remain explicitly unscored until a frozen held-out benchmark, canonical shape alignment, optional renderer, and human-review protocol are available. `benchmarks/fixed_benchmark.json` is an intentionally empty benchmark specification, not fabricated data.
- Added `docs/LOCAL_MODEL.md`, `requirements-ml.txt` (manual PyTorch install only), and `tests/test_learning.py` for tokenizer round-trip/invalid-program and empty-dataset training refusal.

### Actual model/training status

- **No training was run, no model checkpoint exists, and no accuracy score exists.** The repository has 0 approved samples, which is insufficient for training or a benchmark. `python -m learning.train <dataset-dir>` safely stops with “No validated samples exist” in this state.
- PyTorch is not installed in the current environment. It was not downloaded automatically; install a user-selected Windows CUDA build matching the NVIDIA driver from pytorch.org before training. The pipeline can otherwise be inspected and tested without PyTorch.

## Exact next development phase

**Part 4: evidence-based training and evaluation.** Curate a materially sized, license-compatible corpus using `data/dataset.py`; freeze reviewed train/validation/test family assignments and benchmark IDs; install the selected local PyTorch build; run controlled initial training; evaluate held-out validity and human prompt relevance; preserve evaluated checkpoints and document hardware, data size, failures, and results. Do not claim generalization without that evidence.

## Part 4 integration verification (2026-12-24)

- Inspected the in-progress feedback, registry, editor, application, tests, and README integration. This workspace is a source snapshot with no `.git` directory, so Git status/diff history is unavailable.
- Hardened feedback intake: feedback SVGs are sanitized before persistence; edited feedback requires a non-empty corrected SVG; approval validates the candidate identifier and candidate payload before constructing file paths. This prevents arbitrary candidate-path selection and prevents malformed/unsafe SVG records from being staged.
- Hardened registry gates: registration now requires an existing local checkpoint file, a safe version identifier, non-empty dataset/training metadata, and recorded metrics. Promotion requires a named reviewer, a non-empty benchmark comparison, and an explicit passing decision. Rollback can restore only a previously promoted/superseded model, never an unevaluated candidate.
- Replaced the legacy approximate Pillow export fallback with strict CairoSVG rendering for PNG and PDF. If the native Cairo runtime is unavailable, preview/PNG/PDF fail explicitly while editable SVG download remains available; no fake or raster-approximate output is produced.
- Added regression coverage for invalid edited feedback, traversal-like candidate IDs, missing checkpoints, and strict CairoSVG export behavior.
- Verification: `.\\.venv\\Scripts\\pytest.exe -q` reported **135 passed**; `compileall` completed for app, learning, editor, vector engine, and data packages. Python still prints an unrelated Windows temporary-directory cleanup `PermissionError` after pytest exits.
- **Current evidence remains unchanged:** 0 approved corpus samples in the project datasets, no trained checkpoint, no benchmark result, and no promoted ML model. Part 4 training/evaluation is not complete and must not advance until a reviewed corpus and frozen held-out benchmark exist.
