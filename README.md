# VectorMind AI

VectorMind AI reconstructs existing raster images as editable vector graphics. Upload a signature, logo, drawing, or illustration; the local baseline analyses regions and boundaries, simplifies them into mathematical paths, restores region colours, and produces a validated SVG that can be edited and exported.

`raster image → preprocessing → region/boundary detection → geometry reconstruction → colour regions → editable SVG`

## Why it exists

Raster graphics are difficult to scale or revise. VectorMind AI preserves the visual structure of an existing image as separate, meaningful vector objects rather than turning a text prompt into arbitrary artwork. Prompt-to-vector remains a clearly labelled experimental feature only.

## Supported inputs and current capabilities

- PNG, JPG, JPEG, and WebP uploads, validated for integrity, EXIF orientation, 15 MB size, 24 megapixels, and the Vector IR canvas limit.
- Auto, signature, logo, and illustration reconstruction strategies. These tune a modular algorithmic OpenCV/NumPy pipeline; they are **not** trained ML category models.
- Exact canvas/`viewBox` boundary mapping (`CanvasTransform`) with border-snapped coordinates to prevent right/bottom-edge white strips.
- Border-connected background detection gated on multi-edge coverage & perimeter variance (routing low-key caves/skies cleanly into `fills`), ink-vs-fill separation (blackhat + distance transform geodesic split, VFX-gap suppression, neutral-black fill isolation), hollow-ring stroke extraction (`RETR_CCOMP`), and AA-filtered high-contrast micro-detail protection.
- Deterministic 5-layer Vector IR ordering: `background` → `fills` → `shading` → `strokes` → `micro-details`, with salience-ranked proportional layer budgets (`micro-details` capped at `<= 15%`), self-intersection cleanup, and overlap deduplication.
- Corner/cusp detection (with arc-length-bounded windowing and canvas-corner pinning to prevent bottom-right corner rounding), corner-pinned Taubin smoothing, and bounded Schneider-style cubic Bézier fitting (`M/L/C/Z`).
- Pre-vector low-ΔE adjacent region merging, `sqrt`-stratified perceptual CIELAB clustering, eroded-interior median colour sampling from unmodified RGB, and hue-guarded CIEDE2000 swatch merging.
- Synchronized status banner, sidebar strategy/region/live-SVG-path telemetry, and SVG export metadata (`data-vectormind-strategy`, `data-vectormind-region-count`, `data-vectormind-path-count`, `data-vectormind-node-count`) bound to the same `ReconstructionResult`.
- Original-image and detected-boundary inspection, fill/stroke/geometry/layer edits, safe SVG validation, and SVG/PNG/PDF exports (PNG/PDF require CairoSVG + native Cairo runtime).
- Offline evaluation metrics CLI (`python -m reconstruction.metrics <image_path>`) computing path/node counts, foreground IoU/Dice, Boundary F-score, Chamfer distance, CIEDE2000 ΔE, and edge-coverage ratios via IR rasterization (evaluation-only, never used to fake previews).
- Controlled feedback review and the existing licensed SVG dataset/import pipeline.

The pipeline favours compact, genuinely editable layered paths over pixel-for-pixel tracing. It does not embed the uploaded raster in SVG output.

## Architecture

| Stage | Current implementation |
| --- | --- |
| Ingestion | Pillow verification, EXIF transpose, exact canvas/`viewBox` limits, and `CanvasTransform` border-snapped mapping. |
| Preprocessing | Original unmodified RGB retained for final interior swatch sampling; bilateral filter on a clustering-only copy for illustrations; luminance denoising for signatures. |
| Separation & structure | `reconstruction/segmentation.py`: variance/coverage-gated background detection, neutral-black vs chromatic fill isolation, blackhat + VFX-gap-filtered ink strokes, `RETR_CCOMP` hollow-ring strokes, thin-line tracing, and compact micro-detail protection. |
| Cleanup & ordering | `reconstruction/geometry_cleanup.py` + `engine.py`: vertex deduplication, collinear pruning, bounded 2-opt self-intersection untangling, overlap deduplication, salience-ranked capped layer budgeting, and canonical `background → fills → shading → strokes → micro-details` layer order. |
| Geometry reconstruction | `reconstruction/curve_fitting.py`: arc-length-bounded corner/cusp detection, boundary/corner-pinned Taubin smoothing, straight `L` segments for crisp corners/edges, and bounded cubic Bézier `C` splines with overshoot guards. |
| Colour reconstruction | `reconstruction/color.py`: `sqrt`-stratified CIELAB interior-eroded k-means clustering, pre-vector low-ΔE region merging, unmodified-RGB eroded-interior median sampling, and hue/rim-guarded CIEDE2000 swatch merging. |
| Vector document | Strict IR validator, SVG generator (with `preserveAspectRatio` and synced metadata), sanitizer, editor, preview, and export modules remain the system of record. |
| Evaluation | `reconstruction/metrics.py`: offline IR-vs-raster metric evaluation CLI (no preview fabrication). |

The pipeline is deliberately modular. A future segmentation or stroke model can provide masks/boundaries to `reconstruction/` without bypassing geometry fitting, Vector IR validation, or SVG security.

## Mathematical geometry and colour

`reconstruction/curve_fitting.py` detects sharp corners/cusps before fitting so polygonal edges stay crisp `L` segments while smooth regions fit cubic Bézier `C` splines with pixel-capped error tolerances (avoiding chord-cutting on long silhouettes). The existing Vector IR also supports quadratic Béziers, circles, ellipses, rectangles, and polygons.

Colours are clustered in perceptual CIELAB space from eroded interior fill pixels, merged using CIEDE2000, and sampled via per-channel median from each region's eroded interior mask in unmodified RGB (away from anti-aliased halos). Gradients, complex transparency compositing, and explicit SVG `fill-rule="evenodd"` compound holes are not yet reconstructed.

## Installation and running

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

OpenCV and NumPy are required by the primary reconstruction baseline. PNG/PDF preview/export additionally needs CairoSVG and its native Cairo runtime; SVG reconstruction and download remain available if that runtime is absent.

## Using the application

1. Upload a raster image.
2. Choose Auto, Signature, Logo, or Illustration strategy and a geometry-detail level.
3. Select **Reconstruct vector**.
4. Compare the original with detected boundaries and inspect the editable SVG reconstruction.
5. Select objects or layers to adjust geometry, colours, strokes, visibility, and layers.
6. Export SVG, PNG, or PDF. SVG is the editable source of truth.

## Dataset and model strategy

No trained image model or checkpoint exists in this checkout. The application uses a working algorithmic OpenCV baseline and makes no cloud calls or automatic model downloads.

Long-term training data may include consented/licensed original rasters, generated reconstructions, human-corrected SVG/IR, approval status, geometry edits, colour corrections, and quality notes. User uploads are never automatically added to a dataset or used for training. The existing review gate, provenance, licensing, sanitization, duplicate detection, manifests, and deterministic split tooling stay in place. See [data/README.md](data/README.md).

The legacy local prompt-to-vector research code is isolated as an experimental feature. [docs/LOCAL_MODEL.md](docs/LOCAL_MODEL.md) documents its status and should not be read as the primary product architecture.

### Phase 5 training infrastructure

Approved SVG/vector samples can now be converted into deterministic paired reconstruction data: an aligned raster input, 16-bit segmentation mask, boundary map, region/colour labels, and immutable reference SVG. Every pair records its category (`signature`, `logo`, `anime_illustration`, or `general_artwork`), source/license provenance, annotation and quality-review status, and `artwork_group_id`. Group-aware splits prevent related artwork from crossing train/validation/test boundaries.

Use `python -m data.paired_cli <approved-svg-dataset> <paired-output> <annotations.json>` to generate pairs, then `python -m learning.reconstruction prepare <paired-output> <run-dir> --model-source <verified-source> --model-license <license>` to record a reproducible fine-tuning plan. The plan deliberately stops before training: an approved pretrained architecture, weights source, and license must be selected first. Evaluation of externally saved model masks/boundaries is available through `python -m learning.reconstruction evaluate`.

## Status, limitations, and roadmap

**Implemented (algorithmic / non-ML):** safe EXIF-aware image ingestion and exact `viewBox` mapping; variance/coverage-gated background detection; ink-vs-fill separation with VFX-gap suppression and hollow-ring stroke handling; compact AA-filtered micro-detail protection; salience-ranked proportional 5-layer budgeting (`background → fills → shading → strokes → micro-details`); self-intersection untangling; arc-length/corner-pinned cubic Bézier fitting; pre-vector region merging and hue-guarded CIELAB/CIEDE2000 colour reconstruction; synced UI/sidebar/SVG telemetry; strict IR/SVG validation; editing; SVG/PNG/PDF exports (Cairo runtime required for PNG/PDF); feedback review; paired-dataset/offline-metrics tooling; and licensed SVG dataset tooling.

**Experimental / partial:** category strategies (`auto`, `signature`, `logo`, `illustration`) are heuristic pipeline configurations, not trained category-specific models; the legacy prompt-to-vector path remains isolated as a secondary experiment; shading separation uses hue/luminance heuristics; thin branched stroke junctions render as filled outlines rather than stroke networks; native Cairo (`libcairo-2.dll`) is unavailable in this Windows snapshot so PNG/PDF export raises `PreviewUnavailableError` honestly.

**Not yet implemented / planned:** primitive detection (circles, ellipses, exact rectangles); gradient reconstruction; compound `fill-rule` holes; per-object Bézier control-point editing in the UI; pretrained segmentation model integration; curated human-reviewed paired raster/vector corpus; and trained/evaluated/promoted ML models (0 trained checkpoints and 0 promoted models exist).

## Testing

Run all tests with:

```powershell
.\.venv\Scripts\pytest.exe -q
```

The suite covers geometry and SVG security, exports, dataset/feedback controls, app startup, image validation, and baseline reconstruction. Run the tests locally before reporting a result; actual results are recorded in [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md).

## Contributing

Keep reconstruction stages separate from Vector IR serialization, preserve security validation, avoid adding user uploads to datasets without explicit review and rights information, and document whether a capability is implemented, experimental, or planned. Please add focused tests for image categories and invalid inputs with every processing change.
