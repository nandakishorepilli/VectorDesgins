# VectorMind AI

VectorMind AI reconstructs existing raster images as editable vector graphics. Upload a signature, logo, drawing, or illustration; the local baseline analyses regions and boundaries, simplifies them into mathematical paths, restores region colours, and produces a validated SVG that can be edited and exported.

`raster image → preprocessing → region/boundary detection → geometry reconstruction → colour regions → editable SVG`

## Why it exists

Raster graphics are difficult to scale or revise. VectorMind AI preserves the visual structure of an existing image as separate, meaningful vector objects rather than turning a text prompt into arbitrary artwork. Prompt-to-vector remains a clearly labelled experimental feature only.

## Supported inputs and current capabilities

- PNG, JPG, JPEG, and WebP uploads, validated for integrity, 15 MB size, 24 megapixels, and the Vector IR canvas limit.
- Auto, signature, logo, and illustration reconstruction strategies. The current strategies tune a common OpenCV baseline; they are not trained category-specific models.
- Local contrast handling, palette clustering, colour-region masks, contour cleanup, polygon simplification, and separate editable SVG paths.
- Original-image and detected-boundary inspection, fill/stroke/geometry/layer edits, safe SVG validation, and SVG/PNG/PDF exports.
- Controlled feedback review and the existing licensed SVG dataset/import pipeline.

The initial baseline favours compact editable paths over pixel-for-pixel tracing. It does not embed the uploaded raster in SVG output.

## Architecture

| Stage | Current implementation |
| --- | --- |
| Ingestion | Pillow verification and explicit size, format, dimension, and pixel limits. |
| Preprocessing | RGBA working copy, contrast normalization, signature-oriented denoising. |
| Structure detection | OpenCV colour clustering, region masks, morphology, contour hierarchy, and noise-area filtering. |
| Geometry reconstruction | Contours are simplified with `approxPolyDP` into strict VectorMind IR path commands (`M/L/Z`), preserving separate regions rather than every source pixel. |
| Colour reconstruction | Each retained spatial region receives its clustered source colour; holes are retained as boundary paths. |
| Vector document | The existing strict IR validator, SVG generator, sanitizer, editor, preview, and export modules remain the system of record. |

The pipeline is deliberately modular. A future segmentation or stroke model can provide masks/boundaries to `reconstruction/` without bypassing geometry fitting, Vector IR validation, or SVG security.

## Mathematical geometry and colour

The baseline samples contours from image regions, removes small fragments, and approximates each contour using a configurable tolerance. This reduces control-point count while retaining perceptually important boundaries. The current baseline emits polygonal paths; the existing Vector IR also supports quadratic/cubic Bézier paths, circles, ellipses, rectangles, and polygons. Curve fitting for signatures and primitive fitting for logos are planned refinements.

Colours are clustered from visible pixels, then assigned to their corresponding masks and reconstructed paths. This preserves colour-region relationships rather than applying an average colour globally. Gradients, complex transparency compositing, and full fill-rule hole semantics are not yet reconstructed.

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

## Status, limitations, and roadmap

Implemented: safe image ingestion; OpenCV baseline reconstruction; spatial colour regions; strict IR/SVG validation; editing; SVG/PNG/PDF exports; feedback review; and controlled dataset tooling.

Partially implemented: category selection is available, but signature stroke continuity, logo primitive fitting, and illustration segmentation share the same baseline rather than specialised pipelines.

Planned: adaptive background removal; Bézier/spline fitting; circle/ellipse detection; nested fill-rule support; pretrained segmentation evaluation; per-object control-point editing; curated paired raster/vector datasets; and evidence-based model evaluation.

## Testing

Run all tests with:

```powershell
.\.venv\Scripts\pytest.exe -q
```

The suite covers geometry and SVG security, exports, dataset/feedback controls, app startup, image validation, and baseline reconstruction. Run the tests locally before reporting a result; actual results are recorded in [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md).

## Contributing

Keep reconstruction stages separate from Vector IR serialization, preserve security validation, avoid adding user uploads to datasets without explicit review and rights information, and document whether a capability is implemented, experimental, or planned. Please add focused tests for image categories and invalid inputs with every processing change.
