# VectorMind JSON Vector IR 1.0

The mathematical vector engine accepts a strict JSON object, not arbitrary SVG. All values are absolute canvas coordinates; SVG is generated only after validation.

## Role in image reconstruction

The IR is the trusted output boundary for the raster reconstruction pipeline. `reconstruction/engine.py` supplies colour-region contour paths to this schema after image analysis; it never inserts the raster image into SVG. The baseline currently emits simplified `M/L/Z` contour paths, while future signature/shape fitting may emit the already-supported `Q`, `C`, circles, ellipses, rectangles, and polygons. Every producer, including a future model, must validate before rendering.

```json
{
  "schema_version": "1.0",
  "title": "Bezier mark",
  "canvas": {"width": 512, "height": 512, "view_box": [0, 0, 512, 512]},
  "layers": [
    {
      "id": "foreground",
      "name": "Foreground",
      "visible": true,
      "shapes": [
        {
          "id": "curve",
          "type": "path",
          "fill": "none",
          "stroke": "#111111",
          "stroke_width": 4,
          "commands": [
            {"cmd": "M", "x": 40, "y": 256},
            {"cmd": "C", "x1": 120, "y1": 20, "x2": 392, "y2": 492, "x": 472, "y": 256}
          ]
        }
      ]
    }
  ],
  "relationships": [{"from": "curve", "to": "other-shape", "kind": "align"}]
}
```

Supported shape `type` values are `circle`, `ellipse`, `rect`, `polygon`, and `path`. A shape always has `id`, `fill`, `stroke`, and `stroke_width`. Paints are `none`, `#RGB`, or `#RRGGBB` only. Paths support absolute `M`, `L`, `Q`, `C`, and `Z`; the first command must be `M` and no command may follow `Z`.

Layers preserve z-order and layer/shape `id` values must be globally unique across the entire document. Optional `parent_id`, `related_to`, and document-level `relationships` reference declared shape ids only, and `parent_id` chains must be acyclic. `canvas.view_box` requires four finite numbers with positive width and height.

The validator enforces strict JSON parsing (no duplicate object keys, no `NaN`/`Infinity`/`-Infinity` constants, bounded input size and nesting), rejects unknown fields, booleans masquerading as numbers, XML control characters in text fields, non-finite or excessive coordinates, duplicate ids, unsafe colors, malformed paths, scripts, SVG event handlers, DTD/entity declarations, non-XML processing instructions, unsafe `style` values, disallowed SVG elements (strict element allowlist), and external SVG resource references.

## Implemented modules

- `vector_engine/geometry.py` — validated finite primitives: `Point`, `Line`, `Circle`, `Ellipse`, `Rectangle`, `Polygon`, `polygon_area`, scale-aware `are_collinear`, and monotonic `is_between_collinear`.
- `vector_engine/bezier.py` — quadratic and cubic evaluation, `quadratic_control_from_midpoint`, exact degree elevation (`cubic_controls_from_quadratic`), De Casteljau subdivision (`split_quadratic`, `split_cubic`), derivatives, flatness check, and degenerate-curve validators.
- `vector_engine/path_generator.py` — validated `format_number`, `path_data`, `path_from_document`, and `M/L/Q/C/Z` command builders (`line_commands`, `rect_commands`, `polygon_commands`, `quadratic_commands`, `cubic_commands`).
- `vector_engine/validator.py` — strict JSON IR validation (`validate_document`, `validate_path_commands`) and allowlist-based SVG sanitization (`sanitize_svg`).
- `vector_engine/svg_generator.py` — direct layered SVG generation (`document_to_svg`) with `xmlns="http://www.w3.org/2000/svg"`, `viewBox`, paint attributes, `data-parent-id`, `data-related-to`, and root `data-vectormind-relationships` JSON metadata (no raster intermediates).
- `vector_engine/optimizer.py` — lossless-by-default safe optimization (`optimize_document`): removes zero-length duplicate and monotonic collinear `L` nodes, redundant closing `L` before `Z`, and consecutive/closing duplicate polygon vertices while preserving foldbacks, lone dots, `Q`/`C` curves, and tiny positive dimensions.
- `vector_engine/renderer.py` — preview-only PNG renderer (`render_preview`, `render_document_preview`, `is_cairosvg_available`). Always sanitizes SVG first; raises `PreviewUnavailableError` when CairoSVG is missing, fails, or returns invalid PNG bytes instead of producing fake or blank previews.

## Current status and limitations

- Use `vector_engine.validate_document()` before `vector_engine.document_to_svg()` (which also re-validates and sanitizes).
- `renderer.render_preview()` is strictly for preview/export and never participates in vector generation. CairoSVG is not installed in the current Windows environment, so `render_preview()` raises `PreviewUnavailableError` as designed until CairoSVG/Cairo is installed.
- Part 1 `vector_engine/render.py` and `vector_engine/export.py` remain preserved for existing app compatibility (`app.py` and `tests/test_export.py`).
- No datasets, ML training, or external AI APIs are included in this phase.
