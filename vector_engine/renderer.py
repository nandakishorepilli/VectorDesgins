"""Safe preview renderer. SVG remains the source of truth."""
from __future__ import annotations

from math import isfinite

try:
    import cairosvg
except (ImportError, OSError):
    cairosvg = None

from vector_engine.svg_generator import document_to_svg
from vector_engine.validator import sanitize_svg

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PreviewUnavailableError(RuntimeError):
    """Raised when PNG preview rendering is unavailable or fails."""


def is_cairosvg_available() -> bool:
    """Return True when CairoSVG was imported successfully."""
    return cairosvg is not None


def render_preview(svg: str, scale: float = 1.0) -> bytes:
    """Render sanitized SVG to PNG strictly for preview/export use.

    Raises PreviewUnavailableError if CairoSVG is missing or fails instead of
    generating a fake or blank preview image.
    """
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not isfinite(scale) or scale <= 0 or scale > 8:
        raise ValueError("Preview scale must be a finite number greater than 0 and no more than 8.")
    safe_svg = sanitize_svg(svg)
    if cairosvg is None:
        raise PreviewUnavailableError(
            "CairoSVG is not available in this environment. SVG output remains valid, "
            "but PNG preview rendering is unavailable."
        )
    try:
        png = cairosvg.svg2png(bytestring=safe_svg.encode("utf-8"), scale=float(scale))
    except Exception as exc:
        raise PreviewUnavailableError(f"CairoSVG failed to render preview: {exc}") from exc
    if not isinstance(png, bytes) or not png.startswith(PNG_SIGNATURE):
        raise PreviewUnavailableError("CairoSVG did not return valid PNG bytes.")
    return png


def render_document_preview(document: dict, scale: float = 1.0) -> bytes:
    return render_preview(document_to_svg(document), scale)
