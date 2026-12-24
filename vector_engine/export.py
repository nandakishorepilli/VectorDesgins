"""Verified SVG exports; SVG remains the source of truth."""
from __future__ import annotations

from vector_engine import renderer
from vector_engine.renderer import PreviewUnavailableError, render_preview
from vector_engine.validator import sanitize_svg

def export_png(svg: str, scale: float = 2) -> bytes:
    return render_preview(svg, scale)

def export_pdf(svg: str) -> bytes:
    safe_svg = sanitize_svg(svg)
    if renderer.cairosvg is None:
        raise PreviewUnavailableError("CairoSVG is not available; PDF export is unavailable. Download the SVG instead.")
    try:
        pdf = renderer.cairosvg.svg2pdf(bytestring=safe_svg.encode("utf-8"))
    except Exception as exc:
        raise PreviewUnavailableError(f"CairoSVG failed to export PDF: {exc}") from exc
    if not isinstance(pdf, bytes) or not pdf.startswith(b"%PDF"):
        raise PreviewUnavailableError("CairoSVG did not return valid PDF bytes.")
    return pdf
