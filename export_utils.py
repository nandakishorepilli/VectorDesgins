"""Pure-Python / wheel-based SVG -> PDF -> PNG export helpers (no CairoSVG/GTK).

SVG remains the unmodified source of truth. Optional dependencies (``svglib``,
``reportlab``, ``pypdfium2``) are imported lazily so missing packages produce
clear, actionable errors rather than breaking application startup or SVG download.
"""
from __future__ import annotations

from io import BytesIO
from math import isfinite
from typing import Any

from vector_engine.validator import VectorValidationError, sanitize_svg

PDF_SIGNATURE = b"%PDF-"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ExportError(RuntimeError):
    """Raised when converting SVG to PDF or PNG fails."""


class ExportDependencyError(ExportError):
    """Raised when optional export packages are not installed."""


def _require_svglib_reportlab() -> tuple[Any, Any]:
    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPDF
    except ImportError as exc:
        raise ExportDependencyError(
            "PDF export requires 'svglib' and 'reportlab'. "
            "Install them with: pip install svglib reportlab"
        ) from exc
    return svg2rlg, renderPDF


def _require_pypdfium2() -> Any:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ExportDependencyError(
            "PNG export requires 'pypdfium2'. "
            "Install it with: pip install pypdfium2"
        ) from exc
    return pdfium


def svg_to_pdf_bytes(svg_content: str) -> bytes:
    """Convert raw SVG XML into vector PDF bytes via ``svglib`` + ``reportlab``."""
    if not isinstance(svg_content, str) or not svg_content.strip():
        raise ValueError("SVG content must be a non-empty string.")
    # Security-check the SVG without mutating the caller's original string.
    try:
        sanitize_svg(svg_content)
    except VectorValidationError as exc:
        raise ExportError(f"Unsafe or invalid SVG rejected before PDF export: {exc}") from exc

    svg2rlg, renderPDF = _require_svglib_reportlab()
    try:
        drawing = svg2rlg(BytesIO(svg_content.encode("utf-8")))
    except Exception as exc:
        raise ExportError(
            f"svglib failed to parse SVG for PDF export: {exc}"
        ) from exc

    if drawing is None:
        raise ExportError(
            "svglib returned no drawable content for the provided SVG."
        )

    try:
        pdf_bytes = renderPDF.drawToString(drawing)
    except Exception as exc:
        raise ExportError(
            f"reportlab failed to render SVG drawing to PDF: {exc}"
        ) from exc

    if not isinstance(pdf_bytes, bytes) or not pdf_bytes.startswith(PDF_SIGNATURE):
        raise ExportError("PDF export did not produce a valid %PDF- document.")
    return pdf_bytes


def pdf_to_png_bytes(pdf_bytes: bytes, scale: float = 3.0) -> bytes:
    """Render page 1 of a PDF byte stream to PNG bytes via ``pypdfium2``."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not bytes(pdf_bytes).startswith(PDF_SIGNATURE):
        raise ValueError("pdf_bytes must be a valid non-empty PDF starting with %PDF-.")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not isfinite(scale) or scale <= 0 or scale > 10:
        raise ValueError("PNG scale must be a finite number greater than 0 and no more than 10.")

    pdfium = _require_pypdfium2()
    pdf_doc = None
    page = None
    bitmap = None
    try:
        pdf_doc = pdfium.PdfDocument(bytes(pdf_bytes))
        if len(pdf_doc) < 1:
            raise ExportError("PDF document contains no pages to render.")
        page = pdf_doc[0]
        bitmap = page.render(scale=float(scale))
        pil_image = bitmap.to_pil()
        out = BytesIO()
        pil_image.save(out, format="PNG")
        png_bytes = out.getvalue()
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"pypdfium2 failed to render PDF to PNG: {exc}") from exc
    finally:
        for obj in (bitmap, page, pdf_doc):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ExportError("PNG export did not produce a valid PNG image.")
    return png_bytes


def build_export_formats(svg_content: str, png_scale: float = 3.0) -> dict[str, bytes]:
    """Return ``{'svg': ..., 'pdf': ..., 'png': ...}`` without modifying ``svg_content``."""
    if not isinstance(svg_content, str) or not svg_content.strip():
        raise ValueError("SVG content must be a non-empty string.")
    svg_bytes = svg_content.encode("utf-8")
    pdf_bytes = svg_to_pdf_bytes(svg_content)
    png_bytes = pdf_to_png_bytes(pdf_bytes, scale=png_scale)
    return {
        "svg": svg_bytes,
        "pdf": pdf_bytes,
        "png": png_bytes,
    }
