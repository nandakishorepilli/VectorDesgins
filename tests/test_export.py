from types import SimpleNamespace

from vector_engine import renderer
from vector_engine.export import export_pdf, export_png

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><path d="M 0 0 L 20 0 L 20 20 Z" fill="#ff0000"/></svg>'
def test_png_export(monkeypatch):
    monkeypatch.setattr(renderer, "cairosvg", SimpleNamespace(svg2png=lambda **kwargs: b"\x89PNG\r\n\x1a\ncontent"))
    assert export_png(SVG).startswith(b"\x89PNG")


def test_pdf_export(monkeypatch):
    monkeypatch.setattr(renderer, "cairosvg", SimpleNamespace(svg2pdf=lambda **kwargs: b"%PDF-content"))
    assert export_pdf(SVG).startswith(b"%PDF")
