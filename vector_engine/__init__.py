"""Mathematical geometry, strict JSON IR, SVG generation, and safe export."""

from vector_engine.svg_generator import document_to_svg
from vector_engine.validator import VectorValidationError, validate_document

__all__ = ["VectorValidationError", "document_to_svg", "validate_document"]
