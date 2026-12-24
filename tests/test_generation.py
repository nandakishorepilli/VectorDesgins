from editor.svg_editor import editable_elements
from model.baseline import generate_document
from utils.validation import validate_svg
from vector_engine.render import render_svg


def test_wolf_prompt_generates_editable_geometry():
    svg = render_svg(generate_document("Create a minimalist black wolf logo."))
    validate_svg(svg)
    assert "polygon" in svg
    assert editable_elements(svg)


def test_empty_prompt_is_rejected():
    try:
        generate_document("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("An empty vector prompt must be rejected")
