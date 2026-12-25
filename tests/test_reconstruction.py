from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from reconstruction.engine import reconstruct_image
from utils.validation import ValidationError, validate_upload
from vector_engine.validator import validate_document


def logo_image() -> Image.Image:
    image = Image.new("RGBA", (120, 80), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 15, 55, 65), fill="#e63946")
    draw.ellipse((65, 15, 110, 60), fill="#457b9d")
    return image


def test_reconstructs_coloured_regions_as_valid_editable_ir():
    result = reconstruct_image(logo_image(), "logo", detail=6)
    document = validate_document(result.document)
    shapes = document["layers"][0]["shapes"]
    assert result.strategy == "logo"
    assert result.region_count == len(shapes)
    assert len(shapes) >= 2
    assert all(shape["type"] == "path" for shape in shapes)
    assert "<path" in result.svg


def test_signature_strategy_produces_vector_regions():
    image = Image.new("RGBA", (160, 80), "white")
    ImageDraw.Draw(image).line([(15, 50), (45, 20), (70, 58), (120, 30)], fill="black", width=7)
    result = reconstruct_image(image, "signature", detail=7)
    assert result.strategy == "signature"
    assert result.region_count >= 1


def test_reconstruction_detail_is_bounded():
    with pytest.raises(ValueError, match="Detail"):
        reconstruct_image(logo_image(), detail=11)


def test_upload_rejects_canvas_dimension_over_ir_limit():
    data = BytesIO()
    Image.new("RGB", (16_385, 1), "white").save(data, "PNG")
    with pytest.raises(ValidationError, match="dimensions"):
        validate_upload("wide.png", data.getvalue())
