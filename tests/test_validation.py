from io import BytesIO
from PIL import Image
import pytest
from utils.validation import ValidationError, validate_upload, validate_svg

def png_bytes():
    buf = BytesIO(); Image.new("RGB", (20, 20), "red").save(buf, "PNG"); return buf.getvalue()

def test_valid_upload(): assert validate_upload("icon.png", png_bytes()).size == (20, 20)
def test_reject_extension():
    with pytest.raises(ValidationError): validate_upload("bad.gif", png_bytes())
def test_reject_unsafe_svg():
    with pytest.raises(ValidationError): validate_svg("<svg><script>alert(1)</script></svg>")


def test_reject_svg_event_handler():
    with pytest.raises(ValidationError):
        validate_svg('<svg onload="alert(1)"><path d="M 0 0"/></svg>')
