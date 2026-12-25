from streamlit.testing.v1 import AppTest
from io import BytesIO

from PIL import Image, ImageDraw


def test_app_renders_primary_image_reconstruction_workflow():
    app = AppTest.from_file("../app.py").run(timeout=10)
    assert not app.exception
    assert app.file_uploader
    assert "reconstruct raster images" in app.caption[0].value.lower()
    assert not app.exception


def test_app_reconstructs_uploaded_image():
    image = Image.new("RGB", (48, 32), "white")
    ImageDraw.Draw(image).rectangle((8, 8, 25, 25), fill="red")
    data = BytesIO()
    image.save(data, "PNG")
    app = AppTest.from_file("../app.py").run(timeout=10)
    app.file_uploader[0].upload("logo.png", data.getvalue())
    app.form_submit_button[0].click().run(timeout=10)
    assert not app.exception
    assert app.success
    assert app.selectbox(key="element_choice")
