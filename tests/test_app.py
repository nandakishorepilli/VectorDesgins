from streamlit.testing.v1 import AppTest


def test_app_renders_and_generates_a_draft():
    app = AppTest.from_file("../app.py").run(timeout=10)
    assert not app.exception
    app.text_input[0].set_value("Create a minimalist black wolf logo")
    app.button[0].click().run(timeout=10)
    assert not app.exception
    assert app.success
