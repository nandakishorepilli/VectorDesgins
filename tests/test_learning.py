import pytest
from pathlib import Path
import shutil

from learning.tokenizer import VectorTokenizer
from learning.train import TrainConfig, train
from vector_engine.validator import validate_document


DOCUMENT = {
    "schema_version": "1.0",
    "canvas": {"width": 256, "height": 256, "view_box": [0, 0, 256, 256]},
    "layers": [{"id": "layer", "name": "Artwork", "shapes": [
        {"id": "circle", "type": "circle", "fill": "#0088ff", "stroke": "#000000", "stroke_width": 2, "cx": 120, "cy": 120, "r": 60},
        {"id": "curve", "type": "path", "fill": "none", "stroke": "#111111", "stroke_width": 3, "commands": [{"cmd": "M", "x": 10, "y": 10}, {"cmd": "Q", "x1": 90, "y1": 20, "x": 120, "y": 100}]}
    ]}],
}


def test_vector_tokenizer_round_trip_preserves_valid_geometry():
    tokenizer = VectorTokenizer.build(["A blue circle with a black curved outline."])
    assert tokenizer.encode_text("A blue circle")[0] == tokenizer.bos_id
    restored = tokenizer.decode_vector(tokenizer.encode_vector(DOCUMENT))
    assert restored["layers"][0]["shapes"][0]["type"] == "circle"
    assert restored["layers"][0]["shapes"][1]["commands"][1]["cmd"] == "Q"
    validate_document(restored)


def test_tokenizer_rejects_invalid_program():
    tokenizer = VectorTokenizer()
    with pytest.raises(ValueError):
        tokenizer.decode_vector([tokenizer.bos_id, tokenizer.eos_id])


def test_training_refuses_empty_dataset_before_torch_is_required():
    # The error remains truthful even on installations where optional torch is absent.
    root = Path(__file__).parent / "dataset_test_workspace" / "empty_ml"
    if root.exists():
        shutil.rmtree(root)
    with pytest.raises(RuntimeError, match="PyTorch|required|No validated"):
        train(TrainConfig(str(root)))
