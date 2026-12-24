from pathlib import Path
import shutil

import pytest

from learning.feedback import approve_candidate, list_candidates, record_feedback
from learning.registry import ModelRegistry


SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect x="1" y="1" width="10" height="10" fill="#112233"/></svg>'


def workspace(name):
    root = Path(__file__).parent / "dataset_test_workspace" / name
    if root.exists(): shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def test_accept_is_not_a_training_candidate():
    root = workspace("feedback_accept")
    event = record_feedback("A reviewed square", SVG, None, "accepted", "baseline", "none", root)
    assert event["candidate_status"] == "not_candidate"
    assert list_candidates(root) == []


def test_edited_feedback_requires_review_and_can_be_approved():
    root = workspace("feedback_approval")
    event = record_feedback("A reviewed square", SVG, SVG, "edited", "baseline", "none", root / "feedback")
    candidate = list_candidates(root / "feedback")[0]
    sample = approve_candidate(candidate["id"], "Reviewer", "CC0-1.0", root / "dataset", "0.2.0", root / "feedback")
    assert sample["validation_status"] == "validated"
    assert (root / "dataset" / "manifest.json").exists()


def test_registry_requires_passing_review_for_promotion():
    root = workspace("registry")
    checkpoint = root / "v0.1.pt"
    checkpoint.write_bytes(b"local checkpoint placeholder")
    registry = ModelRegistry(root / "registry.json")
    registry.register("v0.1", str(checkpoint), "0.1.0", {"svg_valid_rate": 1}, "run-1")
    with pytest.raises(ValueError): registry.promote("v0.1", "Reviewer", {}, False)
    registry.promote("v0.1", "Reviewer", {"candidate_validity": 1}, True)
    assert registry.active()["version"] == "v0.1"


def test_feedback_rejects_invalid_candidate_id_and_empty_edit():
    root = workspace("feedback_validation")
    with pytest.raises(ValueError):
        record_feedback("A square", SVG, None, "edited", "baseline", "none", root)
    with pytest.raises(ValueError):
        approve_candidate("../registry", "Reviewer", "CC0-1.0", root / "dataset", "0.2.0", root)


def test_registry_rejects_missing_checkpoints_and_candidate_rollback():
    registry = ModelRegistry(workspace("registry_validation") / "registry.json")
    with pytest.raises(ValueError):
        registry.register("v0.1", "missing.pt", "0.1.0", {"svg_valid_rate": 1}, "run-1")
