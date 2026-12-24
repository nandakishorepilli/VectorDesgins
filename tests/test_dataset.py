import json
from pathlib import Path
import shutil

import pytest

from data.dataset import assign_splits, generate_manifest, import_svgs, load_samples, svg_to_document


SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50"><g id="base"><rect x="10" y="5" width="30" height="20" fill="#ABC" stroke="none"/></g><path d="M 0 0 L 100 50" fill="none" stroke="#000000" stroke-width="2"/></svg>'''


def metadata(description="A reviewed rectangle with a diagonal line."):
    return {"art.svg": {"description": description, "description_status": "reviewed_manual", "source": "Test creator", "license": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/"}}


def test_svg_extraction_and_geometry_normalization():
    safe, document = svg_to_document(SVG)
    assert "<svg" in safe
    assert document["canvas"]["width"] == 256
    # Original 100-wide art is scaled by 2.56 and remains layered.
    assert document["layers"][0]["shapes"][0]["commands"][1]["x"] == 256
    assert document["layers"][1]["shapes"][0]["width"] == 76.8


def _workspace(name):
    root = Path(__file__).parent / "dataset_test_workspace" / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def test_import_manifest_loading_and_deduplication():
    root = _workspace("import")
    source, dataset, meta = root / "source", root / "dataset", root / "metadata.json"
    source.mkdir()
    (source / "art.svg").write_text(SVG, encoding="utf-8")
    meta.write_text(json.dumps(metadata()), encoding="utf-8")
    reports = import_svgs(source, dataset, meta, "0.1.0")
    assert reports[0].status == "validated"
    samples = list(load_samples(dataset))
    assert samples[0]["description"].startswith("A reviewed")
    assert samples[0]["license"] == "CC0-1.0"
    manifest = generate_manifest(dataset, "0.1.0")
    assert manifest["statistics"]["total_validated"] == 1
    assert (dataset / "training.jsonl").exists()
    assert import_svgs(source, dataset, meta, "0.1.0")[0].status == "rejected"


def test_invalid_unsafe_or_unreviewed_svg_is_reported():
    root = _workspace("invalid")
    source, dataset, meta = root / "source", root / "dataset", root / "metadata.json"
    source.mkdir()
    (source / "art.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>', encoding="utf-8")
    meta.write_text(json.dumps(metadata()), encoding="utf-8")
    report = import_svgs(source, dataset, meta, "0.1.0")[0]
    assert report.status == "rejected"
    assert (dataset / "validation-report.json").exists()
    (source / "art.svg").write_text(SVG, encoding="utf-8")
    bad = metadata(); bad["art.svg"]["description_status"] = "filename"
    meta.write_text(json.dumps(bad), encoding="utf-8")
    assert import_svgs(source, dataset, meta, "0.1.0")[0].status == "rejected"


def test_splits_keep_geometry_family_together():
    shared = "a" * 64
    samples = [{"sample_id": "one", "geometry_sha256": shared}, {"sample_id": "two", "geometry_sha256": shared}]
    assert len({item["split"] for item in assign_splits(samples)}) == 1


def test_rejects_relative_path_and_transform():
    with pytest.raises(Exception):
        svg_to_document('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><path d="m 0 0 l 1 1"/></svg>')
    with pytest.raises(Exception):
        svg_to_document('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect transform="scale(2)" width="2" height="2"/></svg>')
