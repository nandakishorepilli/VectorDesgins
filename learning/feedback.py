"""Append-only feedback and human-review staging for future training samples."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from data.dataset import DATASET_SCHEMA_VERSION, _geometry_fingerprint, generate_manifest, load_samples, svg_to_document
from vector_engine.validator import sanitize_svg


_CANDIDATE_ID = re.compile(r"^[0-9a-f]{16}$")


def _append(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output: output.write(json.dumps(value, ensure_ascii=False) + "\n")


def feedback_history(root: str | Path = "feedback") -> list[dict[str, Any]]:
    path = Path(root) / "feedback.jsonl"
    return [] if not path.exists() else [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def record_feedback(prompt: str, generated_svg: str, corrected_svg: str | None, category: str, model_version: str, dataset_version: str, root: str | Path = "feedback") -> dict[str, Any]:
    if category not in {"accepted", "rejected", "edited"}: raise ValueError("Unsupported feedback category.")
    if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("Feedback requires the original prompt.")
    if not isinstance(model_version, str) or not isinstance(dataset_version, str): raise ValueError("Feedback versions must be text.")
    generated_svg = sanitize_svg(generated_svg)
    if category == "edited":
        if not isinstance(corrected_svg, str) or not corrected_svg.strip():
            raise ValueError("Edited feedback requires a corrected SVG.")
        corrected_svg = sanitize_svg(corrected_svg)
    # A plain accept is feedback, not verified supervision. Candidates require an edit.
    record = {"id": sha256(f"{datetime.now(timezone.utc).isoformat()}:{prompt}".encode()).hexdigest()[:16], "prompt": prompt.strip(), "generated_svg": generated_svg, "corrected_svg": corrected_svg if category == "edited" else None, "category": category, "model_version": model_version, "dataset_version": dataset_version, "timestamp": datetime.now(timezone.utc).isoformat(), "candidate_status": "pending_review" if category == "edited" and corrected_svg else "not_candidate"}
    destination = Path(root); _append(destination / "feedback.jsonl", record)
    if record["candidate_status"] == "pending_review": (destination / "candidates").mkdir(parents=True, exist_ok=True); (destination / "candidates" / f"{record['id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def list_candidates(root: str | Path = "feedback") -> list[dict[str, Any]]:
    directory = Path(root) / "candidates"
    return [] if not directory.exists() else [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]


def approve_candidate(candidate_id: str, reviewer: str, license_note: str, dataset_dir: str | Path, dataset_version: str, root: str | Path = "feedback") -> dict[str, Any]:
    if not isinstance(candidate_id, str) or not _CANDIDATE_ID.fullmatch(candidate_id): raise ValueError("Candidate id is invalid.")
    if not isinstance(reviewer, str) or not isinstance(license_note, str) or not reviewer.strip() or not license_note.strip(): raise ValueError("Approval requires named reviewer and license/rights note.")
    if not isinstance(dataset_version, str) or not dataset_version.strip(): raise ValueError("Approval requires a dataset version.")
    candidate_path = Path(root) / "candidates" / f"{candidate_id}.json"
    if not candidate_path.exists(): raise FileNotFoundError(candidate_path)
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate.get("id") != candidate_id or candidate.get("category") != "edited" or candidate.get("candidate_status") != "pending_review" or not candidate.get("corrected_svg"): raise ValueError("Candidate is not eligible for approval.")
    svg, vector = svg_to_document(candidate["corrected_svg"])
    root_dir = Path(dataset_dir); existing = list(load_samples(root_dir)) if root_dir.exists() else []
    geometry_hash, svg_hash = _geometry_fingerprint(vector), sha256(svg.encode()).hexdigest()
    if any(geometry_hash == item["geometry_sha256"] or svg_hash == item["svg_sha256"] for item in existing): raise ValueError("Candidate duplicates an approved dataset sample.")
    sample_id = f"feedback-{geometry_hash[:16]}"; samples = root_dir / "samples"; samples.mkdir(parents=True, exist_ok=True)
    sample = {"dataset_schema_version": DATASET_SCHEMA_VERSION, "sample_id": sample_id, "description": candidate["prompt"], "description_status": "reviewed_user", "svg_path": f"samples/{sample_id}.svg", "vector_path": f"samples/{sample_id}.json", "source": f"Reviewed user feedback {candidate_id}", "license": license_note.strip(), "license_url": "", "validation_status": "validated", "dataset_version": dataset_version, "svg_sha256": svg_hash, "geometry_sha256": geometry_hash, "vector": vector, "reviewer": reviewer.strip(), "feedback_id": candidate_id}
    (samples / f"{sample_id}.svg").write_text(svg, encoding="utf-8"); (samples / f"{sample_id}.json").write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    candidate["candidate_status"] = "approved"; candidate["approved_by"] = reviewer.strip(); candidate["approved_dataset_version"] = dataset_version; candidate_path.write_text(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    generate_manifest(root_dir, dataset_version); return sample
