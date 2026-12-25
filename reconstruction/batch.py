"""Incremental batch reconstruction runner with SHA-256 + config-hash manifest tracking."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image

from export_utils import PDF_SIGNATURE, svg_to_pdf_bytes
from reconstruction.engine import Strategy, reconstruct_image
from vector_engine.validator import VectorValidationError, sanitize_svg

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"})
ENGINE_SCHEMA_VERSION = "1.0"
ENGINE_REVISION = "2026-12-25-r3-cmd-budget-painter-order"
_DRAWABLE_TAGS = frozenset({"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"})
_PATH_CMD_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]")


@dataclass(frozen=True)
class BatchRunSummary:
    manifest_path: Path
    svg_dir: Path
    total_inputs: int
    completed_count: int
    skipped_count: int
    duplicate_count: int
    failed_count: int
    rows: list[dict[str, Any]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_engine_config_hash(strategy: Strategy = "auto", detail: int = 6) -> str:
    payload = json.dumps(
        {
            "strategy": strategy,
            "detail": int(detail),
            "schema_version": ENGINE_SCHEMA_VERSION,
            "engine_revision": ENGINE_REVISION,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def count_svg_commands(root: ET.Element) -> int:
    """Count total SVG path commands across all drawable elements in ``root``."""
    total = 0
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1].lower()
        if tag == "path":
            d = node.get("d", "")
            total += len(_PATH_CMD_RE.findall(d))
        elif tag in _DRAWABLE_TAGS:
            total += 1
    return total


def _is_valid_pdf(pdf_path: Path) -> tuple[bool, int]:
    """Return ``(valid, byte_size)`` checking that ``pdf_path`` starts with ``%PDF-``."""
    try:
        if not pdf_path.is_file():
            return False, 0
        size = pdf_path.stat().st_size
        if size <= 0:
            return False, 0
        with pdf_path.open("rb") as stream:
            header = stream.read(len(PDF_SIGNATURE))
        return header == PDF_SIGNATURE, size
    except OSError:
        return False, 0


def _write_pdf_from_svg(svg_content: str, pdf_destination: Path) -> tuple[str | None, int, str]:
    """Convert ``svg_content`` to a vector PDF beside the SVG without raising.

    Returns ``(pdf_path_str, pdf_bytes_len, pdf_error_str)``.
    """
    try:
        pdf_bytes_data = svg_to_pdf_bytes(svg_content)
        pdf_destination.write_bytes(pdf_bytes_data)
        return pdf_destination.as_posix(), len(pdf_bytes_data), ""
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
        return None, 0, error_text


def _parse_existing_svg_stats(svg_path: Path) -> tuple[bool, str, int, int, int]:
    """Validate an existing SVG and return (valid, strategy, path_count, command_count, svg_bytes)."""
    try:
        raw_bytes = svg_path.read_bytes()
        raw = raw_bytes.decode("utf-8")
        if not raw.strip():
            return False, "", 0, 0, len(raw_bytes)
        cleaned = sanitize_svg(raw)
        root = ET.fromstring(cleaned)
        strategy = root.get("data-vectormind-strategy", "")
        path_count = sum(
            1
            for node in root.iter()
            if node.tag.rsplit("}", 1)[-1].lower() in _DRAWABLE_TAGS
        )
        attr_paths = int(root.get("data-vectormind-path-count", "0") or 0)
        if path_count == 0 and attr_paths > 0:
            path_count = attr_paths
        command_count = count_svg_commands(root)
        if command_count == 0:
            command_count = int(root.get("data-vectormind-node-count", "0") or 0)
        return True, strategy, path_count, command_count, len(raw_bytes)
    except (OSError, UnicodeDecodeError, ET.ParseError, ValueError, VectorValidationError):
        return False, "", 0, 0, 0


def _load_legacy_summary(summary_csv: Path) -> dict[str, str]:
    if not summary_csv.is_file():
        return {}
    statuses: dict[str, str] = {}
    with summary_csv.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = (row.get("image name") or "").strip()
            status = (row.get("status") or "").strip().lower()
            if name:
                statuses[name] = status
    return statuses


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {
            "schema_version": "1.0",
            "updated_at": "",
            "engine_config": {},
            "items": {},
        }
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), dict):
        raise ValueError(f"Malformed manifest JSON in {manifest_path}")
    return data


def _save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Atomically write ``manifest.json`` via temp file + ``os.replace``."""
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=str(manifest_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, manifest_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_only_list(only_list_path: str | Path) -> set[str]:
    """Load target image stems or filenames from a JSON or TXT file (lowercased)."""
    path = Path(only_list_path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    entries: list[str] = []
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            entries = [str(item) for item in parsed]
        elif isinstance(parsed, dict):
            for key in ("stems", "items", "only", "images"):
                value = parsed.get(key)
                if isinstance(value, list):
                    entries = [str(item) for item in value]
                    break
            else:
                raise ValueError(f"Unsupported JSON structure in only-list: {path}")
        else:
            raise ValueError(f"only-list JSON must be a list or object: {path}")
    else:
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                entries.append(stripped)
    normalized: set[str] = set()
    for item in entries:
        cleaned = item.strip()
        if not cleaned:
            continue
        normalized.add(cleaned.lower())
        normalized.add(Path(cleaned).stem.lower())
    return normalized


def _write_summary_and_worst(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = ["image name", "svg name", "status", "error if any", "path count"]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "image name": row["image_name"],
                "svg name": row["svg_name"] or "",
                "status": row["status"],
                "error if any": row.get("error", ""),
                "path count": row.get("path_count", 0),
            })

    def rank(item: dict[str, Any]) -> tuple[int, int, str]:
        failed = item["status"] == "failure"
        paths = int(item.get("path_count") or 0)
        return (1 if failed else 0, paths, str(item["image_name"]).lower())

    worst = sorted(rows, key=rank, reverse=True)[:10]
    with (run_dir / "worst_cases.txt").open("w", encoding="utf-8") as stream:
        stream.write("Top 10 cases ranked by failure, then path count.\n\n")
        for index, item in enumerate(worst, 1):
            stream.write(f"{index}. {item['image_name']}\n")
            stream.write(f"   status: {item['status']}\n")
            stream.write(f"   svg: {item['svg_name'] or '(none)'}\n")
            stream.write(f"   path_count: {item.get('path_count', 0)}\n")
            if item.get("error"):
                stream.write(f"   error: {item['error']}\n")
            stream.write("\n")


def _seed_existing_items(
    inputs: list[Path],
    svg_dir: Path,
    manifest: dict[str, Any],
    legacy_statuses: dict[str, str],
    engine_config_hash: str,
    strategy: Strategy,
    detail: int,
) -> None:
    """Populate missing manifest records from pre-existing valid SVGs in ``svg_dir``.

    Never fakes a failed or missing SVG as success: only pre-existing non-empty
    SVGs that pass ``sanitize_svg`` (and are not marked ``failure`` in ``summary.csv``)
    are registered as already completed.
    """
    items: dict[str, dict[str, Any]] = manifest["items"]
    for source in inputs:
        item_id = source.name
        if item_id in items:
            continue
        svg_name = f"{source.stem}.svg"
        svg_path = svg_dir / svg_name
        if legacy_statuses.get(item_id) == "failure" or not svg_path.is_file():
            continue
        valid, detected_strategy, path_count, command_count, svg_bytes = _parse_existing_svg_stats(svg_path)
        if not valid:
            continue
        pdf_path = svg_dir / f"{source.stem}.pdf"
        pdf_valid, pdf_size = _is_valid_pdf(pdf_path)
        items[item_id] = {
            "id": item_id,
            "image_name": source.name,
            "input_path": source.as_posix(),
            "svg_name": svg_name,
            "output_path": svg_path.as_posix(),
            "svg_path": svg_path.as_posix(),
            "pdf_path": pdf_path.as_posix() if pdf_valid else None,
            "pdf_bytes": pdf_size if pdf_valid else 0,
            "pdf_error": "",
            "input_sha256": sha256_file(source),
            "engine_config_hash": engine_config_hash,
            "requested_strategy": strategy,
            "detail": detail,
            "strategy": detected_strategy,
            "status": "success",
            "path_count": path_count,
            "command_count": command_count,
            "node_count": command_count,
            "svg_bytes": svg_bytes,
            "runtime_ms": None,
            "source_id": None,
            "error": "",
        }


def run_incremental_batch(
    inputs_dir: str | Path,
    run_dir: str | Path,
    *,
    strategy: Strategy = "auto",
    detail: int = 6,
    max_items: int | None = None,
    resume: bool = True,
    retry_failed: bool = False,
    only_stems: set[str] | None = None,
    write_legacy_reports: bool = True,
) -> BatchRunSummary:
    """Incrementally reconstruct uncompleted images with duplicate & hash-skip tracking."""
    if max_items is not None and max_items < 0:
        raise ValueError("max_items must be non-negative.")

    inputs_root = Path(inputs_dir)
    out_root = Path(run_dir)
    svg_dir = out_root / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"

    engine_config_hash = compute_engine_config_hash(strategy=strategy, detail=detail)
    manifest = _load_manifest(manifest_path) if resume else {
        "schema_version": "1.0",
        "updated_at": "",
        "engine_config": {},
        "items": {},
    }
    manifest["engine_config"] = {
        "strategy": strategy,
        "detail": detail,
        "schema_version": ENGINE_SCHEMA_VERSION,
        "engine_config_hash": engine_config_hash,
    }

    all_inputs = sorted(
        (p for p in inputs_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )
    if only_stems is not None:
        normalized_only = {s.lower() for s in only_stems}
        inputs = [
            p for p in all_inputs
            if p.stem.lower() in normalized_only or p.name.lower() in normalized_only
        ]
    else:
        inputs = all_inputs

    legacy_statuses = _load_legacy_summary(out_root / "summary.csv")
    if resume:
        _seed_existing_items(all_inputs, svg_dir, manifest, legacy_statuses, engine_config_hash, strategy, detail)

    items: dict[str, dict[str, Any]] = manifest["items"]
    # Index already-succeeded canonical entries by (input_sha256, engine_config_hash) -> item_id.
    succeeded_by_hash: dict[tuple[str, str], str] = {}
    for item_id, entry in sorted(items.items(), key=lambda kv: kv[0].lower()):
        if entry.get("status") != "success":
            continue
        out_p = Path(entry.get("output_path") or "")
        if out_p.is_file():
            key = (str(entry.get("input_sha256", "")), str(entry.get("engine_config_hash", "")))
            if key[0] and key[1] and key not in succeeded_by_hash:
                succeeded_by_hash[key] = item_id

    completed_count = 0
    skipped_count = 0
    duplicate_count = 0
    failed_count = 0
    executed_count = 0
    rows: list[dict[str, Any]] = []

    for source in inputs:
        item_id = source.name
        input_hash = sha256_file(source)
        cache_key = (input_hash, engine_config_hash)
        existing = items.get(item_id)

        # 1. Skip if this exact item already succeeded with matching input SHA-256 + engine config hash.
        if (
            existing is not None
            and existing.get("status") == "success"
            and existing.get("input_sha256") == input_hash
            and existing.get("engine_config_hash") == engine_config_hash
            and existing.get("output_path")
            and Path(existing["output_path"]).is_file()
        ):
            valid, _, path_count, command_count, svg_bytes = _parse_existing_svg_stats(Path(existing["output_path"]))
            if valid:
                # Backfill newly added telemetry keys cleanly without overwriting runtime_ms.
                existing.setdefault("command_count", command_count)
                existing.setdefault("svg_bytes", svg_bytes)
                existing.setdefault("runtime_ms", None)
                existing["svg_path"] = existing.get("svg_path") or existing["output_path"]
                existing["path_count"] = path_count
                pdf_destination = svg_dir / f"{source.stem}.pdf"
                pdf_valid, pdf_size = _is_valid_pdf(pdf_destination)
                if pdf_valid:
                    existing["pdf_path"] = pdf_destination.as_posix()
                    existing["pdf_bytes"] = pdf_size
                    existing["pdf_error"] = ""
                elif not existing.get("pdf_error"):
                    try:
                        svg_text = Path(existing["output_path"]).read_text(encoding="utf-8")
                        pdf_path_str, pdf_size_val, pdf_err = _write_pdf_from_svg(svg_text, pdf_destination)
                    except OSError as exc:
                        pdf_path_str, pdf_size_val, pdf_err = None, 0, f"{type(exc).__name__}: {exc}".replace("\n", " ")
                    existing["pdf_path"] = pdf_path_str
                    existing["pdf_bytes"] = pdf_size_val
                    existing["pdf_error"] = pdf_err
                    _save_manifest(manifest_path, manifest)
                skipped_count += 1
                rows.append({**existing, "run_action": "skipped"})
                continue

        # 1b. Skip prior failed items when resuming unless --retry-failed is explicitly set.
        if (
            resume
            and not retry_failed
            and existing is not None
            and existing.get("status") == "failure"
            and existing.get("input_sha256") == input_hash
            and existing.get("engine_config_hash") == engine_config_hash
        ):
            skipped_count += 1
            rows.append({**existing, "run_action": "skipped_failed"})
            continue

        # 2. If exact SHA-256 matches a different already-succeeded item, mark duplicate_of (never fake/copy).
        canonical_id = succeeded_by_hash.get(cache_key)
        if canonical_id is not None and canonical_id != item_id:
            dup_entry = {
                "id": item_id,
                "image_name": source.name,
                "input_path": source.as_posix(),
                "svg_name": None,
                "output_path": None,
                "svg_path": None,
                "pdf_path": None,
                "pdf_bytes": 0,
                "pdf_error": "",
                "input_sha256": input_hash,
                "engine_config_hash": engine_config_hash,
                "requested_strategy": strategy,
                "detail": detail,
                "strategy": items[canonical_id].get("strategy", ""),
                "status": "duplicate_of",
                "source_id": canonical_id,
                "path_count": 0,
                "command_count": 0,
                "node_count": 0,
                "svg_bytes": 0,
                "runtime_ms": 0.0,
                "error": "",
            }
            items[item_id] = dup_entry
            duplicate_count += 1
            rows.append({**dup_entry, "run_action": "duplicate_of"})
            _save_manifest(manifest_path, manifest)
            continue

        # Respect --max-items limit on newly executed reconstructions.
        if max_items is not None and executed_count >= max_items:
            break

        # 3. Run the actual VectorMind AI reconstruction pipeline on remaining items.
        svg_name = f"{source.stem}.svg"
        destination = svg_dir / svg_name
        t0 = time.perf_counter()
        executed_count += 1
        try:
            with Image.open(source) as opened:
                image = opened.copy()
            result = reconstruct_image(image, strategy=strategy, detail=detail)
            svg_bytes_data = result.svg.encode("utf-8")
            destination.write_bytes(svg_bytes_data)
            pdf_destination = svg_dir / f"{source.stem}.pdf"
            pdf_path_str, pdf_bytes_len, pdf_error = _write_pdf_from_svg(result.svg, pdf_destination)
            runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            command_count = result.node_count
            try:
                command_count = count_svg_commands(ET.fromstring(result.svg))
            except ET.ParseError:
                pass
            entry = {
                "id": item_id,
                "image_name": source.name,
                "input_path": source.as_posix(),
                "svg_name": svg_name,
                "output_path": destination.as_posix(),
                "svg_path": destination.as_posix(),
                "pdf_path": pdf_path_str,
                "pdf_bytes": pdf_bytes_len,
                "pdf_error": pdf_error,
                "input_sha256": input_hash,
                "engine_config_hash": engine_config_hash,
                "requested_strategy": strategy,
                "detail": detail,
                "strategy": result.strategy,
                "status": "success",
                "path_count": result.svg_path_count,
                "command_count": command_count,
                "node_count": result.node_count,
                "svg_bytes": len(svg_bytes_data),
                "runtime_ms": runtime_ms,
                "source_id": None,
                "error": "",
            }
            items[item_id] = entry
            succeeded_by_hash[cache_key] = item_id
            completed_count += 1
            rows.append({**entry, "run_action": "completed"})
        except Exception as exc:
            runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            error_text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
            entry = {
                "id": item_id,
                "image_name": source.name,
                "input_path": source.as_posix(),
                "svg_name": svg_name,
                "output_path": None,
                "svg_path": None,
                "pdf_path": None,
                "pdf_bytes": 0,
                "pdf_error": "",
                "input_sha256": input_hash,
                "engine_config_hash": engine_config_hash,
                "requested_strategy": strategy,
                "detail": detail,
                "strategy": "",
                "status": "failure",
                "path_count": 0,
                "command_count": 0,
                "node_count": 0,
                "svg_bytes": 0,
                "runtime_ms": runtime_ms,
                "source_id": None,
                "error": error_text,
            }
            items[item_id] = entry
            failed_count += 1
            rows.append({**entry, "run_action": "failed"})

        # Persist manifest atomically after each item so interrupted batches resume cleanly.
        _save_manifest(manifest_path, manifest)

    _save_manifest(manifest_path, manifest)
    if write_legacy_reports:
        all_manifest_rows = [
            items[name]
            for name in sorted(items.keys(), key=lambda s: s.lower())
        ]
        _write_summary_and_worst(out_root, all_manifest_rows)

    return BatchRunSummary(
        manifest_path=manifest_path,
        svg_dir=svg_dir,
        total_inputs=len(inputs),
        completed_count=completed_count,
        skipped_count=skipped_count,
        duplicate_count=duplicate_count,
        failed_count=failed_count,
        rows=rows,
    )


def format_summary_table(summary: BatchRunSummary) -> str:
    lines = [
        f"Total inputs: {summary.total_inputs}",
        f"Completed (newly reconstructed): {summary.completed_count}",
        f"Skipped (already succeeded / prior failed): {summary.skipped_count}",
        f"Duplicate of existing: {summary.duplicate_count}",
        f"Failed: {summary.failed_count}",
        f"Manifest: {summary.manifest_path.as_posix()}",
        "",
        "| Image | Action | Status | Strategy | Paths | Commands | SVG Bytes | PDF Bytes | Runtime (ms) | Output / Source ID |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary.rows:
        target = row.get("output_path") or (
            f"duplicate_of:{row['source_id']}" if row.get("source_id") else (row.get("error") or "-")
        )
        rt = row.get("runtime_ms")
        rt_text = f"{rt:.1f}" if isinstance(rt, (int, float)) else "-"
        pdf_cell = str(row.get("pdf_bytes", 0)) if not row.get("pdf_error") else f"ERR"
        lines.append(
            f"| {row['image_name']} | {row['run_action']} | {row['status']} | "
            f"{row.get('strategy') or '-'} | {row.get('path_count', 0)} | "
            f"{row.get('command_count', row.get('node_count', 0))} | "
            f"{row.get('svg_bytes', 0)} | {pdf_cell} | {rt_text} | {target} |"
        )
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Incremental VectorMind AI batch reconstruction runner")
    parser.add_argument("--inputs", default="benchmarks/suite_1/inputs")
    parser.add_argument("--run-dir", default="benchmarks/suite_1/runs/run_1")
    parser.add_argument("--strategy", default="auto", choices=("auto", "signature", "logo", "illustration"))
    parser.add_argument("--detail", type=int, default=6)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--retry-failed", action="store_true", default=False)
    parser.add_argument("--only-list", default=None)
    args = parser.parse_args()

    only_stems = load_only_list(args.only_list) if args.only_list else None
    summary = run_incremental_batch(
        args.inputs,
        args.run_dir,
        strategy=args.strategy,
        detail=args.detail,
        max_items=args.max_items,
        resume=args.resume,
        retry_failed=args.retry_failed,
        only_stems=only_stems,
    )
    print(format_summary_table(summary))


if __name__ == "__main__":
    main()
