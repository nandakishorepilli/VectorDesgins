"""VectorMind AI image-to-editable-vector application."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import streamlit as st

from ai_advisor import (
    PROVIDERS as AI_PROVIDERS,
    advise_reconstruction,
    load_local_env,
    propose_repair_plan,
    resolve_provider,
)
from editor.svg_editor import editable_elements, editable_layers, edit_layers, edit_svg
from export_utils import ExportError, pdf_to_png_bytes, svg_to_pdf_bytes
from svg_repair import apply_repair_plan, summarize_svg_diff, svg_content_hash
from learning.feedback import approve_candidate, list_candidates, record_feedback
from learning.inference import generate as model_generate
from learning.registry import ModelRegistry
from legacy_raster.image_upload import load_upload
from model.baseline import generate_document
from reconstruction.engine import ReconstructionResult, reconstruct_image
from vector_engine.export import export_pdf, export_png
from vector_engine.render import render_svg
from vector_engine.validator import sanitize_svg

load_local_env()
st.set_page_config(page_title="VectorMind AI — Image to vector", page_icon=":material/gesture:", layout="wide")
REGISTRY = ModelRegistry()
for key, value in {
    "svg": None,
    "original_svg": None,
    "source_label": "",
    "reconstruction_source": "",
    "reconstruction_telemetry": None,
    "model_error": None,
    "original_image": None,
    "boundary_preview": None,
    "approved_svg_hash": None,
    "last_approved_svg": None,
    "ai_review_result": None,
    "ai_repair_report": None,
}.items():
    st.session_state.setdefault(key, value)


def dataset_stats() -> dict:
    manifests = list(Path("datasets").rglob("manifest.json")) if Path("datasets").exists() else []
    return {
        "versions": len(manifests),
        "validated": sum(
            json.loads(path.read_text(encoding="utf-8")).get("statistics", {}).get("total_validated", 0)
            for path in manifests
        ),
    }


def _telemetry_from_result(result: ReconstructionResult) -> dict:
    return {
        "mode": result.source_mode,
        "strategy": result.strategy,
        "region_count": result.region_count,
        "svg_path_count": result.svg_path_count,
        "node_count": result.node_count,
        "curve_segment_count": result.curve_segment_count,
        "layer_counts": dict(result.layer_counts),
        "canvas_size": list(result.canvas_size),
        "view_box": list(result.view_box),
        "label": f"{result.strategy} baseline · {result.region_count} regions · {result.svg_path_count} paths",
    }


def generate_experimental(prompt: str) -> tuple[str, str, str | None]:
    """Preserved secondary prompt experiment; it is not the product workflow."""
    active = REGISTRY.active()
    if active and Path(active["checkpoint_path"]).is_file():
        try:
            result = model_generate(prompt, active["checkpoint_path"], device="cpu")
            return result["svg"], active["version"], None
        except Exception as exc:
            return render_svg(generate_document(prompt)), "rule-based-baseline", f"Experimental model output was rejected: {exc}"
    return render_svg(generate_document(prompt)), "rule-based-baseline", None


def set_reconstruction(
    svg: str,
    label: str,
    source: str,
    *,
    telemetry: dict | None = None,
    original_image=None,
    boundary_preview=None,
) -> None:
    st.session_state.svg = sanitize_svg(svg)
    st.session_state.original_svg = st.session_state.svg
    st.session_state.source_label = label
    st.session_state.reconstruction_source = source
    st.session_state.reconstruction_telemetry = telemetry
    st.session_state.original_image = original_image
    st.session_state.boundary_preview = boundary_preview
    st.session_state.approved_svg_hash = None
    st.session_state.last_approved_svg = None
    st.session_state.ai_review_result = None
    st.session_state.ai_repair_report = None
    st.session_state.model_error = None


def _current_svg_path_count(svg: str | None) -> int:
    if not svg:
        return 0
    return len(editable_elements(svg))


st.title("VectorMind AI")
st.caption("Reconstruct raster images into editable mathematical vector graphics. Local processing only; SVG output is validated before editing or export.")
active_model, stats = REGISTRY.active(), dataset_stats()

with st.container(border=True):
    st.subheader("1. Upload and reconstruct an image")
    with st.form("reconstruction_form"):
        upload = st.file_uploader("Raster image", type=["png", "jpg", "jpeg", "webp"], help="PNG, JPG, JPEG, or WebP; maximum 15 MB and 24 megapixels.")
        strategy = st.selectbox("Reconstruction strategy", ["auto", "signature", "logo", "illustration"], format_func=lambda option: option.title())
        detail = st.slider("Geometry detail", min_value=1, max_value=10, value=6, help="Higher detail preserves more contours and creates more editable paths.")
        submitted = st.form_submit_button("Reconstruct vector", type="primary", icon=":material/polyline:", width="stretch")
    if submitted:
        if upload is None:
            st.error("Upload a raster image before starting reconstruction.")
        else:
            try:
                uploaded = load_upload(upload)
                with st.spinner("Analyzing regions, boundaries, geometry, and colours…"):
                    result = reconstruct_image(uploaded.image, strategy, detail)
                telemetry = _telemetry_from_result(result)
                set_reconstruction(
                    result.svg,
                    uploaded.name,
                    telemetry["label"],
                    telemetry=telemetry,
                    original_image=uploaded.image,
                    boundary_preview=result.boundary_preview,
                )
                st.success(
                    f"Reconstructed {telemetry['region_count']} editable regions "
                    f"({telemetry['svg_path_count']} SVG paths) using the {telemetry['strategy']} strategy."
                )
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

with st.expander("Experimental prompt-to-vector", icon=":material/science:"):
    st.caption("This retained experiment is separate from image reconstruction and does not define VectorMind AI's primary workflow.")
    with st.form("experimental_generation_form"):
        prompt = st.text_input("Experimental design description", placeholder="Create a simple geometric mark.")
        generate = st.form_submit_button("Generate experimental draft", icon=":material/auto_awesome:")
    if generate:
        try:
            svg, source, warning = generate_experimental(prompt)
            path_count = _current_svg_path_count(svg)
            telemetry = {
                "mode": "experimental_prompt",
                "strategy": source,
                "region_count": path_count,
                "svg_path_count": path_count,
                "node_count": 0,
                "curve_segment_count": 0,
                "layer_counts": {},
                "canvas_size": [],
                "view_box": [],
                "label": f"Experimental {source} · {path_count} paths",
            }
            set_reconstruction(svg, prompt, telemetry["label"], telemetry=telemetry)
            st.session_state.model_error = warning
            st.success("Generated an experimental editable draft.")
        except ValueError as exc:
            st.error(str(exc))

# Render sidebar telemetry strictly AFTER form handlers update session_state so the
# banner, sidebar readout, and SVG export metadata always reflect the same result.
with st.sidebar:
    st.subheader("Local status")
    current_telemetry = st.session_state.reconstruction_telemetry
    live_path_count = _current_svg_path_count(st.session_state.svg)
    if current_telemetry:
        st.write(f"**Strategy:** {current_telemetry['strategy']}")
        st.write(f"**Editable regions:** {current_telemetry['region_count']}")
        st.write(f"**SVG paths (live):** {live_path_count}")
        if current_telemetry.get("node_count"):
            st.write(f"**Path commands:** {current_telemetry['node_count']} ({current_telemetry['curve_segment_count']} curves)")
        if current_telemetry.get("layer_counts"):
            layer_summary = ", ".join(f"{name}: {count}" for name, count in current_telemetry["layer_counts"].items())
            st.write(f"**Layers:** {layer_summary}")
        st.write(f"**Reconstruction:** {current_telemetry['label']}")
    else:
        st.write(f"**Reconstruction:** {st.session_state.reconstruction_source or 'Not started'}")
    st.write(f"**Experimental model:** {active_model['version'] if active_model else 'No promoted model'}")
    st.write(f"**Reviewed vector samples:** {stats['validated']}")
    st.info("The primary pipeline uses image analysis, ink/fill separation, corner-aware Bezier fitting, and interior colour sampling. No trained image model is claimed or required.")

if not st.session_state.svg:
    st.info("Upload an image to begin image-to-editable-vector reconstruction.")
    st.stop()
if st.session_state.model_error:
    st.warning(st.session_state.model_error)

if st.session_state.original_image is not None:
    original, boundaries = st.columns(2)
    with original:
        st.subheader("Original image")
        st.image(st.session_state.original_image, alt="Original raster image selected for vector reconstruction")
    with boundaries:
        st.subheader("Detected boundaries")
        st.image(st.session_state.boundary_preview, alt="Detected contour boundaries used to create editable vector regions")

left, right = st.columns((3, 2), vertical_alignment="top")
with left:
    st.subheader("2. Editable vector reconstruction")
    try:
        st.image(export_png(st.session_state.svg, 1), alt="Current editable SVG reconstruction")
    except Exception as exc:
        st.warning(f"Preview unavailable: {exc}")
        st.code(st.session_state.svg, language="xml")
    if st.button("Reset edits", icon=":material/restart_alt:"):
        st.session_state.svg = st.session_state.original_svg
        st.rerun()
with right:
    st.subheader("3. Inspect and edit")
    elements = editable_elements(st.session_state.svg)
    if elements:
        choice = st.selectbox("Select vector object", list(range(len(elements))), format_func=lambda i: f"#{i + 1} · {elements[i]['tag']}", key="element_choice")
        selected = elements[choice]
        with st.form("element_editor", border=True):
            fill = st.color_picker("Fill colour", selected["fill"] if selected["fill"].startswith("#") else "#111111")
            stroke = st.color_picker("Stroke colour", selected["stroke"] if selected["stroke"].startswith("#") else "#111111")
            stroke_width = st.number_input("Stroke width", min_value=0.0, value=float(selected["stroke_width"] or 0), step=0.5)
            visible = st.checkbox("Object visible", selected["visible"])
            geometry = st.text_area("Path or coordinate attributes (JSON object)", value=json.dumps(selected["geometry"]), help="Edit supported d, points, x, y, width, height, cx, cy, r, rx, or ry values. Invalid SVG is rejected.")
            apply_edit = st.form_submit_button("Apply object changes", icon=":material/edit:")
        if apply_edit:
            try:
                change = json.loads(geometry)
                change.update({"fill": fill, "stroke": stroke, "stroke-width": stroke_width, "visible": visible})
                st.session_state.svg = edit_svg(st.session_state.svg, {choice: change})
                st.success("Applied validated vector edit.")
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Edit rejected: {exc}")
    layers = editable_layers(st.session_state.svg)
    if layers:
        with st.form("layer_editor", border=True):
            visibility = {layer["index"]: st.checkbox(f"Show {layer['name']}", layer["visible"], key=f"layer_{layer['index']}") for layer in layers}
            if st.form_submit_button("Apply layer visibility", icon=":material/layers:"):
                st.session_state.svg = edit_layers(st.session_state.svg, visibility)
                st.success("Applied validated layer visibility.")

st.subheader("4. Export")
_raw_label = (st.session_state.source_label or "").strip()
_export_stem = Path(_raw_label).stem if _raw_label else "vectormind-reconstruction"
_export_stem = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in _export_stem).strip() or "vectormind-reconstruction"
_svg_output = st.session_state.svg
_svg_bytes = _svg_output.encode("utf-8")
_svg_hash = svg_content_hash(_svg_output)
_is_approved = st.session_state.approved_svg_hash == _svg_hash

_pdf_bytes: bytes | None = None
_png_bytes: bytes | None = None
_preview_png_bytes: bytes | None = None
_export_error: str | None = None
try:
    _pdf_bytes = svg_to_pdf_bytes(_svg_output)
    _png_bytes = pdf_to_png_bytes(_pdf_bytes, scale=3.0)
    _preview_png_bytes = _png_bytes
except (ExportError, ValueError) as exc:
    _export_error = str(exc)

# Always show the generated SVG preview (inline SVG + export_utils PNG fallback, no CairoSVG).
_svg_b64 = base64.b64encode(_svg_bytes).decode("ascii")
preview_left, preview_right = st.columns(2)
with preview_left:
    st.caption("Inline SVG preview")
    st.markdown(
        f'<div style="background:#ffffff;border:1px solid #d0d7de;border-radius:8px;padding:8px;text-align:center;">'
        f'<img src="data:image/svg+xml;base64,{_svg_b64}" alt="Inline SVG export preview" '
        f'style="max-width:100%;max-height:360px;object-fit:contain;"/>'
        f'</div>',
        unsafe_allow_html=True,
    )
with preview_right:
    st.caption("PNG preview (export_utils)")
    if _preview_png_bytes is not None:
        st.image(_preview_png_bytes, alt="PNG export preview generated via svglib, reportlab, and pypdfium2")
    else:
        st.info("PNG preview unavailable — inspect the inline SVG preview on the left.")

with st.expander("Optional AI review advisor (read-only critique)", icon=":material/psychology:"):
    st.caption("Critiques reconstruction telemetry and suggests parameter tweaks. Never modifies raw SVG output.")
    ai_provider = st.selectbox(
        "AI advisor provider",
        list(AI_PROVIDERS),
        index=0,
        key="ai_advisor_provider",
        help="Reads GEMINI_API_KEY/GOOGLE_API_KEY or GROQ_API_KEY from the environment. Disabled cleanly if unset.",
    )
    resolved_ai, ai_reason = resolve_provider(ai_provider)
    if resolved_ai is None:
        st.info(ai_reason)
    else:
        st.caption(f"Ready: will use `{resolved_ai}` when requested.")
    if st.button("Analyze reconstruction", disabled=(resolved_ai is None), icon=":material/auto_awesome:", key="run_ai_advisor"):
        advisor_metrics = dict(st.session_state.reconstruction_telemetry or {})
        advisor_metrics["live_svg_path_count"] = _current_svg_path_count(_svg_output)
        advisor_metrics["svg_bytes"] = len(_svg_bytes)
        with st.spinner(f"Requesting read-only critique from {resolved_ai}…"):
            st.session_state.ai_review_result = advise_reconstruction(
                advisor_metrics,
                provider=ai_provider,
                image_name=_export_stem,
            ).to_dict()
    ai_res = st.session_state.ai_review_result
    if ai_res:
        if ai_res.get("status") == "ok":
            st.success(f"**{ai_res.get('provider')}** ({ai_res.get('model')}): {ai_res.get('summary')}")
            if ai_res.get("issues"):
                st.write("**Likely issues:**")
                for issue in ai_res["issues"]:
                    st.write(f"- {issue}")
            if ai_res.get("suggestions"):
                st.write("**Suggested parameter tweaks:**")
                for suggestion in ai_res["suggestions"]:
                    st.write(f"- {suggestion}")
        elif ai_res.get("status") == "disabled":
            st.info(ai_res.get("summary") or "AI review disabled.")
        else:
            st.warning(ai_res.get("summary") or f"AI review error: {ai_res.get('error')}")

    st.divider()
    apply_ai_repair_enabled = st.toggle(
        "Apply AI-suggested repair (keep/rollback)",
        value=False,
        key="apply_ai_repair_toggle",
        help="Proposes up to 3 bounded, allowlisted operations (stroke_bleed, close_subpaths, promote_ink_order). Invalid candidates automatically roll back and still require preview approval before download.",
    )
    if apply_ai_repair_enabled:
        if st.button("Propose & apply bounded repair", disabled=(resolved_ai is None), icon=":material/build:", key="run_ai_repair"):
            repair_stats = dict(st.session_state.reconstruction_telemetry or {})
            repair_stats["live_svg_path_count"] = _current_svg_path_count(_svg_output)
            repair_stats["svg_bytes"] = len(_svg_bytes)
            notes = ""
            if st.session_state.ai_review_result and st.session_state.ai_review_result.get("status") == "ok":
                notes = str(st.session_state.ai_review_result.get("summary") or "")
            with st.spinner(f"Proposing bounded repair via {resolved_ai}…"):
                plan = propose_repair_plan(repair_stats, review_notes=notes, provider=ai_provider)
            repaired_svg, repair_report = apply_repair_plan(_svg_output, plan)
            repair_report["plan_status"] = plan.get("status")
            repair_report["plan_operations"] = plan.get("operations", [])
            if repair_report.get("kept"):
                repaired_hash = svg_content_hash(repaired_svg)
                if repaired_hash != _svg_hash:
                    diff_summary = summarize_svg_diff(_svg_output, repaired_svg)
                    repair_report["diff_summary"] = diff_summary
                    st.session_state.ai_repair_report = repair_report
                    st.session_state.svg = repaired_svg
                    st.session_state.approved_svg_hash = None
                    st.rerun()
                else:
                    repair_report["kept"] = False
                    repair_report["applied"] = False
                    repair_report["reason"] = "Repair produced no effective visual change; existing approval kept."
            st.session_state.ai_repair_report = repair_report
        rep = st.session_state.ai_repair_report
        if rep:
            if rep.get("kept"):
                diff_info = rep.get("diff_summary") or {}
                diff_note = f" ({diff_info['summary_text']})" if diff_info.get("summary_text") else ""
                st.success(
                    f"Repair kept ({', '.join(rep.get('operations_applied', []))}; "
                    f"{rep.get('changes_count', 0)} edits){diff_note}. Re-approve preview below before downloading."
                )
            elif rep.get("rolled_back"):
                st.warning(f"Repair rolled back — original SVG kept: {rep.get('reason')}")
            else:
                st.info(rep.get("reason") or "No changes applied.")

if not _is_approved:
    _prev_approved_svg = st.session_state.get("last_approved_svg")
    if _prev_approved_svg:
        _reapprove_diff = summarize_svg_diff(_prev_approved_svg, _svg_output)
        st.info(
            f"SVG updated since your last approval ({_reapprove_diff['summary_text']}). "
            "Review the SVG/PNG preview above, then re-approve to unlock downloads."
        )
    else:
        st.info("Review the SVG/PNG preview above, then approve it to unlock SVG, PNG, and PDF downloads.")
    if st.button("Approve Preview & Unlock Downloads", type="primary", icon=":material/verified:", key=f"approve_export_{_svg_hash[:12]}"):
        st.session_state.approved_svg_hash = _svg_hash
        st.session_state.last_approved_svg = _svg_output
        st.rerun()
else:
    st.success("Preview approved. Downloads unlocked for this SVG.")
    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Download SVG (Editable)",
        _svg_bytes,
        f"{_export_stem}.svg",
        "image/svg+xml",
        icon=":material/download:",
        width="stretch",
    )
    if _png_bytes is not None:
        export_cols[1].download_button(
            "Download PNG (Chat-ready)",
            _png_bytes,
            f"{_export_stem}.png",
            "image/png",
            icon=":material/image:",
            width="stretch",
        )
    else:
        export_cols[1].button(
            "Download PNG (Chat-ready)",
            disabled=True,
            icon=":material/image:",
            width="stretch",
        )
    if _pdf_bytes is not None:
        export_cols[2].download_button(
            "Download PDF (Vector Print)",
            _pdf_bytes,
            f"{_export_stem}.pdf",
            "application/pdf",
            icon=":material/picture_as_pdf:",
            width="stretch",
        )
    else:
        export_cols[2].button(
            "Download PDF (Vector Print)",
            disabled=True,
            icon=":material/picture_as_pdf:",
            width="stretch",
        )

if _export_error:
    st.warning(f"PNG/PDF export unavailable: {_export_error}")

st.subheader("Feedback and controlled learning")
st.caption("Feedback preserves reconstruction corrections for human review. Nothing is added to a training set or learned automatically.")
feedback_buttons = st.columns(3)
if feedback_buttons[0].button("Accept", icon=":material/thumb_up:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, None, "accepted", st.session_state.reconstruction_source, "unversioned")
    st.success("Acceptance recorded as feedback, not training data.")
if feedback_buttons[1].button("Reject", icon=":material/thumb_down:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, None, "rejected", st.session_state.reconstruction_source, "unversioned")
    st.success("Rejection recorded.")
if feedback_buttons[2].button("Submit edited reconstruction", icon=":material/rate_review:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, st.session_state.svg, "edited", st.session_state.reconstruction_source, "unversioned")
    st.success("Edited reconstruction is pending human review; it was not added to training data.")
with st.expander("Review pending feedback candidates"):
    candidates = [item for item in list_candidates() if item.get("candidate_status") == "pending_review"]
    if not candidates:
        st.info("No pending edited candidates.")
    else:
        candidate = st.selectbox("Candidate", candidates, format_func=lambda item: f"{item['id']} — {item['prompt'][:60]}")
        reviewer = st.text_input("Reviewer name", key="reviewer_name")
        rights = st.text_input("License or rights note", key="rights_note")
        version = st.text_input("New dataset version", value="0.1.0-feedback", key="feedback_dataset_version")
        if st.button("Approve candidate into dataset", icon=":material/verified:"):
            try:
                sample = approve_candidate(candidate["id"], reviewer, rights, Path("datasets") / f"approved-{version}", version)
                st.success(f"Approved {sample['sample_id']} into dataset version {version}. Train and evaluate separately before promotion.")
            except (ValueError, OSError) as exc:
                st.error(f"Approval rejected: {exc}")
with st.expander("View editable SVG source"):
    st.code(st.session_state.svg, language="xml")
